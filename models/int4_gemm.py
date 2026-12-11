"""W4A4 GEMM for ``--dit-quant w4a4``: INT4 weights and activations, one scale
per row and group of 256 along K, on the INT4 tensor cores (mma m16n8k64 s4).

PyTorch has no INT4 matrix multiply and Triton cannot issue INT4 MMA, so the
kernel is CUDA C compiled at run time with NVRTC (shipped with PyTorch) and
launched through the CUDA driver API; no compiler or build step is needed.

C[M, N] = sum_g (A_g @ B_g^T) * sa[:, g] * sb[:, g] (+ bias), where A [M, K/2]
and B [N, K/2] hold two INT4 values per byte (element 2i in the low nibble)
and sa [M, K/256] / sb [N, K/256] are float32 group scales. Each 128x128 output
tile accumulates one group (two 128-element K steps) exactly in INT32 and then
adds it, scaled, to float32 accumulators. On an RTX 4070 Ti SUPER the INT4
tensor cores give about 1.4-1.5 times the throughput of cuBLAS INT8.
"""

from __future__ import annotations

import ctypes
import glob
import os
import sys
import threading

import torch

GROUP = 256

_SOURCE = r"""
#define BM 128
#define BN 128
#define BK 64      // bytes per K step = 128 INT4 values
#define STAGES 3
#ifndef MT
#define MT 4       // 16-row MMA tiles per warp (warp tile MT*16 x 32)
#endif
#define WARPS_M (BM / (MT * 16))
#define THREADS (WARPS_M * 4 * 32)
#define LOADS (BM * 4 / THREADS)  // 16-byte copies per thread and operand

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    unsigned r;
    asm volatile("{ .reg .u64 a; cvta.to.shared.u64 a, %1; cvt.u32.u64 %0, a; }" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ unsigned swz(int row, int chunk) {
    return row * BK + ((chunk ^ ((row >> 1) & 3)) << 4);
}
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void ldm_x4(unsigned addr, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_s4(int* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned bf16x2(float lo, float hi) {
    // Round to nearest even (finite values).
    unsigned a = __float_as_uint(lo), b = __float_as_uint(hi);
    a += 0x7FFFu + ((a >> 16) & 1u);
    b += 0x7FFFu + ((b >> 16) & 1u);
    return (a >> 16) | (b & 0xFFFF0000u);
}
__device__ __forceinline__ float bf16_to_float(unsigned short v) {
    return __uint_as_float(((unsigned)v) << 16);
}

extern "C" __global__ void __launch_bounds__(THREADS)
w4a4_gemm(const char* __restrict__ A, const char* __restrict__ B,
          const float* __restrict__ sa, const float* __restrict__ sb,
          const unsigned short* __restrict__ bias, unsigned* __restrict__ C,
          int M, int N, int KB, int has_bias) {
    extern __shared__ __align__(128) char smem[];
    char* sA = smem;
    char* sB = smem + STAGES * BM * BK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;  // WARPS_M x 4 warps
    const int bm = blockIdx.y, bn = blockIdx.x;
    const int KT = KB / BK;
    const int NG = KB / 128;

    // Rows past M are zero-filled (and never stored).
    int a_rows[LOADS], a_bytes[LOADS];
    #pragma unroll
    for (int i = 0; i < LOADS; ++i) {
        int row = bm * BM + ((tid + i * THREADS) >> 2);
        a_bytes[i] = row < M ? 16 : 0;
        a_rows[i] = row < M ? row : M - 1;
    }
    auto load = [&](int stage, int kt) {
        #pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            int idx = tid + i * THREADS, row = idx >> 2, chunk = idx & 3;
            cp_async16(smem_u32(sA + stage * BM * BK + swz(row, chunk)),
                       A + (size_t)a_rows[i] * KB + kt * BK + chunk * 16, a_bytes[i]);
            cp_async16(smem_u32(sB + stage * BN * BK + swz(row, chunk)),
                       B + (size_t)(bn * BN + row) * KB + kt * BK + chunk * 16, 16);
        }
    };

    // Scale rows / columns of this thread's accumulator fragments.
    int srow[MT][2], scol[4][2];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r0 = bm * BM + warp_m * (MT * 16) + mt * 16 + (lane >> 2);
        srow[mt][0] = min(r0, M - 1);
        srow[mt][1] = min(r0 + 8, M - 1);
    }
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int col = bn * BN + warp_n * 32 + nt * 8 + (lane & 3) * 2;
        scol[nt][0] = col;
        scol[nt][1] = col + 1;
    }

    int acc[MT][4][4];
    float out[MT][4][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int k = 0; k < 4; ++k) { acc[i][j][k] = 0; out[i][j][k] = 0.f; }

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KT) load(s, s);
        asm volatile("cp.async.commit_group;");
    }
    float ra[MT][2], rb[4][2];
    for (int kt = 0; kt < KT; ++kt) {
        if ((kt & 1) == 0) {
            // This group's scales; used after its second K step.
            int g = kt >> 1;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                ra[mt][0] = sa[(size_t)srow[mt][0] * NG + g];
                ra[mt][1] = sa[(size_t)srow[mt][1] * NG + g];
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                rb[nt][0] = sb[(size_t)scol[nt][0] * NG + g];
                rb[nt][1] = sb[(size_t)scol[nt][1] * NG + g];
            }
        }
        asm volatile("cp.async.wait_group %0;" :: "n"(STAGES - 2));
        __syncthreads();
        int nk = kt + STAGES - 1;
        if (nk < KT) load(nk % STAGES, nk);
        asm volatile("cp.async.commit_group;");
        const char* tA = sA + (kt % STAGES) * BM * BK;
        const char* tB = sB + (kt % STAGES) * BN * BK;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            unsigned a[MT][4], b[4][2];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int row = warp_m * (MT * 16) + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                int chunk = ks * 2 + (lane >> 4);
                ldm_x4(smem_u32(tA + swz(row, chunk)), a[mt][0], a[mt][1], a[mt][2], a[mt][3]);
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int row = warp_n * 32 + p * 16 + (lane & 7) + (lane >> 4) * 8;
                int chunk = ks * 2 + ((lane >> 3) & 1);
                ldm_x4(smem_u32(tB + swz(row, chunk)), b[2 * p][0], b[2 * p][1], b[2 * p + 1][0], b[2 * p + 1][1]);
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) mma_s4(acc[mt][nt], a[mt], b[nt][0], b[nt][1]);
        }
        if (kt & 1) {
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    out[mt][nt][0] += (float)acc[mt][nt][0] * (ra[mt][0] * rb[nt][0]);
                    out[mt][nt][1] += (float)acc[mt][nt][1] * (ra[mt][0] * rb[nt][1]);
                    out[mt][nt][2] += (float)acc[mt][nt][2] * (ra[mt][1] * rb[nt][0]);
                    out[mt][nt][3] += (float)acc[mt][nt][3] * (ra[mt][1] * rb[nt][1]);
                    acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0;
                }
        }
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();

    // Stage the BF16 tile in shared memory, then store whole 256-byte rows
    // (the fragments alone would write 16-byte pieces of 32-byte sectors).
    unsigned* tile = (unsigned*)smem;  // [BM][BN / 2 + 4] BF16 pairs
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r = warp_m * (MT * 16) + mt * 16 + (lane >> 2);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int col = scol[nt][0];
            float b0 = 0.f, b1 = 0.f;
            if (has_bias) { b0 = bf16_to_float(bias[col]); b1 = bf16_to_float(bias[col + 1]); }
            int c = (col - bn * BN) >> 1;
            tile[r * (BN / 2 + 4) + c] = bf16x2(out[mt][nt][0] + b0, out[mt][nt][1] + b1);
            tile[(r + 8) * (BN / 2 + 4) + c] = bf16x2(out[mt][nt][2] + b0, out[mt][nt][3] + b1);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = tid; i < BM * (BN / 8); i += THREADS) {
        int r = i / (BN / 8), chunk = i % (BN / 8);
        int row = bm * BM + r;
        if (row < M) {
            const unsigned* src = tile + r * (BN / 2 + 4) + chunk * 4;
            uint4 value = make_uint4(src[0], src[1], src[2], src[3]);
            *(uint4*)(C + (((size_t)row * N + bn * BN) >> 1) + chunk * 4) = value;
        }
    }
}
"""

_SHARED_BYTES = 3 * (128 + 128) * 64


def _library(patterns: list[str]):
    for pattern in patterns:
        for path in sorted(glob.glob(pattern), reverse=True):
            try:
                return ctypes.CDLL(path) if sys.platform != "win32" else ctypes.WinDLL(path)
            except OSError:
                continue
    raise RuntimeError(f"--dit-quant w4a4: cannot load {patterns[0]}")


class _Kernel:
    """The GEMM compiled for the current GPU with NVRTC (once per process)."""

    def __init__(self, mt: int = 4):
        self.threads = 128 // (mt * 16) * 4 * 32
        self.mt = mt
        torch.cuda.init()
        torch.zeros(1, device="cuda")  # make the primary context current
        lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if sys.platform == "win32":
            self.nvrtc = _library([os.path.join(lib, "nvrtc64_*.dll")])
            self.cuda = ctypes.WinDLL("nvcuda.dll")
        else:
            self.nvrtc = _library([os.path.join(lib, "libnvrtc*.so*"), "libnvrtc.so*"])
            self.cuda = ctypes.CDLL("libcuda.so.1")
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (8, 0):
            raise RuntimeError("--dit-quant w4a4 needs an Ampere (sm_80) or newer GPU")
        cubin = self._compile(f"sm_{major}{minor}")
        self._cubin = cubin
        self.module = ctypes.c_void_p()
        self._check(self.cuda.cuModuleLoadData(ctypes.byref(self.module), cubin), "cuModuleLoadData")
        self.function = ctypes.c_void_p()
        self._check(self.cuda.cuModuleGetFunction(ctypes.byref(self.function), self.module,
                                                  b"w4a4_gemm"), "cuModuleGetFunction")
        # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        self._check(self.cuda.cuFuncSetAttribute(self.function, 8, _SHARED_BYTES),
                    "cuFuncSetAttribute")

    @staticmethod
    def _check(code: int, what: str) -> None:
        if code != 0:
            raise RuntimeError(f"--dit-quant w4a4: CUDA driver error {code} in {what}")

    def _compile(self, arch: str):
        nvrtc = self.nvrtc
        program = ctypes.c_void_p()

        def check(code):
            if code != 0:
                size = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
                log = ctypes.create_string_buffer(size.value)
                nvrtc.nvrtcGetProgramLog(program, log)
                raise RuntimeError(f"--dit-quant w4a4: NVRTC error {code}\n"
                                   f"{log.value.decode(errors='replace')}")

        check(nvrtc.nvrtcCreateProgram(ctypes.byref(program), _SOURCE.encode(), b"w4a4.cu",
                                       0, None, None))
        options = [f"-arch={arch}", "-std=c++17", "-default-device", f"-DMT={self.mt}"]
        array = (ctypes.c_char_p * len(options))(*[o.encode() for o in options])
        check(nvrtc.nvrtcCompileProgram(program, len(options), array))
        size = ctypes.c_size_t()
        check(nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size)))
        cubin = ctypes.create_string_buffer(size.value)
        check(nvrtc.nvrtcGetCUBIN(program, cubin))
        nvrtc.nvrtcDestroyProgram(ctypes.byref(program))
        return cubin

    def launch(self, a, b, sa, sb, bias, out, m: int, n: int, kb: int) -> None:
        values = [
            ctypes.c_void_p(a.data_ptr()), ctypes.c_void_p(b.data_ptr()),
            ctypes.c_void_p(sa.data_ptr()), ctypes.c_void_p(sb.data_ptr()),
            ctypes.c_void_p(0 if bias is None else bias.data_ptr()), ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(kb), ctypes.c_int(bias is not None),
        ]
        params = (ctypes.c_void_p * len(values))(
            *[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in values])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._check(self.cuda.cuLaunchKernel(self.function, n // 128, (m + 127) // 128, 1,
                                             self.threads, 1, 1, _SHARED_BYTES, stream, params, None),
                    "cuLaunchKernel")


_KERNEL: _Kernel | None = None
_LOCK = threading.Lock()


def _kernel() -> _Kernel:
    global _KERNEL
    if _KERNEL is None:
        with _LOCK:
            if _KERNEL is None:
                _KERNEL = _Kernel()
    return _KERNEL


def supported(n: int, k: int) -> bool:
    """Whether the GEMM handles N output and K input features."""
    return n % 128 == 0 and k % GROUP == 0


def w4a4_gemm(a: torch.Tensor, a_scale: torch.Tensor, b: torch.Tensor, b_scale: torch.Tensor,
              bias: torch.Tensor | None) -> torch.Tensor:
    """a: [M, K/2] packed INT4, a_scale: [M, K/256] float32; b, b_scale the
    same for the [N, K] weight; bias: [N] BF16 or None. Returns [M, N] BF16."""
    m, kb = a.shape
    n = b.shape[0]
    if not supported(n, kb * 2) or b.shape[1] != kb:
        raise ValueError(f"w4a4_gemm: unsupported shape M={m} N={n} K={kb * 2}")
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    if m:
        if bias is not None and bias.dtype != torch.bfloat16:
            raise ValueError("w4a4_gemm: the bias must be BF16")
        _kernel().launch(a, b, a_scale, b_scale, bias, out, m, n, kb)
    return out


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """INT4 values (int8 tensor in [-8, 7], even last dim) -> packed bytes."""
    low = q[..., 0::2].to(torch.int16) & 0xF
    high = (q[..., 1::2].to(torch.int16) & 0xF) << 4
    return (low | high).to(torch.uint8)


def quantize_weight(weight: torch.Tensor, hadamard: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] weight -> (packed INT4 [N, K/2], float32 scales [N, K/256]),
    rotated in groups of 256 by ``hadamard`` like the activations."""
    n, k = weight.shape
    groups = weight.float().reshape(n, k // GROUP, GROUP) @ hadamard
    scale = groups.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7.0
    q = torch.clamp(torch.round(groups / scale), -8, 7).to(torch.int8).reshape(n, k)
    return pack_int4(q).contiguous(), scale.reshape(n, k // GROUP).contiguous()


__all__ = ["GROUP", "pack_int4", "quantize_weight", "supported", "w4a4_gemm"]
