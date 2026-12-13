"""W4A4 GEMM for ``--dit-quant w4a4``: INT4 weights and activations, one scale
per row and group of 256 along K, on the INT4 tensor cores (mma m16n8k64 s4).

PyTorch has no INT4 matrix multiply and Triton cannot issue INT4 MMA, so the
kernel is CUDA C compiled at run time with NVRTC (shipped with PyTorch) and
launched through the CUDA driver API; no compiler or build step is needed.

C[M, N] = sum_g (A_g @ B_g^T) * sa[:, g] * sb[:, g] (+ bias), where A [M, K/2]
and B [N, K/2] hold two INT4 values per byte (element 2i in the low nibble)
and sa [M, K/256] / sb [N, K/256] are float32 group scales. Each 128x128 output
tile accumulates one group (one 256-element K step) exactly in INT32 and then
adds it, scaled, to float32 accumulators. On an RTX 4070 Ti SUPER the INT4
tensor cores give about 1.4-1.5 times the throughput of cuBLAS INT8.

``w4a4_conv_gemm`` runs the same kernel as an implicit-im2col convolution for
the LQ projection (--lq-proj-dtype int4): the A rows are read straight from
the padded input instead of an im2col copy (bit-identical to the copy).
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
#ifndef BK
#define BK 64      // bytes per K step (64 = 128 INT4 values, 128 = one group)
#endif
#ifndef STAGES
#define STAGES 3
#endif
#define CH (BK / 16)        // 16-byte chunks per tile row
#define KPG (128 / BK)      // K steps per scale group of 256 values
#ifndef MT
#define MT 4       // 16-row MMA tiles per warp (warp tile MT*16 x 32)
#endif
#define WARPS_M (BM / (MT * 16))
#define THREADS (WARPS_M * 4 * 32)
#define LOADS (BM * CH / THREADS)  // 16-byte copies per thread and operand

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    unsigned r;
    asm volatile("{ .reg .u64 a; cvta.to.shared.u64 a, %1; cvt.u32.u64 %0, a; }" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ unsigned swz(int row, int chunk) {
    // XOR swizzle so the 8 rows an ldmatrix reads hit different banks.
#if BK == 64
    return row * BK + ((chunk ^ ((row >> 1) & 3)) << 4);
#else
    return row * BK + ((chunk ^ (row & 7)) << 4);
#endif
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

#ifdef IM2COL
// Implicit im2col of a causal 3D convolution (time kernel 4, stride 2, 3x3,
// input already padded): A is [T, H + 2, W + 2, CB bytes] and sa is
// [T, H + 2, W + 2, CB / 128]. GEMM row r is output (o, h, w); its K bytes
// run over the taps (time, kernel row, kernel column) and then the channels.
// A K step never crosses a tap: CB is a multiple of 128 bytes.
__device__ __forceinline__ long long pixel_of_row(int r, int H, int W) {
    int hw = H * W, o = r / hw, rem = r - o * hw, h = rem / W, w = rem - h * W;
    return ((long long)(2 * o) * (H + 2) + h) * (W + 2) + w;
}
__device__ __forceinline__ long long pixel_of_tap(int tap, int H, int W) {
    int t = tap / 9, kh = (tap / 3) % 3, kw = tap % 3;
    return ((long long)t * (H + 2) + kh) * (W + 2) + kw;
}
#endif

extern "C" __global__ void __launch_bounds__(THREADS)
w4a4_gemm(const char* __restrict__ A, const char* __restrict__ B,
          const float* __restrict__ sa, const float* __restrict__ sb,
          const unsigned short* __restrict__ bias, unsigned* __restrict__ C,
          int M, int N, int KB, int has_bias, int H, int W, int CB) {
    extern __shared__ __align__(128) char smem[];
    char* sA = smem;
    char* sB = smem + STAGES * BM * BK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;  // WARPS_M x 4 warps
    const int bm = blockIdx.y, bn = blockIdx.x;
    const int KT = KB / BK;
    const int NG = KB / 128;

    // Rows past M are zero-filled (and never stored).
    int a_bytes[LOADS];
    const char* a_src[LOADS];
    #pragma unroll
    for (int i = 0; i < LOADS; ++i) {
        int row = bm * BM + (tid + i * THREADS) / CH;
        a_bytes[i] = row < M ? 16 : 0;
        row = row < M ? row : M - 1;
#ifdef IM2COL
        a_src[i] = A + pixel_of_row(row, H, W) * CB;
#else
        a_src[i] = A + (size_t)row * KB;
#endif
    }
    auto load = [&](int stage, int kt) {
#ifdef IM2COL
        int tap = kt * BK / CB;
        long long a_off = pixel_of_tap(tap, H, W) * CB + (kt * BK - tap * CB);
#else
        long long a_off = (long long)kt * BK;
#endif
        #pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            int idx = tid + i * THREADS, row = idx / CH, chunk = idx % CH;
            cp_async16(smem_u32(sA + stage * BM * BK + swz(row, chunk)),
                       a_src[i] + a_off + chunk * 16, a_bytes[i]);
            cp_async16(smem_u32(sB + stage * BN * BK + swz(row, chunk)),
                       B + (size_t)(bn * BN + row) * KB + kt * BK + chunk * 16, 16);
        }
    };

    // Scale rows / columns of this thread's accumulator fragments.
    // srow: offsets of the rows' scales (group 0).
    long long srow[MT][2];
    int scol[4][2];
#ifdef IM2COL
    const int SG = CB / 128;  // scale groups per pixel
#endif
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r0 = bm * BM + warp_m * (MT * 16) + mt * 16 + (lane >> 2);
#ifdef IM2COL
        srow[mt][0] = pixel_of_row(min(r0, M - 1), H, W) * SG;
        srow[mt][1] = pixel_of_row(min(r0 + 8, M - 1), H, W) * SG;
#else
        srow[mt][0] = (long long)min(r0, M - 1) * NG;
        srow[mt][1] = (long long)min(r0 + 8, M - 1) * NG;
#endif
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
        if (kt % KPG == 0) {
            // This group's scales; used after its last K step.
            int g = kt / KPG;
#ifdef IM2COL
            int tap = g * 128 / CB;
            long long s_off = pixel_of_tap(tap, H, W) * SG + (g - tap * SG);
#else
            long long s_off = g;
#endif
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                ra[mt][0] = sa[srow[mt][0] + s_off];
                ra[mt][1] = sa[srow[mt][1] + s_off];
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
        for (int ks = 0; ks < BK / 32; ++ks) {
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
        if (kt % KPG == KPG - 1) {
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

# Kernel variants: (MT, BK, STAGES). One group of 256 values per K step
# (BK 128, 2 stages) halves the barriers and K-loop overhead, which pays off
# for the short K of the attention and FFN-up layers (1536); at 46080 rows,
# against (4, 64, 3): Q/K/V 2.08 -> 1.92 ms, FFN up 3.98 -> 3.65. Longer K
# runs as fast or faster with half a group per step and 3 stages (FFN down,
# K 8960: 3.52 vs 3.55 ms; the LQ projection's conv2, K 73728: 32.2 vs
# 33.7 ms). Both give identical results (the same INT32 group sums, folded in
# the same order).
_CONFIG = (4, 64, 3)
_SHORT_K = (4, 128, 2)
_LONG_K = _CONFIG
_LONG_K_FROM = 4096  # K values


def _shared_bytes(bk: int, stages: int) -> int:
    return max(stages * (128 + 128) * bk, 128 * (128 // 2 + 4) * 4)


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

    def __init__(self, mt: int = _CONFIG[0], bk: int = _CONFIG[1], stages: int = _CONFIG[2],
                 im2col: bool = False):
        self.threads = 128 // (mt * 16) * 4 * 32
        self.mt, self.bk, self.stages, self.im2col = mt, bk, stages, im2col
        self.shared = _shared_bytes(bk, stages)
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
        self._check(self.cuda.cuFuncSetAttribute(self.function, 8, self.shared),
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
        options = [f"-arch={arch}", "-std=c++17", "-default-device", f"-DMT={self.mt}",
                   f"-DBK={self.bk}", f"-DSTAGES={self.stages}"]
        if self.im2col:
            options.append("-DIM2COL")
        array = (ctypes.c_char_p * len(options))(*[o.encode() for o in options])
        check(nvrtc.nvrtcCompileProgram(program, len(options), array))
        size = ctypes.c_size_t()
        check(nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size)))
        cubin = ctypes.create_string_buffer(size.value)
        check(nvrtc.nvrtcGetCUBIN(program, cubin))
        nvrtc.nvrtcDestroyProgram(ctypes.byref(program))
        return cubin

    def launch(self, a, b, sa, sb, bias, out, m: int, n: int, kb: int,
               geometry: tuple[int, int, int] = (0, 0, 0)) -> None:
        values = [
            ctypes.c_void_p(a.data_ptr()), ctypes.c_void_p(b.data_ptr()),
            ctypes.c_void_p(sa.data_ptr()), ctypes.c_void_p(sb.data_ptr()),
            ctypes.c_void_p(0 if bias is None else bias.data_ptr()), ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(kb), ctypes.c_int(bias is not None),
            *(ctypes.c_int(v) for v in geometry),
        ]
        params = (ctypes.c_void_p * len(values))(
            *[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in values])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._check(self.cuda.cuLaunchKernel(self.function, n // 128, (m + 127) // 128, 1,
                                             self.threads, 1, 1, self.shared, stream, params, None),
                    "cuLaunchKernel")


_KERNELS: dict[tuple, _Kernel] = {}
_LOCK = threading.Lock()


def _kernel(k: int, im2col: bool = False) -> _Kernel:
    config = (*(_LONG_K if k >= _LONG_K_FROM else _SHORT_K), im2col)
    kernel = _KERNELS.get(config)
    if kernel is None:
        with _LOCK:
            kernel = _KERNELS.get(config)
            if kernel is None:
                kernel = _KERNELS[config] = _Kernel(*config)
    return kernel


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
    # The kernel gets bare pointers: anything else would read wrong values.
    for name, value, shape, dtype in (
        ("a", a, (m, kb), torch.uint8), ("a_scale", a_scale, (m, kb // 128), torch.float32),
        ("b", b, (n, kb), torch.uint8), ("b_scale", b_scale, (n, kb // 128), torch.float32),
    ):
        if value.dtype != dtype or tuple(value.shape) != shape or not value.is_contiguous():
            raise ValueError(f"w4a4_gemm: {name} must be contiguous {dtype} {shape}, "
                             f"got {value.dtype} {tuple(value.shape)}")
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    if m:
        if bias is not None and bias.dtype != torch.bfloat16:
            raise ValueError("w4a4_gemm: the bias must be BF16")
        _kernel(kb * 2).launch(a, b, a_scale, b_scale, bias, out, m, n, kb)
    return out


def w4a4_conv_gemm(a: torch.Tensor, a_scale: torch.Tensor, b: torch.Tensor,
                   b_scale: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor,
                   first_output: int = 0) -> None:
    """A causal 3D convolution (time kernel 4, stride 2, 3x3) as a W4A4 GEMM
    reading the im2col rows straight from the padded input.

    a: [T, H + 2, W + 2, C/2] packed INT4, a_scale: [T, H + 2, W + 2, C/256];
    b: [N, 36 * C/2] with the columns ordered (time tap, kernel row, kernel
    column, channel), b_scale [N, 36 * C/256]; out: [outputs, H, W, N] BF16
    rows to fill, for output frames ``first_output`` onward (frame o reads
    input frames 2o .. 2o + 3).
    """
    frames, hp, wp, cb = a.shape
    height, width = hp - 2, wp - 2
    n = b.shape[0]
    kb = 36 * cb
    if (not supported(n, kb * 2) or b.shape[1] != kb or cb % 128 or not a.is_contiguous()
            or not a_scale.is_contiguous() or out.shape[1:] != (height, width, n)
            or not out.is_contiguous()):
        raise ValueError("w4a4_conv_gemm: unsupported shape")
    if 2 * (first_output + out.shape[0]) + 2 > frames:
        raise ValueError("w4a4_conv_gemm: not enough input frames")
    m = out.shape[0] * height * width
    if m:
        if bias is not None and bias.dtype != torch.bfloat16:
            raise ValueError("w4a4_conv_gemm: the bias must be BF16")
        skip = 2 * first_output * hp * wp  # pixels before this call's first frame
        _kernel(kb * 2, im2col=True).launch(
            a.view(-1, cb)[skip:], b, a_scale.view(-1, cb // 128)[skip:], b_scale, bias, out,
            m, n, kb, geometry=(height, width, cb))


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


__all__ = ["GROUP", "pack_int4", "quantize_weight", "supported", "w4a4_conv_gemm", "w4a4_gemm"]
