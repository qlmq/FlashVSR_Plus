"""LayerNorm, modulation, residuals and INT8 quantization in one pass, for BF16
rows with the exact bits of the separate eager steps.

Those are several passes over the token tensor for each Linear input of a DiT
block: a residual addition, ``torch.nn.LayerNorm``, the modulation, and
comfy-kitchen's quantizer inside ``int8_linear``. The CUDA C kernels here
(compiled with NVRTC) read each row once and repeat the same float32
operations in the same order with the same roundings, so the results are
bit-identical:

* LayerNorm: ATen's vectorized kernel. 128 threads per row; thread t runs
  Welford's update over float4 number t, t + 128, ... (mean += d * (1 / n) and
  var += d * d' as FMAs), then equal-sized halves are merged (mean = b + (a - b) / 2,
  before PyTorch 2.16 (a + b) / 2; var = (a + b) + d^2 * n / 2) across lanes 16, 8, 4, 2, 1 and warps 2, 1.
* INT8 (comfy-kitchen's ConvRot quantizer): rows in groups of 256 times the
  regular Hadamard matrix as four radix-4 steps with strides 1, 4, 16, 64, one
  scale max|r| * (1 / 127) per row, values rint(bf16(bf16(r) / bf16(scale))).
* The tanh GELU that comfy-kitchen applies inside the quantizer uses the
  hardware's tanh.approx instruction.

None of this is documented behaviour of either package. Every variant is
therefore compared once per shape with the eager steps on its first real input
(:func:`_verified`); on a mismatch a warning is printed and the eager path stays
in use.

FP16 rows (``--dit-dtype fp16``) have no bits to repeat: the same kernels leave
out the roundings between the steps, which is faster and closer to FP32, and the
comparison only allows for these roundings.
"""

from __future__ import annotations

import sys
import threading
from dataclasses import dataclass

import torch

from .nvrtc import NvrtcKernel
from .strict import fell_back

GROUP = 256


@dataclass
class Int8Activation:
    """Rows quantized to INT8, rotated in groups of 256 (ConvRot)."""

    qdata: torch.Tensor   # [rows, features] int8
    scale: torch.Tensor   # [rows, 1] float32
    shape: torch.Size     # shape of the unquantized activation


_SOURCE = r"""
// K: row width. Flags (0 / 1): RESIDUAL (x = a + r), GATED (x = a + gate * r),
// NORM (LayerNorm), AFFINE, MODULATE, GELU, QUANT (INT8 output, else like the input).
// FP16: the type of the rows and vectors, else BF16.
typedef unsigned short u16;
#if FP16
__device__ __forceinline__ float to_float(u16 v) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(v));
    return r;
}
__device__ __forceinline__ unsigned pair(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ void round_pair(float&, float&) {}
#else
__device__ __forceinline__ float to_float(u16 v) {
    return __uint_as_float((unsigned)v << 16);
}
__device__ __forceinline__ u16 to_bf16(float v) {
    u16 r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v));
    return r;
}
// Two values per instruction: Ada converts 58 pairs, but only 16 single
// values, per clock and SM.
__device__ __forceinline__ unsigned pair(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ void round_pair(float& lo, float& hi) {
    const unsigned r = pair(lo, hi);
    lo = __uint_as_float(r << 16);
    hi = __uint_as_float(r & 0xffff0000u);
}
#endif
// cvt.rni.sat.s8 for |v| <= 128 (16 per clock and SM too): adding 1.5 * 2^23
// leaves the integer, rounded half to even, in the low bits.
__device__ __forceinline__ unsigned to_int8(float v) {
    return __float_as_uint(fminf(v, 127.0f) + 12582912.0f) & 255u;
}
// Regular H4 (unnormalized) on four values, in comfy-kitchen's order.
__device__ __forceinline__ void radix4(float& x0, float& x1, float& x2, float& x3) {
    float a = x0, b = x1, c = x2, d = x3;
    x0 = ((a + b) + c) - d;
    x1 = ((a + b) - c) + d;
    x2 = ((a - b) + c) + d;
    x3 = ((b - a) + c) + d;
}
__device__ __forceinline__ float activation(float x) {
#if GELU
    float inner = 0.7978845608028654f * __fmaf_rn(0.044715f, (x * x) * x, x);
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(inner));
    return (0.5f * x) * (1.0f + t);
#else
    return x;
#endif
}
__device__ __forceinline__ void merge(float& mean, float& var, float m, float v, float half) {
    float d = m - mean;
#if WEIGHTED_MEAN
    mean = (mean + m) * 0.5f;
#else
    mean = m - d * 0.5f;  // d * 0.5f is exact, so the FMA of ATen is the same
#endif
    var = (var + v) + (d * d) * half;
}

struct Shared {
#if QUANT
    float r[K];  // the rotated row
#if NORM
    u16 x[K];
#endif
#endif
    float2 warp[THREADS / 32];
    float2 stats;
};

extern "C" __global__ void __launch_bounds__(THREADS)
row_quant(const u16* __restrict__ a_ptr, const u16* __restrict__ r_ptr, const u16* __restrict__ gate,
          u16* __restrict__ sum_ptr, const u16* __restrict__ gamma, const u16* __restrict__ beta,
          const u16* __restrict__ factor, const u16* __restrict__ shift,
          int* __restrict__ q_ptr, float* __restrict__ scale_ptr, u16* __restrict__ y_ptr,
          float eps) {
    // Arrays are contiguous [rows, K]; one block per row.
    extern __shared__ __align__(16) char raw[];
    Shared& s = *reinterpret_cast<Shared*>(raw);
    const size_t row = blockIdx.x;
    const u16* a = a_ptr + row * K;
    const int t = threadIdx.x;
#if NORM
    // --- x (with its residual), statistics ---------------------------------
    const int ROUNDS = K / 512;
    float x[K / 512][4];
    float mean = 0.0f, var = 0.0f;
    float count = 0.0f;
#pragma unroll
    for (int n = 0; n < ROUNDS; ++n) {
        const int at = (n * 128 + t) * 4;
        ushort4 v = *reinterpret_cast<const ushort4*>(a + at);
        u16 e[4] = {v.x, v.y, v.z, v.w};
#if RESIDUAL
        ushort4 w = *reinterpret_cast<const ushort4*>(r_ptr + row * K + at);
        u16 f[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            float r0 = to_float(f[i]), r1 = to_float(f[i + 1]);
#if GATED
            r0 *= to_float(gate[at + i]);
            r1 *= to_float(gate[at + i + 1]);
            round_pair(r0, r1);
#endif
            const unsigned sum = pair(to_float(e[i]) + r0, to_float(e[i + 1]) + r1);
            e[i] = (u16)sum;
            e[i + 1] = (u16)(sum >> 16);
        }
        *reinterpret_cast<ushort4*>(sum_ptr + row * K + at) = make_ushort4(e[0], e[1], e[2], e[3]);
#endif
#if QUANT
        *reinterpret_cast<ushort4*>(s.x + at) = make_ushort4(e[0], e[1], e[2], e[3]);
#endif
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[n][i] = to_float(e[i]);
            count += 1.0f;
            float d = x[n][i] - mean;
            mean = __fmaf_rn(d, 1.0f / count, mean);
            var = __fmaf_rn(d, x[n][i] - mean, var);
        }
    }
    float half = 0.5f * count;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        merge(mean, var, __shfl_down_sync(0xffffffffu, mean, mask),
              __shfl_down_sync(0xffffffffu, var, mask), half);
        half *= 2.0f;
    }
    {
        // One value per warp, merged by the first lanes of warps 0 and 1.
        if ((t & 31) == 0) s.warp[t >> 5] = make_float2(mean, var);
        __syncthreads();
        if (t == 0 || t == 32) {
            float2 other = s.warp[(t >> 5) + 2];
            merge(mean, var, other.x, other.y, half);
            s.warp[t >> 5] = make_float2(mean, var);
        }
        __syncthreads();
        half *= 2.0f;
        if (t == 0) {
            float2 other = s.warp[1];
            merge(mean, var, other.x, other.y, half);
            s.stats.x = mean;
            s.stats.y = rsqrtf(var / (float)K + eps);
        }
        __syncthreads();
    }
    mean = s.stats.x;
    const float rstd = s.stats.y;
    // Columns ``column`` and ``column + 1`` of the Linear's input (BF16: rounded to it).
    auto normalize_pair = [&](float& v0, float& v1, int column) {
        v0 = (v0 - mean) * rstd;
        v1 = (v1 - mean) * rstd;
#if AFFINE
        v0 = __fmaf_rn(v0, to_float(gamma[column]), to_float(beta[column]));
        v1 = __fmaf_rn(v1, to_float(gamma[column + 1]), to_float(beta[column + 1]));
#endif
        round_pair(v0, v1);
#if MODULATE
        v0 *= to_float(factor[column]);
        v1 *= to_float(factor[column + 1]);
        round_pair(v0, v1);
        v0 += to_float(shift[column]);
        v1 += to_float(shift[column + 1]);
        round_pair(v0, v1);
#endif
    };
#if !QUANT
#pragma unroll
    for (int n = 0; n < ROUNDS; ++n) {
        const int at = (n * 128 + t) * 4;
        unsigned pairs[2];
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            normalize_pair(x[n][i], x[n][i + 1], at + i);
            pairs[i / 2] = pair(x[n][i], x[n][i + 1]);
        }
        *reinterpret_cast<uint2*>(y_ptr + row * K + at) = make_uint2(pairs[0], pairs[1]);
    }
    return;
#endif
#endif
#if QUANT
    // --- rotation: 16 neighbours per task (strides 1 and 4) ------------------
    for (int task = t; task < K / 16; task += THREADS) {
        float v[16];
        const int at = task * 16;
#if NORM
        uint4 p0 = *reinterpret_cast<const uint4*>(s.x + at);
        uint4 p1 = *reinterpret_cast<const uint4*>(s.x + at + 8);
#else
        uint4 p0 = *reinterpret_cast<const uint4*>(a + at);
        uint4 p1 = *reinterpret_cast<const uint4*>(a + at + 8);
#endif
        unsigned words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = to_float((u16)(words[i / 2] >> (i & 1) * 16));
#if !NORM
            v[i] = activation(v[i]);
#endif
        }
#if NORM
#pragma unroll
        for (int i = 0; i < 16; i += 2) normalize_pair(v[i], v[i + 1], at + i);
#endif
#pragma unroll
        for (int i = 0; i < 16; i += 4) radix4(v[i], v[i + 1], v[i + 2], v[i + 3]);
#pragma unroll
        for (int i = 0; i < 4; ++i) radix4(v[i], v[i + 4], v[i + 8], v[i + 12]);
#pragma unroll
        for (int i = 0; i < 16; i += 4)
            *reinterpret_cast<float4*>(s.r + at + i) = make_float4(v[i], v[i + 1], v[i + 2], v[i + 3]);
    }
    __syncthreads();
    // --- strides 16 and 64, row maximum --------------------------------------
    float amax = 0.0f;
    for (int task = t; task < K / 16; task += THREADS) {
        float v[16];
        const int at = (task >> 4) * 256 + (task & 15);
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = s.r[at + i * 16];
#pragma unroll
        for (int i = 0; i < 16; i += 4) radix4(v[i], v[i + 1], v[i + 2], v[i + 3]);
#pragma unroll
        for (int i = 0; i < 4; ++i) radix4(v[i], v[i + 4], v[i + 8], v[i + 12]);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float r = v[i] * 0.0625f;
            amax = fmaxf(amax, fabsf(r));
            s.r[at + i * 16] = r;
        }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    if ((t & 31) == 0) s.warp[t >> 5].x = amax;
    __syncthreads();
    amax = 0.0f;
#pragma unroll
    for (int w = 0; w < THREADS / 32; ++w) amax = fmaxf(amax, s.warp[w].x);
    const float scale = fmaxf(amax * (1.0f / 127.0f), 1e-30f);
    if (t == 0) scale_ptr[row] = scale;
#if FP16
    const float inverse = 1.0f / scale;
#define SCALED(v) ((v) * inverse)
#else
    const float divisor = to_float(to_bf16(scale));
#define SCALED(v) ((v) / divisor)
#endif
    // --- quantize, 16 neighbours per task ------------------------------------
    int* q = q_ptr + row * (K / 4);
    for (int task = t; task < K / 16; task += THREADS) {
        const int at = task * 16;
        int packed[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 v = *reinterpret_cast<const float4*>(s.r + at + i * 4);
            round_pair(v.x, v.y);
            round_pair(v.z, v.w);
            v.x = SCALED(v.x);
            v.y = SCALED(v.y);
            v.z = SCALED(v.z);
            v.w = SCALED(v.w);
            round_pair(v.x, v.y);
            round_pair(v.z, v.w);
            packed[i] = to_int8(v.x) | to_int8(v.y) << 8 | to_int8(v.z) << 16 | to_int8(v.w) << 24;
        }
        *reinterpret_cast<int4*>(q + task * 4) = make_int4(packed[0], packed[1], packed[2], packed[3]);
    }
#endif
}
"""

_THREADS = 128  # the LayerNorm statistics need exactly these
# PyTorch 2.16 changed how LayerNorm merges two partial means (the last bit differs).
_WEIGHTED_MEAN = tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 16)
_LABEL = "row quantizer"
_WIDE = 384  # wide rows (FFN, 8960): 1.40 ms per 32768 rows; 256 threads 1.52, 512 1.50


def _flags(*, residual=False, gated=False, norm=False, affine=False, modulate=False,
           gelu=False, quant=True) -> tuple:
    return (residual, gated, norm, affine, modulate, gelu, quant)


class _RowKernel(NvrtcKernel):
    def __init__(self, k: int, flags: tuple, fp16: bool):
        self.threads = _THREADS if k <= 4096 else _WIDE
        names = ("RESIDUAL", "GATED", "NORM", "AFFINE", "MODULATE", "GELU", "QUANT")
        shared = 8 + 8 * (self.threads // 32) + ((6 if flags[2] else 4) * k if flags[-1] else 0)
        # BF16: no FMA contraction, as the fused steps of the eager kernels are explicit.
        super().__init__(
            _SOURCE, "row_quant",
            [f"-DK={k}", f"-DTHREADS={self.threads}", f"-fmad={str(fp16).lower()}",
             f"-DFP16={int(fp16)}", f"-DWEIGHTED_MEAN={int(_WEIGHTED_MEAN)}",
             *(f"-D{name}={int(flag)}" for name, flag in zip(names, flags))],
            (shared + 15) // 16 * 16, _LABEL,
        )


_KERNELS: dict[tuple, _RowKernel | None] = {}
_LOCK = threading.Lock()


def _kernel(k: int, flags: tuple, dtype: torch.dtype) -> _RowKernel | None:
    key = (k, flags, dtype)
    if key not in _KERNELS:
        with _LOCK:
            if key not in _KERNELS:
                try:
                    _KERNELS[key] = _RowKernel(k, flags, dtype == torch.float16)
                except Exception as error:  # no NVRTC, older GPU: the eager steps
                    print(f"[row quantizer] not available, using separate passes: {error}",
                          file=sys.stderr, flush=True)
                    _KERNELS[key] = None
    return _KERNELS[key]


def _rows_ok(value: torch.Tensor, rows: int, k: int, dtype: torch.dtype) -> bool:
    return (
        value.is_cuda and value.dtype == dtype and dtype in (torch.bfloat16, torch.float16)
        and value.shape[-1] == k
        and value.numel() == rows * k and value.is_contiguous() and value.data_ptr() % 16 == 0
    )


def _outputs(rows: int, k: int, quantize: bool, like: torch.Tensor) -> tuple:
    device = like.device
    if quantize:
        return (torch.empty((rows, k), dtype=torch.int8, device=device),
                torch.empty((rows, 1), dtype=torch.float32, device=device))
    return (torch.empty((rows, k), dtype=like.dtype, device=device),)


def _run(kernel, flags, k, slabs, results, gate, out, weight, bias, factor, shift, eps) -> tuple:
    """Run the kernel over consecutive ``slabs`` (x, residual) of the rows of
    ``results`` (and ``out``)."""
    start = 0
    for x, residual in slabs:
        rows = x.numel() // k
        part = [value[start:start + rows] for value in results]
        total = None if out is None else out.view(-1, k)[start:start + rows]
        qdata, scale, y = (*part, None) if flags[-1] else (None, None, *part)
        kernel.launch((rows,), kernel.threads, (
            x, residual, gate, total, weight, bias, factor, shift, qdata, scale, y, float(eps),
        ))
        start += rows
    return results


# (device, k, flags, dtype) -> whether the kernel reproduced the eager steps.
_VERIFIED: dict[tuple, bool] = {}


def _check_rows(x: torch.Tensor, k: int) -> torch.Tensor:
    """Sample rows for the comparison: some of the real input and the same
    with outliers and scaled rows."""
    rows = x.reshape(-1, k)
    step = max(1, rows.shape[0] // 2048)
    sample = rows[::step][:2048]
    generator = torch.Generator(device=x.device).manual_seed(0)
    rough = sample.float() * (torch.rand(sample.shape[0], 1, device=x.device,
                                         generator=generator) * 16)
    rough[::3, ::61] *= 50
    return torch.cat((sample, rough.to(x.dtype))).contiguous()


def _close(a: torch.Tensor, b: torch.Tensor) -> bool:
    """The same but for the roundings that the kernel leaves out."""
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)) < 0.02


def _verified(key: tuple, name: str, fused, eager) -> bool:
    ok = _VERIFIED.get(key)
    if ok is None:
        with torch.no_grad():
            pairs = list(zip(fused(), eager()))
            same = _close if key[-1] == torch.float16 else torch.equal
            ok = all(same(a, b) for a, b in pairs)
        if not ok:
            print(f"[row quantizer] {name} differs from the separate passes (torch "
                  f"{torch.__version__}); using those", file=sys.stderr, flush=True)
        _VERIFIED[key] = ok
    return ok


def _comfy_quantize(rows: torch.Tensor, act: str | None = None):
    from comfy_kitchen.backends import cuda as ckc

    return ckc.quantize_int8_rowwise_convrot64(rows, GROUP, input_act=act)


def layernorm(
    x,
    norm: torch.nn.LayerNorm,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    *,
    residual=None,
    gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    quantize: bool = True,
):
    """``norm(x)`` (``* (1 + scale) + shift`` when given), with ``quantize`` as
    an :class:`Int8Activation` for ``Int8Linear``, else as a tensor like ``x``.

    With ``residual`` the input is ``x + residual`` (``x + gate * residual``
    with ``gate``), also stored to ``out``. ``x`` and ``residual`` may be lists
    of consecutive token slabs of ``[1, tokens, K]``. In BF16 bit-identical to
    ``fused_ops.gated_residual`` / the addition, ``norm``,
    ``fused_ops.modulate`` and comfy-kitchen's quantizer one after another.
    None (nothing written) when the inputs are not supported.
    """
    xs = x if isinstance(x, (list, tuple)) else [x]
    residuals = residual if isinstance(residual, (list, tuple)) else [residual] * len(xs)
    k = xs[0].shape[-1]
    rows = sum(value.shape[1] for value in xs)
    device, dtype = xs[0].device, xs[0].dtype
    affine = norm.weight is not None
    modulate = shift is not None
    vectors = [v for v in (norm.weight, norm.bias, gate, shift, scale) if v is not None]
    if (
        any(value.shape[0] != 1 or not value.numel() for value in xs)
        or k % 512 or k > 4096 or tuple(norm.normalized_shape) != (k,)
        or not all(_rows_ok(value, value.shape[1], k, dtype) for value in xs)
        or (affine and norm.bias is None)
        or any(v.dtype != dtype or v.numel() != k for v in vectors)
        or (residual is not None and (
            out is None or not _rows_ok(out, rows, k, dtype) or len(residuals) != len(xs)
            or not all(_rows_ok(r, v.shape[1], k, dtype) for r, v in zip(residuals, xs))))
        or (gate is not None and residual is None)
    ):
        fell_back("row quantizer (LayerNorm)", xs[0])
        return None
    flags = _flags(residual=residual is not None, gated=gate is not None, norm=True,
                   affine=affine, modulate=modulate, quant=quantize)
    kernel = _kernel(k, flags, dtype)
    if kernel is None:
        fell_back("row quantizer (LayerNorm)", xs[0])
        return None
    gate_row, weight, bias, factor, shift_row = (
        None if v is None else v.detach().reshape(-1).contiguous()
        for v in (gate, norm.weight, norm.bias, 1 + scale if modulate else None, shift)
    )

    def run(slabs, rows, out):
        return _run(kernel, flags, k, slabs, _outputs(rows, k, quantize, xs[0]), gate_row, out,
                    weight, bias, factor, shift_row, norm.eps)

    def fused():
        total = None if residual is None else torch.empty_like(sample)
        result = run([(sample, addend)], sample.shape[0], total)
        return [*result, *(() if total is None else (total,))]

    def eager():
        total = sample
        if residual is not None:
            total = sample + (addend if gate is None else gate_row * addend)
        value = norm(total)
        if modulate:
            value = value * factor + shift_row
        result = _comfy_quantize(value) if quantize else (value,)
        return [*result, *(() if residual is None else (total,))]

    key = (device, k, flags, dtype)
    if key not in _VERIFIED:
        sample = _check_rows(xs[0], k)
        addend = None if residual is None else _check_rows(residuals[0], k)
    if not _verified(key, "LayerNorm + quantization" if quantize else "LayerNorm", fused, eager):
        fell_back("row quantizer (LayerNorm)", xs[0])
        return None
    result = run(list(zip(xs, residuals)), rows, out)
    shape = torch.Size((1, rows, k))
    if not quantize:
        return result[0].view(shape)
    return Int8Activation(*result, shape)


def quantize_rows(x: torch.Tensor, input_act: str | None = None):
    """``x`` (``gelu_tanh(x)`` with ``input_act="gelu_tanh"``) as an
    :class:`Int8Activation`, in BF16 the same bits as comfy-kitchen's
    quantizer; None when unsupported."""
    k = x.shape[-1]
    rows = x.numel() // k
    if not rows or k % GROUP or k > 8960 or not _rows_ok(x, rows, k, x.dtype) or input_act not in (
        None, "gelu_tanh"
    ):
        fell_back("row quantizer", x)
        return None
    flags = _flags(gelu=input_act is not None)
    kernel = _kernel(k, flags, x.dtype)
    if kernel is None:
        fell_back("row quantizer", x)
        return None

    def run(value):
        rows = value.numel() // k
        return _run(kernel, flags, k, [(value, None)], _outputs(rows, k, True, x),
                    *(None,) * 6, 0.0)

    key = (x.device, k, flags, x.dtype)
    sample = None if key in _VERIFIED else _check_rows(x, k)
    if not _verified(key, "GELU + quantization" if input_act else "quantization",
                     lambda: run(sample), lambda: _comfy_quantize(sample, input_act)):
        fell_back("row quantizer", x)
        return None
    return Int8Activation(*run(x), x.shape)


__all__ = ["Int8Activation", "layernorm", "quantize_rows"]
