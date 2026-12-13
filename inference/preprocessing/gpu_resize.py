"""PIL's BICUBIC resize of the input frames, done on the GPU with the same bits.

The input used to be enlarged to the output size by PIL on the CPU, kept in
RAM at that size (25 MB per 4K frame, 50 MB with 16-bit input) and gathered
and uploaded for every tile, decoder sub-tile and color reference: about 1 GB
per 16 frames. Now the decoded frames stay as they are (SourceFrames), and
each use uploads only the source pixels of its region and enlarges them in one
CUDA C kernel (compiled with NVRTC), which also normalizes to [-1, 1].

The kernel repeats Pillow's arithmetic (src/libImaging/Resample.c):

* 8 bit: coefficients in 22-bit fixed point; the horizontal result is
  rounded and clipped to 8 bits before the vertical pass.
* 16 bit ("F" images, one per channel): sums in double, each pass stored as
  float32. The kernel sums in float32 pairs (about 45 bits) and falls back to
  double where that could round differently (about one value in a million).

Pillow applies the horizontal pass first; rows and columns outside the image
are not read (the weights of a cut-off window are renormalized). The first
frame of a job is compared with PIL's result; on a mismatch a warning is
printed and the frames are resized on the CPU as before.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import torch

_PRECISION_BITS = 32 - 8 - 2  # Pillow's fixed-point coefficients
_TAPS = 5  # BICUBIC window when enlarging: ceil(2.0) * 2 + 1

_SOURCE = r"""
typedef unsigned char u8;
typedef unsigned short u16;
struct Taps {           // one output row / column
    int first, count;
#if WIDE
    int short_k, unused; // every coefficient is a multiple of 1 / 1024
    float hi[5], lo[5]; // double coefficient = hi + lo
    double k[5];
#else
    int k[5];
#endif
};
#if WIDE
typedef u16 Pixel;
#else
typedef u8 Pixel;
#endif
#if OUT == 0
typedef u16 Out;        // BF16
__device__ __forceinline__ Out convert(float v) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return r; }
#elif OUT == 1
typedef u16 Out;        // FP16
__device__ __forceinline__ Out convert(float v) { u16 r; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(v)); return r; }
#else
typedef float Out;
__device__ __forceinline__ Out convert(float v) { return v; }
#endif
__device__ __forceinline__ int clip8(int v) { v >>= 22; return v < 0 ? 0 : (v > 255 ? 255 : v); }

#if WIDE
// (float)(sum of v[i] * k[i] in double, in order), or ``doubt`` when the last
// bits decide the rounding. ``grid``: all v are multiples of 1 / 1024 below
// 2^17. Then, or when they are of similar size, short coefficients (2x and 4x
// enlarging) make every step exact here and in double, and an exact middle
// (common there) rounds the same.
__device__ __forceinline__ float weighted(const float* v, const Taps& taps, bool grid, bool& doubt) {
    float sum = 0.0f, error = 0.0f, size = 0.0f;
    float low = 1e30f, high = 0.0f;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        if (i < taps.count) {
            float p = v[i] * taps.hi[i];
            float pe = __fmaf_rn(v[i], taps.hi[i], -p) + v[i] * taps.lo[i];
            float t = sum + p;
            float z = t - sum;
            error += ((sum - (t - z)) + (p - z)) + pe;
            sum = t;
            size += fabsf(p);
            low = fminf(low, fabsf(v[i]));
            high = fmaxf(high, fabsf(v[i]));
        }
    }
    float r = sum + error;
    float rest = error - (r - sum);
    unsigned bits = __float_as_uint(r);
    float ulp = __uint_as_float(bits & 0x7f800000u) * 1.1920928955078125e-7f;
    // Near the middle of two floats, or at a power of two, where the spacing
    // changes.
    const bool exact = taps.short_k && (grid || low * 64.0f >= high);
    doubt |= !exact && (fabsf(fabsf(rest) - 0.5f * ulp) < size * 1.1368683772161603e-13f
                        || ((bits & 0x7fffffu) == 0 && size != 0.0f));
    return r;
}
// A whole pixel in double. Not inlined: the compiler would predicate it and
// issue its slow instructions for every pixel.
__device__ __noinline__ float3 in_double(const Pixel* base, size_t stride, const Taps* tx,
                                         const Taps* ty) {
    float value[3];
    for (int c = 0; c < 3; ++c) {
        double column = 0.0;
        for (int j = 0; j < ty->count; ++j) {
            double line = 0.0;
            for (int i = 0; i < tx->count; ++i)
                line += (double)(float)base[j * stride + i * 3 + c] * tx->k[i];
            column += (double)(float)line * ty->k[j];
        }
        value[c] = (float)column;
    }
    return make_float3(value[0], value[1], value[2]);
}
#endif

// One thread per output pixel, blocks of 32x8 pixels of one frame.
extern "C" __global__ void resize(
    const Pixel* __restrict__ src, Out* __restrict__ out, const Taps* __restrict__ rows,
    const Taps* __restrict__ cols, int frames, int out_h, int out_w, int row0, int col0,
    int full_h, int full_w, int src_row0, int src_col0, int src_h, int src_w) {
    const int x = blockIdx.x * 32 + (threadIdx.x & 31);
    const int y = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int f = blockIdx.z;
    if (x >= out_w || y >= out_h) return;
    // Edge padding: rows / columns past the image repeat the last one.
    const Taps ty = rows[min(row0 + y, full_h - 1)];
    const Taps tx = cols[min(col0 + x, full_w - 1)];
    const Pixel* base = src + ((size_t)f * src_h + (ty.first - src_row0)) * src_w * 3
                        + (tx.first - src_col0) * 3;
#if WIDE
    bool doubt = false;
    float columns[3][5];
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        if (j < ty.count) {
            const Pixel* line = base + (size_t)j * src_w * 3;
            float v[3][5];
#pragma unroll
            for (int i = 0; i < 5; ++i)
                if (i < tx.count)
#pragma unroll
                    for (int c = 0; c < 3; ++c) v[c][i] = (float)line[i * 3 + c];
#pragma unroll
            for (int c = 0; c < 3; ++c) columns[c][j] = weighted(v[c], tx, true, doubt);
        }
    }
    float value[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) value[c] = weighted(columns[c], ty, tx.short_k != 0, doubt);
    if (doubt) {
        float3 exact = in_double(base, (size_t)src_w * 3, cols + min(col0 + x, full_w - 1),
                                 rows + min(row0 + y, full_h - 1));
        value[0] = exact.x;
        value[1] = exact.y;
        value[2] = exact.z;
    }
#else
    int sums[3] = {1 << 21, 1 << 21, 1 << 21};
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        if (j < ty.count) {
            const Pixel* line = base + (size_t)j * src_w * 3;
            int h[3] = {1 << 21, 1 << 21, 1 << 21};
#pragma unroll
            for (int i = 0; i < 5; ++i)
                if (i < tx.count)
#pragma unroll
                    for (int c = 0; c < 3; ++c) h[c] += (int)line[i * 3 + c] * tx.k[i];
#pragma unroll
            for (int c = 0; c < 3; ++c) sums[c] += clip8(h[c]) * ty.k[j];
        }
    }
#endif
#pragma unroll
    for (int c = 0; c < 3; ++c) {
#if WIDE
        // high_depth_to_planes: float32 steps, stored as float16.
        float v = value[c] * (float)(2.0 / 65535.0);
        v = v - 1.0f;
        v = fminf(fmaxf(v, -1.0f), 1.0f);
        u16 half;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(half) : "f"(v));
        asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(half));
#else
        // lq_to: an exact division.
        float v = (float)clip8(sums[c]) / 127.5f;
        v = v - 1.0f;
#endif
        out[(((size_t)c * frames + f) * out_h + y) * out_w + x] = convert(v);
    }
}
"""


def _bicubic(x: float) -> float:
    a = -0.5
    x = abs(x)
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1
    if x < 2.0:
        return (((x - 5) * x + 8) * x - 4) * a
    return 0.0


def _coefficients(in_size: int, out_size: int):
    """Pillow's precompute_coeffs for enlarging: first source index, count and
    double weights of every output index."""
    scale = in_size / out_size
    support = 2.0
    first = np.zeros(out_size, dtype=np.int32)
    count = np.zeros(out_size, dtype=np.int32)
    weights = np.zeros((out_size, _TAPS), dtype=np.float64)
    for index in range(out_size):
        center = (index + 0.5) * scale
        low = max(int(center - support + 0.5), 0)
        high = min(int(center + support + 0.5), in_size) - low
        values = [_bicubic(x + low - center + 0.5) for x in range(high)]
        total = 0.0
        for value in values:
            total += value
        if total != 0.0:
            values = [value / total for value in values]
        first[index], count[index] = low, high
        weights[index, :high] = values
    return first, count, weights


class _Axis:
    """The coefficient table of one axis (host arrays and a GPU copy)."""

    def __init__(self, in_size: int, out_size: int, wide: bool):
        self.size = out_size
        self.first, self.count, weights = _coefficients(in_size, out_size)
        fields = [("first", "<i4"), ("count", "<i4")]
        if wide:
            fields += [("short_k", "<i4"), ("unused", "<i4"),
                       ("hi", "<f4", _TAPS), ("lo", "<f4", _TAPS), ("k", "<f8", _TAPS)]
        else:
            fields += [("k", "<i4", _TAPS)]
        table = np.zeros(out_size, dtype=np.dtype(fields, align=True))
        table["first"], table["count"] = self.first, self.count
        if wide:
            table["k"] = weights
            table["short_k"] = np.all(weights * 1024 == np.rint(weights * 1024), axis=1)
            table["hi"] = weights.astype(np.float32)
            table["lo"] = (weights - table["hi"].astype(np.float64)).astype(np.float32)
        else:
            scaled = weights * (1 << _PRECISION_BITS)
            table["k"] = np.where(weights < 0, -0.5 + scaled, 0.5 + scaled).astype(np.int32)
        self.table = table
        self.device_table: torch.Tensor | None = None

    def on(self, device) -> torch.Tensor:
        if self.device_table is None or self.device_table.device != device:
            raw = torch.from_numpy(self.table.view(np.uint8).copy())
            self.device_table = raw.to(device)
        return self.device_table

    def span(self, start: int, stop: int) -> tuple[int, int]:
        """The source range read by outputs ``start:stop`` (clamped)."""
        low = min(start, self.size - 1)
        high = min(stop, self.size) - 1
        return int(self.first[low]), int(self.first[high] + self.count[high])


class _Region:
    """The source pixels of a region as ``[F, rows, cols, 3]`` for the pinned
    staging buffer (preprocessing.input._upload)."""

    device = torch.device("cpu")

    def __init__(self, frames, rows, cols):
        self.frames, self.rows, self.cols = frames, rows, cols
        self.dtype = torch.uint16 if frames[0].dtype != np.uint8 else torch.uint8
        self.shape = torch.Size((len(frames), rows[1] - rows[0], cols[1] - cols[0], 3))

    def numel(self) -> int:
        return math.prod(self.shape)

    def element_size(self) -> int:
        return 2 if self.dtype == torch.uint16 else 1

    def is_pinned(self) -> bool:
        return False

    def copy_into(self, out: torch.Tensor) -> torch.Tensor:
        target = out.numpy()
        for index, frame in enumerate(self.frames):
            np.copyto(target[index], frame[self.rows[0]:self.rows[1], self.cols[0]:self.cols[1]])
        return out


_KERNELS: dict = {}
_OUT = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}


def _kernel(wide: bool, dtype: torch.dtype):
    key = (wide, dtype)
    kernel = _KERNELS.get(key)
    if kernel is None:
        from models.nvrtc import NvrtcKernel

        kernel = _KERNELS[key] = NvrtcKernel(
            _SOURCE, "resize", [f"-DWIDE={int(wide)}", f"-DOUT={_OUT[dtype]}", "-fmad=false"],
            0, "GPU resize",
        )
    return kernel


class FrameResize:
    """Resizes source frames ``[H, W, 3]`` (uint8 or uint16, already cropped)
    of one size to ``height`` x ``width``: ``on_cpu(frames)`` with PIL, or
    :meth:`region` on the GPU."""

    def __init__(self, source: tuple[int, int], target: tuple[int, int], wide: bool, on_cpu):
        self.height, self.width = target
        self.wide = wide
        self.on_cpu = on_cpu
        self.rows = _Axis(source[0], target[0], wide)
        self.cols = _Axis(source[1], target[1], wide)
        self.checked = False
        self.usable = True

    @property
    def dtype(self) -> torch.dtype:
        return torch.float16 if self.wide else torch.uint8

    def region(self, frames, rows, cols, device, dtype) -> torch.Tensor | None:
        """``[1, 3, F, rows, cols]`` normalized output pixels of ``frames`` in
        ``dtype``; ``rows`` / ``cols`` (start, stop) may run past the image
        (edge padding). None when the GPU does not reproduce PIL here."""
        if not self.usable or dtype not in _OUT:
            return None
        if not self.checked:
            self.checked = True
            self.usable = self._matches_pil(frames[0], device)
            if not self.usable:
                return None
        return self._run(frames, rows, cols, device, dtype)

    def _run(self, frames, rows, cols, device, dtype) -> torch.Tensor:
        from .input import _upload

        source_rows, source_cols = self.rows.span(*rows), self.cols.span(*cols)
        source = _upload(_Region(frames, source_rows, source_cols), device)
        height, width = rows[1] - rows[0], cols[1] - cols[0]
        out = torch.empty((1, 3, len(frames), height, width), dtype=dtype, device=source.device)
        _kernel(self.wide, dtype).launch(
            ((width + 31) // 32, (height + 7) // 8, len(frames)), 256,
            (source, out, self.rows.on(source.device), self.cols.on(source.device), len(frames),
             height, width, rows[0], cols[0], self.height, self.width,
             source_rows[0], source_cols[0], source.shape[1], source.shape[2]),
        )
        return out

    def _matches_pil(self, frame, device) -> bool:
        try:
            from .input import lq_to

            result = self._run([frame], (0, self.height), (0, self.width), device, torch.float32)
            expected = lq_to(self.on_cpu([frame]), device=device, dtype=torch.float32)
            if torch.equal(result, expected):
                return True
            problem = "the result differs from PIL's"
        except Exception as error:
            problem = f"{type(error).__name__}: {error}"
        print(f"[input] resizing the input on the CPU: {problem}", file=sys.stderr, flush=True)
        return False


class SourceFrames:
    """Decoded frames standing for their resized ``[1, 3, F, H, W]`` video.

    Supports what preprocessing.stream needs of a tensor: frame slicing,
    ``repeat`` / ``repeat_interleave`` along frames and the shape. The pixels
    come from :meth:`materialize` (PIL on the CPU) or, through a LazyWindow,
    from the GPU.
    """

    ndim = 5
    device = torch.device("cpu")

    def __init__(self, frames: list, resize: FrameResize):
        self.frames, self.resize = list(frames), resize

    @property
    def shape(self) -> torch.Size:
        return torch.Size((1, 3, len(self.frames), self.resize.height, self.resize.width))

    @property
    def dtype(self) -> torch.dtype:
        return self.resize.dtype

    def element_size(self) -> int:
        return 2 if self.resize.wide else 1

    def __getitem__(self, key) -> "SourceFrames":
        if (not isinstance(key, tuple) or len(key) != 3 or not isinstance(key[2], slice)
                or key[0] != slice(None) or key[1] != slice(None)):
            raise TypeError("SourceFrames can only be sliced by frame")
        return SourceFrames(self.frames[key[2]], self.resize)

    def clone(self) -> "SourceFrames":
        return SourceFrames(self.frames, self.resize)

    def repeat(self, batch, channels, count, height, width) -> "SourceFrames":
        if (batch, channels, height, width) != (1, 1, 1, 1):
            raise ValueError("SourceFrames can only be repeated along frames")
        return SourceFrames(self.frames * count, self.resize)

    def repeat_interleave(self, count: int, dim: int) -> "SourceFrames":
        if dim != 2:
            raise ValueError("SourceFrames can only be repeated along frames")
        return SourceFrames([f for f in self.frames for _ in range(count)], self.resize)

    def materialize(self) -> torch.Tensor:
        return self.resize.on_cpu(self.frames)


__all__ = ["FrameResize", "SourceFrames"]
