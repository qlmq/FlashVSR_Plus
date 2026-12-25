"""The LQ projection on the kernels of conv_kernel.py (--lq-proj-dtype fp16 / int8).

Each of its two causal convolutions (4 frames with a stride of 2, 3x3 pixels, the edge repeated)
is followed by an RMS norm over all channels and SiLU, which one kernel does here together with
the next convolution's input.

INT8: a convolution's input never lies below a known number (pixels: -1, SiLU: -0.2785), so
scale * q - LOW in UINT8 uses all 256 values, and LOW times the sum of all weights belongs to the
bias. Relative error of the result against FP32: 0.003. (The INT8 matrix products that this
replaces, with one scale per tensor, had 0.0065 and took about as long.)
"""

from __future__ import annotations

import torch

from .conv_kernel import Convolution, Frame, compile_all
from .nvrtc import NvrtcKernel

SILU_LOW = 0.27847  # SiLU's lowest value is -0.27846

_SOURCE = r"""
typedef unsigned short u16;
#define INLINE __device__ __forceinline__

INLINE float from_half(u16 v) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(v));
    return r;
}

INLINE u16 to_half(float v) {
    u16 r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(v));
    return r;
}

// The 8 values of thread ``part`` for a pixel of the output: FP16, or bytes with a scale for each
// 16 threads. OUT [pixels, C], SCALES [C / 128, pixels].
INLINE void store(float* v, char* OUT, int pixels, int pixel, int part) {
#if BYTES
    float high = 0.0157f;  // so that the scale is a normal FP16 number
    for (int k = 0; k < 8; ++k) { v[k] += LOW; high = fmaxf(high, v[k]); }
    for (int i = 1; i < 16; i *= 2) high = fmaxf(high, __shfl_xor_sync(0xFFFFFFFFu, high, i));
    const u16 scale = to_half(high * (1.f / 255.f));
    const float inverse = 1.f / from_half(scale);
    unsigned r[2] = {0, 0};
    for (int k = 0; k < 8; ++k)
        r[k / 4] |= (unsigned)__float2int_rn(fminf(fmaxf(v[k] * inverse, 0.f), 255.f)) << (k % 4 * 8);
    *(uint2*)(OUT + (size_t)pixel * C + part * 8) = make_uint2(r[0], r[1]);
    if (part % 16 == 0) ((u16*)(OUT + (size_t)pixels * C))[(size_t)(part / 16) * pixels + pixel] = scale;
#else
    u16 r[8];
    for (int k = 0; k < 8; ++k) r[k] = to_half(v[k]);
    *(uint4*)(OUT + ((size_t)pixel * C + part * 8) * 2) = *(const uint4*)r;
#endif
}

// 16x16 pixels of an LQ frame, IN [3, frames, 16 H, 16 W], are the channels (colour, line, column)
// of one pixel of the output (C is 768).
extern "C" __global__ void gather(const u16* __restrict__ IN, int frames, int frame, int H, int W, char* __restrict__ OUT) {
    const int pixel = blockIdx.x * 4 + threadIdx.x / 96, part = threadIdx.x % 96;
    if (pixel >= H * W) return;
    const int y = pixel / W * 16 + part / 2 % 16, x = pixel % W * 16 + part % 2 * 8;
    const u16* from = IN + ((size_t)(part / 32 * frames + frame) * (H * 16) + y) * (W * 16) + x;
    float v[8];
    for (int k = 0; k < 8; ++k) v[k] = from_half(from[k]);
    store(v, OUT, H * W, pixel, part);
}

// SiLU(row / its length * WEIGHT) for each row of IN [pixels, C]. WEIGHT includes the norm's sqrt(C).
extern "C" __global__ void activate(const uint4* __restrict__ IN, const float* __restrict__ WEIGHT, int pixels, char* __restrict__ OUT) {
    __shared__ float squares[C / 256];
    const int pixel = blockIdx.x, part = threadIdx.x;
    u16 given[8];
    *(uint4*)given = IN[(size_t)pixel * (C / 8) + part];
    float v[8], sum = 0.f;
    for (int k = 0; k < 8; ++k) { v[k] = from_half(given[k]); sum = fmaf(v[k], v[k], sum); }
    for (int i = 1; i < 32; i *= 2) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, i);
    if (part % 32 == 0) squares[part / 32] = sum;
    __syncthreads();
    sum = 0.f;
    for (int i = 0; i < C / 256; ++i) sum += squares[i];
    const float inverse = 1.f / fmaxf(sqrtf(sum), 1e-12f);
    for (int k = 0; k < 8; ++k) {
        const float x = v[k] * inverse * WEIGHT[part * 8 + k];
        v[k] = x / (1.f + expf(-x));
    }
    store(v, OUT, pixels, pixel, part);
}
"""


def _kernel(name: str, low: float | None, channels: int = 768) -> NvrtcKernel:
    return NvrtcKernel(_SOURCE, name, [f"-DBYTES={int(low is not None)}", f"-DLOW={low or 0.0}f",
                                       f"-DC={channels}"], 0, "the LQ projection kernel")


class LQKernels:
    """The whole projection. ``weights``: LQProjection.state_dict() in FP32."""

    def __init__(self, weights: dict[str, torch.Tensor], half: bool, device: torch.device):
        self.half = half
        self.linear = []
        while f"linear_layers.{len(self.linear)}.weight" in weights:
            name = f"linear_layers.{len(self.linear)}."
            self.linear.append([weights[name + kind].to(device, torch.float16) for kind in ("weight", "bias")])
        first_low, second_low = (None, None) if half else (1.0, SILU_LOW)
        self.first = self._convolution(weights, "conv1", first_low, device)
        self.second = self._convolution(weights, "conv2", second_low, device)
        self.norms = []
        for name in ("norm1", "norm2"):
            weight = weights[f"{name}.weight"].to(device, torch.float32).flatten()
            self.norms.append(weight * weight.numel() ** 0.5)
        self.channels = [norm.numel() for norm in self.norms]
        compile_all([self.first, self.second])
        self.gather = _kernel("gather", first_low)
        self.activate = (_kernel("activate", second_low, self.channels[0]),
                         _kernel("activate", None, self.channels[1]))

    def _convolution(self, weights, name: str, low: float | None, device) -> Convolution:
        weight = weights[f"{name}.weight"].to(device, torch.float32)  # [N, C, 4, 3, 3]
        bias = weights[f"{name}.bias"].to(device, torch.float32)
        if tuple(weight.shape[2:]) != (4, 3, 3):
            raise ValueError("unsupported LQ projection")
        return Convolution(weight.flatten(3).permute(0, 2, 3, 1)[None], bias, given="f16" if self.half else "u8",
                           out="f16", replicate=True, low=low or 0.0)

    def tensors(self) -> list[torch.Tensor]:
        """The weights, for ParkedWeights."""
        return [self.first.weight, self.second.weight, *(weight for weight, _ in self.linear)]

    def _activated(self, index: int, value: torch.Tensor, pixels: int, out: torch.Tensor) -> None:
        self.activate[index].launch((pixels,), self.channels[index] // 8,
                                    (value, self.norms[index], pixels, out))

    def __call__(self, clip: torch.Tensor, cache1, cache2):
        """``clip``: FP16 [1, 3, F, 16 H, 16 W] in [-1, 1], 4 frames or at the start of a video 1.
        Returns each linear layer's FP16 [1, H * W, C] (None at the start), and the two caches:
        the last two inputs of each convolution."""
        clip = clip.contiguous()
        _, _, count, height, width = clip.shape
        height, width = height // 16, width // 16
        pixels = height * width

        def empty(frames, channels, half=self.half):
            size = Frame.nbytes(height, width, channels, half)
            return torch.empty((frames, size), dtype=torch.uint8, device=clip.device)

        def frame(data, channels, half=self.half):
            return Frame(height, width, channels, half, data)

        given = empty(count, 768)
        for index in range(count):
            self.gather.launch((-(-pixels // 4),), 384, (clip, count, index, height, width, given[index]))
        # The first frame stands for all before it, so both results of the first call are the same.
        inputs = [given[0]] * 4 if cache1 is None else [*cache1, *given]
        middle = empty(1, self.channels[0], True)[0]
        now = empty(2, self.channels[0])
        for index in range(1 if cache1 is None else 2):
            self.first([frame(data, 768) for data in inputs[2 * index:2 * index + 4]],
                       frame(middle, self.channels[0], True))
            self._activated(0, middle, pixels, now[index])
        del middle
        if cache1 is None:
            now[1] = now[0]
            return None, given.expand(2, -1).contiguous(), now
        result = empty(1, self.channels[1], True)[0]
        self.second([frame(data, self.channels[0]) for data in (*cache2, *now)],
                    frame(result, self.channels[1], True))
        tokens = torch.empty((pixels, self.channels[1]), dtype=torch.float16, device=clip.device)
        self._activated(1, result, pixels, tokens)
        tokens = [torch.nn.functional.linear(tokens[None], weight, bias) for weight, bias in self.linear]
        return tokens, given[2:].clone(), now


__all__ = ["LQKernels"]
