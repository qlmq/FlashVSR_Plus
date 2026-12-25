"""The Tiny Decoder on the tensor cores (--decoder-kernel fp16 / int8).

models/conv_kernel.py does the convolutions, one latent frame at a time in the order of
``apply_model_with_memblocks(parallel=False)``. Besides the faster products:

* The nearest enlargement, the 1x1 convolution (TGrow) and the 3x3 one that follow each other
  are one convolution (``upsampling``): 17% less to multiply in all.
* A block's residual and ReLU are part of its last convolution.
* The level of the output's size, by far the largest, is worked through in bands of lines, and
  the levels share their scratch memory: 1 GiB for a 4K frame in one piece.

Against an FP32 decode (1080p, fast motion): fp16 70.1 dB (cuDNN: FP16 69.0, BF16 51.3), int8 45.9 dB.
int8 is every convolution but the first two: they carry the input's pixels.

The memory of a block, its input of the last frame, is one tensor of bytes: a conv_kernel.Frame.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.conv_kernel import Convolution, Frame, by_position, compile_all, upsampling
from models.nvrtc import NvrtcKernel

from .tiny_model import MemBlock, TGrow

BAND = 508  # lines of the output at a time; with the lines around them whole tiles of the kernel
INPUT = 832  # 768 of the LQ frames' pixels and 16 of the latent, and zeros up to a multiple of 64

_PACK = r"""
typedef unsigned short u16;
// A latent frame's input, OUT [h * w, INPUT]: 3 tanh(v / 3) of the pixels of four LQ frames (8x8 of
// each by colour, frame, line and column), of the latent's 16 channels, and zeros.
extern "C" __global__ void pack(const u16* __restrict__ PIXELS, int frames, const u16* __restrict__ LATENT,
                                int step, int steps, int h, int w, u16* __restrict__ OUT) {
    const int i = blockIdx.x * 256 + threadIdx.x, pixel = i / (INPUT / 8), part = i % (INPUT / 8);
    if (pixel >= h * w || part >= 98) {
        if (pixel < h * w) *(uint4*)(OUT + (size_t)i * 8) = make_uint4(0, 0, 0, 0);
        return;
    }
    const int y = pixel / w, x = pixel % w;
    u16 result[8];
    for (int k = 0; k < 8; ++k) {
        u16 value;
        if (part < 96) {
            const int frame = min(part / 8 % 4, frames - 1);  // the first one stands for four
            value = PIXELS[((size_t)(part / 32 * frames + frame) * h * 8 + y * 8 + part % 8) * w * 8 + x * 8 + k];
        } else value = LATENT[((size_t)((part - 96) * 8 + k) * steps + step) * h * w + pixel];
        float v;
        asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(value));
        v = 3.f * tanhf(v * (1.f / 3.f));
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result[k]) : "f"(v));
    }
    *(uint4*)(OUT + (size_t)i * 8) = *(const uint4*)result;
}
"""


class KernelDecoder:
    """``module``: a TAEHV with FP32 weights; ``precision``: "fp16" or "int8"."""

    def __init__(self, module, precision: str):
        layers = list(module.decoder)
        if next(module.parameters()).dtype != torch.float32:
            raise ValueError("--decoder-kernel starts from the FP32 weights")
        self.device = next(module.parameters()).device
        self.half = precision == "fp16"
        after_relu, signed = ("f16", "f16") if self.half else ("u8", "s8")
        convolutions = [layer for layer in layers if isinstance(layer, nn.Conv2d)]
        blocks = [i for i, layer in enumerate(layers) if isinstance(layer, MemBlock)]
        grows = [i for i, layer in enumerate(layers) if isinstance(layer, TGrow)]
        if (len(convolutions), len(blocks), len(grows)) != (7, 9, 3):
            raise ValueError("--decoder-kernel knows only FlashVSR's Tiny Decoder")

        def conv(layer, given, out, frames=1, **options):
            return Convolution(by_position(layer.weight, frames), layer.bias, given=given, out=out, **options)

        def enlarge(index, given, out, **options):
            grow, weight = layers[index], layers[index + 1].weight
            return [Convolution(upsampling(part[..., 0, 0], weight), None, given=given, out=out, **options)
                    for part in grow.conv.weight.chunk(grow.stride)]

        head, first, *_, last, colours = convolutions
        self.head = (conv(head, "f16", "f16", relu=True), conv(first, "f16", after_relu, relu=True))
        # Three levels of three blocks, each twice as large as the one before.
        self.levels, self.blocks = [], []
        for level in range(3):
            self.levels.append(blocks[3 * level:3 * level + 3])
            for position, index in enumerate(self.levels[-1]):
                # After an enlargement there is no ReLU.
                given = signed if level and not position else after_relu
                a, _, b, _, c = layers[index].conv
                self.blocks.append((conv(a, given, after_relu, 2, relu=True),
                                    conv(b, after_relu, after_relu, relu=True),
                                    conv(c, after_relu, after_relu, relu=True, added=given)))
        self.channels = [layers[indices[0]].conv[0].out_channels for indices in self.levels]
        self.enlarge = [enlarge(index, after_relu, signed) for index in grows[:2]]
        self.enlarge.append(enlarge(grows[2], after_relu, after_relu, relu=True))
        self.wide = last.in_channels
        # The colours are in [0, 1]; the caller's in [-1, 1].
        self.last = (conv(last, after_relu, after_relu, relu=True),
                     Convolution(by_position(colours.weight * 2), colours.bias * 2 - 1,
                                 given=after_relu, out="planar"))
        self.pack = NvrtcKernel(_PACK, "pack", [f"-DINPUT={INPUT}"], 0, "--decoder-kernel")
        compile_all([*self.head, *(c for block in self.blocks for c in block),
                     *(c for parts in self.enlarge for c in parts), *self.last])

    def _frame(self, level: int, height: int, width: int, data: torch.Tensor) -> Frame:
        return Frame(height << level, width << level, self.channels[level], self.half, data)

    def __call__(self, latents: torch.Tensor, lq, mem: list, first: bool) -> tuple[torch.Tensor, list]:
        """``latents`` [1, 16, T, h, w]; ``lq(start, count)`` gives LQ frames [1, 3, count, 8 h, 8 w] in
        [-1, 1], both FP16; ``mem``: like TAEHV.mem. ``first``: the video starts here. Returns
        the frames, FP16 [1, 3, F, 8 h, 8 w] in [-1, 1], and the memory."""
        latents = latents.contiguous()
        _, _, steps, height, width = latents.shape

        def memory(nbytes, make=torch.empty):
            return make(nbytes, dtype=torch.uint8, device=latents.device)

        sizes = [Frame.nbytes(height << level, width << level, channels, self.half)
                 for level, channels in enumerate(self.channels)]
        band = Frame.nbytes(min(BAND + 4, 8 * height), 8 * width, self.wide, self.half)
        scratch = memory(max(band, *sizes, Frame.nbytes(height, width, INPUT, True)))
        other = memory(max(band, *sizes, Frame.nbytes(height, width, self.channels[0], True)))
        # A block's input goes where the memory of the one before it was: that is free after the
        # block's first convolution. One more buffer for each level then is enough.
        spare = [memory(size) for size in sizes]
        before = {index: memory(sizes[level], torch.zeros) if mem[index] is None else mem[index]
                  for level, indices in enumerate(self.levels) for index in indices}
        now = dict(before)
        out = torch.empty((3, 4 * steps, 8 * height, 8 * width), dtype=torch.float16, device=latents.device)

        def run_level(level):
            """From the level's spare buffer to its next spare buffer."""
            frame = lambda data: self._frame(level, height, width, data)  # noqa: E731
            for position, index in enumerate(self.levels[level]):
                a, b, c = self.blocks[3 * level + position]
                x, past = spare[level], now[index]
                a([frame(x), frame(past)], frame(scratch))
                b([frame(scratch)], frame(other))
                c([frame(other)], frame(past), added=frame(x))
                now[index], spare[level] = x, past
            return frame(spare[level])

        for step in range(steps):
            start, count = (0, 1) if first and step == 0 else (4 * step - (3 if first else 0), 4)
            pixels = lq(start, count)
            given = Frame(height, width, INPUT, True, scratch)
            self.pack.launch((-(-height * width * INPUT // (8 * 256)),), 256, (
                pixels, count, latents, step, steps, height, width, given.data))
            del pixels
            result = Frame(height, width, self.channels[0], True, other)
            self.head[0]([given], result)
            self.head[1]([result], self._frame(0, height, width, spare[0]))
            small = run_level(0)
            self.enlarge[0][0]([small], self._frame(1, height, width, spare[1]))
            middle = run_level(1)
            for half, grow in enumerate(self.enlarge[1]):
                grow([middle], self._frame(2, height, width, spare[2]))
                large = run_level(2)
                for quarter, convolution in enumerate(self.enlarge[2]):
                    self._finish(large, convolution, scratch, other, out[:, 4 * step + 2 * half + quarter],
                                 out.stride(0))
        # After whole rounds (four latent frames) every memory is in its own buffer again.
        # Elsewhere it may be in another one's, which the caller is about to write to.
        mem = list(mem)
        for index, data in now.items():
            mem[index] = data if data is before[index] else data.clone()
        return out[None, :, 3 if first else 0:], mem

    def _finish(self, large: Frame, grow: Convolution, scratch, other, out, plane: int) -> None:
        """The level of the output's size, a band of lines at a time."""
        height, width = 2 * large.height, 2 * large.width
        for top in range(0, height, BAND):
            end = min(top + BAND, height)
            # Each convolution needs one line more on both sides than the next one.
            lines = max(top - 2, 0), min(end + 2, height)
            wide = Frame(height, width, self.wide, self.half, scratch, lines)
            grow([large], wide, lines=(lines[0] // 2, lines[1] // 2))
            lines = max(top - 1, 0), min(end + 1, height)
            result = Frame(height, width, self.wide, self.half, other, lines)
            self.last[0]([wide], result, lines=lines)
            self.last[1]([result], out, lines=(top, end), plane=plane)


__all__ = ["KernelDecoder"]
