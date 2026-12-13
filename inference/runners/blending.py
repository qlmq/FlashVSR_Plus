"""Feather-blending of decoded tiles, a few frames at a time."""

from __future__ import annotations

import ctypes
import sys

import torch

from models.strict import fell_back

_SOURCE = r"""
typedef unsigned short u16;
struct Part {
    const u16* source;      // FP16 [3, F, height, width], strides in elements
    const float* weight;    // [height, width], or null: the part fills its tile
    long long channel, frame, row;
    int top, left, height, width;
};
struct Tile {
    const float* weight;    // [height, width] in the frame, or null
    const float* total;     // [height, width] sum of its parts' weights, or null
    int top, left, height, width;
    int first, count;       // its parts
};
struct Plan {
    const float* total;     // [full_h, full_w] sum of the tiles' weights, or null
    long long full_w;
    int tiles, parts;
    Tile tile[TILES];
    Part part[PARTS];
};

// One thread per pixel and channel; x runs along rows.
extern "C" __global__ void blend(float* __restrict__ out, int out_h, int out_w, int frames,
                                 const Plan plan) {
    const int x = blockIdx.x * 64 + (threadIdx.x & 63), y = blockIdx.y * 4 + (threadIdx.x >> 6);
    const int f = blockIdx.z % frames, c = blockIdx.z / frames;
    if (x >= out_w || y >= out_h) return;
    float sum = 0.0f;
    for (int i = 0; i < plan.tiles; ++i) {
        const Tile& tile = plan.tile[i];
        const int ty = y - tile.top, tx = x - tile.left;
        if ((unsigned)ty >= (unsigned)tile.height || (unsigned)tx >= (unsigned)tile.width) continue;
        float value = 0.0f;
        for (int j = tile.first; j < tile.first + tile.count; ++j) {
            const Part& part = plan.part[j];
            const int py = ty - part.top, px = tx - part.left;
            if ((unsigned)py >= (unsigned)part.height || (unsigned)px >= (unsigned)part.width) continue;
            float v;
            asm("cvt.f32.f16 %0, %1;" : "=f"(v)
                : "h"(part.source[c * part.channel + f * part.frame + py * part.row + px]));
            // Like zeros, addcmul_ per part, then div_ by the weights' sum.
            if (part.weight == nullptr) value = v;
            else value = ADD(value, v, part.weight[(size_t)py * part.width + px]);
        }
        if (tile.total != nullptr) value = value / tile.total[(size_t)ty * tile.width + tx];
        if (tile.weight == nullptr) sum = value;
        else sum = ADD(sum, value, tile.weight[(size_t)ty * tile.width + tx]);
    }
    if (plan.total != nullptr) sum = sum / plan.total[(size_t)y * plan.full_w + x];
    out[((size_t)blockIdx.z * out_h + y) * out_w + x] = sum;
}
"""


class _Part(ctypes.Structure):
    _fields_ = [("source", ctypes.c_void_p), ("weight", ctypes.c_void_p),
                ("channel", ctypes.c_longlong), ("frame", ctypes.c_longlong),
                ("row", ctypes.c_longlong), ("top", ctypes.c_int), ("left", ctypes.c_int),
                ("height", ctypes.c_int), ("width", ctypes.c_int)]


class _Tile(ctypes.Structure):
    _fields_ = [("weight", ctypes.c_void_p), ("total", ctypes.c_void_p), ("top", ctypes.c_int),
                ("left", ctypes.c_int), ("height", ctypes.c_int), ("width", ctypes.c_int),
                ("first", ctypes.c_int), ("count", ctypes.c_int)]


_KERNELS: dict = {}  # (tiles, parts) -> (kernel, plan structure); None: not available
_VERIFIED: dict = {}  # layout -> whether the kernel matched the separate passes


def _kernel(tiles: int, parts: int):
    key = (tiles, parts)
    if key not in _KERNELS:
        from models.nvrtc import NvrtcKernel

        class Plan(ctypes.Structure):
            _fields_ = [("total", ctypes.c_void_p), ("full_w", ctypes.c_longlong),
                        ("tiles", ctypes.c_int), ("parts", ctypes.c_int),
                        ("tile", _Tile * tiles), ("part", _Part * parts)]

        try:
            kernel = NvrtcKernel(
                _SOURCE, "blend",
                [f"-DTILES={tiles}", f"-DPARTS={parts}", "-fmad=false", "-DADD(a,b,c)=__fmaf_rn(b,c,a)"],
                0, "tile blending",
            )
            _KERNELS[key] = (kernel, Plan)
        except Exception as error:
            print(f"[blending] using separate passes: {error}", file=sys.stderr, flush=True)
            _KERNELS[key] = None
    return _KERNELS[key]


def _address(value: torch.Tensor | None) -> int | None:
    return None if value is None else value.data_ptr()


class Blend:
    """The decoded tiles of one chunk, blended a few frames at a time.

    ``parts`` are (region, source, weight): the decoded frames
    ``[1,3,F,h,w]`` of a region, or another Blend (a tile decoded in
    sub-tiles). :meth:`frames` does the same float32 sums in the same order as
    blending the whole chunk at once (bit-identical), without the chunk's
    float32 frames (1.5 GiB at 4K) beside the decoder's working memory.
    """

    def __init__(self, parts, total, height: int, width: int):
        self.parts, self.total = parts, total
        self.height, self.width = height, width
        counts = {
            source.count if isinstance(source, Blend) else source.shape[2]
            for _, source, _ in parts
        }
        if len(counts) != 1:
            raise RuntimeError("tiles decoded different frame counts")
        self.count = counts.pop()

    def frames(self, start: int, stop: int, height: int | None = None,
               width: int | None = None) -> torch.Tensor:
        """Frames ``start:stop`` as float32 ``[1,3,n,height,width]`` (the top
        left part, by default all of it)."""
        height, width = height or self.height, width or self.width
        fused = self._fused(start, stop, height, width)
        if fused is not None:
            return fused
        return self._passes(start, stop)[..., :height, :width]

    def _passes(self, start: int, stop: int) -> torch.Tensor:
        blended = None
        for region, source, weight in self.parts:
            part = (
                source._passes(start, stop) if isinstance(source, Blend)
                else source[:, :, start:stop]
            )
            if weight is None:  # one tile covers everything
                return part.float()
            if blended is None:
                blended = torch.zeros(
                    1, 3, part.shape[2], self.height, self.width,
                    dtype=torch.float32, device=part.device,
                )
            region.crop(blended).addcmul_(part, weight)
        return blended.div_(self.total)

    def _fused(self, start: int, stop: int, height: int, width: int) -> torch.Tensor | None:
        """:meth:`frames` in one pass over the decoded frames; None when the
        kernel cannot run or differed from :meth:`_passes`."""
        tiles, parts = [], []
        for region, source, weight in self.parts:
            inner = source.parts if isinstance(source, Blend) else [(None, source, None)]
            tiles.append((region, weight, source.total if isinstance(source, Blend) else None,
                          len(parts), len(inner)))
            parts.extend(inner)
        tensors = [source for _, source, _ in parts]
        if len(parts) == 1:
            return None  # nothing to blend: _passes only converts it
        if not all(
            isinstance(t, torch.Tensor) and t.is_cuda and t.dtype == torch.float16
            and t.stride(-1) == 1 for t in tensors
        ):
            fell_back("tile blending", tensors[0])
            return None
        entry = _kernel(len(tiles), len(parts))
        if entry is None:
            return None
        kernel, Plan = entry
        plan = Plan(total=_address(self.total), full_w=self.width, tiles=len(tiles), parts=len(parts))
        layout = [self.height, self.width, height, width]
        for index, (region, weight, total, first, count) in enumerate(tiles):
            box = (region.top, region.left, region.height, region.width)
            plan.tile[index] = _Tile(_address(weight), _address(total), *box, first, count)
            layout.append((box, weight is None, count))
        for index, (region, source, weight) in enumerate(parts):
            source = source[:, :, start:stop]
            box = ((0, 0, *source.shape[-2:]) if region is None
                   else (region.top, region.left, region.height, region.width))
            plan.part[index] = _Part(
                source.data_ptr(), _address(weight), source.stride(1), source.stride(2),
                source.stride(3), *box,
            )
            layout.append((box, weight is None))
        count = min(stop, self.count) - start
        out = torch.empty((1, 3, count, height, width), dtype=torch.float32,
                          device=tensors[0].device)
        kernel.launch(((width + 63) // 64, (height + 3) // 4, 3 * count), 256,
                      (out, height, width, count, plan))
        key = tuple(layout)
        if key not in _VERIFIED:
            _VERIFIED[key] = torch.equal(out, self._passes(start, stop)[..., :height, :width])
            if not _VERIFIED[key]:
                print("[blending] the fused kernel differs from the separate passes; using those",
                      file=sys.stderr, flush=True)
        return out if _VERIFIED[key] else None


__all__ = ["Blend"]
