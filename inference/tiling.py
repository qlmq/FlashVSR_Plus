"""Spatial tile layout and feather-blend weights for tiled stream inference."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from inference.config import INPUT_MULTIPLE

# Tile origins must land on the latent grid (8 px) so the shared full-frame
# noise can be cropped exactly at each tile's latent coordinates.
TILE_ALIGN = 8


@dataclass(frozen=True)
class TileRegion:
    index: int
    top: int
    left: int
    height: int
    width: int

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def right(self) -> int:
        return self.left + self.width

    def crop(self, value: torch.Tensor) -> torch.Tensor:
        return value[..., self.top:self.bottom, self.left:self.right]


def _fit_tile(size: int, extent: int) -> int:
    if size <= extent:
        return size
    fitted = (extent // INPUT_MULTIPLE) * INPUT_MULTIPLE
    if fitted <= 0:
        raise ValueError(
            f"frame extent {extent} is smaller than the minimum tile size {INPUT_MULTIPLE}"
        )
    return fitted


def axis_positions(extent: int, tile: int, min_overlap: int) -> list[int]:
    """Evenly spaced tile origins covering ``[0, extent)`` with overlap."""
    if extent % TILE_ALIGN:
        raise ValueError(f"tiled output size must be a multiple of {TILE_ALIGN}, got {extent}")
    if tile >= extent:
        return [0]
    step = tile - min_overlap
    count = max(2, math.ceil((extent - min_overlap) / step))
    last = extent - tile
    positions = []
    for index in range(count):
        value = int(round(index * last / (count - 1) / TILE_ALIGN)) * TILE_ALIGN
        positions.append(min(max(value, 0), last))
    positions[-1] = last
    return sorted(set(positions))


def plan_tiles(height: int, width: int, tile_height: int, tile_width: int, min_overlap: int) -> list[TileRegion]:
    tile_height = _fit_tile(tile_height, height)
    tile_width = _fit_tile(tile_width, width)
    tops = axis_positions(height, tile_height, min_overlap)
    lefts = axis_positions(width, tile_width, min_overlap)
    regions = []
    for top in tops:
        for left in lefts:
            regions.append(TileRegion(len(regions), top, left, tile_height, tile_width))
    return regions


def _axis_weight(start: int, size: int, previous_end: int | None, next_start: int | None) -> torch.Tensor:
    weight = torch.ones(size, dtype=torch.float32)
    if previous_end is not None and previous_end > start:
        ramp = previous_end - start
        weight[:ramp] = (torch.arange(ramp, dtype=torch.float32) + 0.5) / ramp
    if next_start is not None and next_start < start + size:
        ramp = start + size - next_start
        tail = (torch.arange(ramp, dtype=torch.float32).flip(0) + 0.5) / ramp
        weight[size - ramp:] = torch.minimum(weight[size - ramp:], tail)
    return weight


def tile_weights(regions: list[TileRegion], height: int, width: int) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Return per-tile 2D linear feather weights and their full-frame sum.

    Ramps are applied only on sides shared with a neighbour; image borders
    keep full weight, so every output pixel has a strictly positive total.
    """
    tops = sorted({region.top for region in regions})
    lefts = sorted({region.left for region in regions})
    tile_height = regions[0].height
    tile_width = regions[0].width

    def neighbours(values, value, size):
        index = values.index(value)
        previous_end = values[index - 1] + size if index > 0 else None
        next_start = values[index + 1] if index + 1 < len(values) else None
        return previous_end, next_start

    weights = []
    total = torch.zeros(height, width, dtype=torch.float32)
    for region in regions:
        wy = _axis_weight(region.top, region.height, *neighbours(tops, region.top, tile_height))
        wx = _axis_weight(region.left, region.width, *neighbours(lefts, region.left, tile_width))
        weight = wy[:, None] * wx[None, :]
        weights.append(weight)
        total[region.top:region.bottom, region.left:region.right] += weight
    if float(total.min()) <= 0:
        raise RuntimeError("tile layout leaves uncovered output pixels")
    return weights, total


__all__ = ["TILE_ALIGN", "TileRegion", "axis_positions", "plan_tiles", "tile_weights"]
