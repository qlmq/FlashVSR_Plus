"""Per-stage wall-clock accounting for inference runs."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass

import torch


class StageTimer:
    """Accumulate wall-clock seconds per named stage.

    With ``synchronize`` the CUDA device is synchronized at each stage
    boundary, so asynchronous GPU work is charged to the stage that queued it.
    The few extra synchronizations per chunk are negligible next to the
    multi-second chunk times of 4K inference.
    """

    def __init__(self, device: torch.device | None = None, *, synchronize: bool = True):
        self.device = device
        self.synchronize = (
            synchronize
            and device is not None
            and device.type == "cuda"
            and torch.cuda.is_available()
        )
        self.totals: dict[str, float] = {}

    def _sync(self) -> None:
        if self.synchronize:
            torch.cuda.synchronize(self.device)

    @contextmanager
    def stage(self, name: str):
        self._sync()
        started = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            self.add(name, time.perf_counter() - started)

    def add(self, name: str, seconds: float) -> None:
        self.totals[name] = self.totals.get(name, 0.0) + seconds

    def as_dict(self) -> dict[str, float]:
        return dict(self.totals)


@dataclass(frozen=True)
class ChunkProgress:
    """Progress event for one finished stream chunk.

    ``str()`` gives the plain one-line message, so callbacks that only print
    strings keep working; rich consoles can read the fields instead.
    """

    index: int          # 1-based chunk number
    tiles: int
    frames: int         # output frames written by this chunk
    produced: int       # output frames written so far
    seconds: float      # wall-clock time of this chunk

    def __str__(self) -> str:
        return (
            f"Chunk {self.index} · {self.tiles} tile(s) · {self.frames} frames "
            f"({self.produced} total) · {self.seconds:.1f}s"
        )


def format_timings(timings: dict[str, float]) -> str:
    total = sum(timings.values())
    parts = []
    for name, seconds in sorted(timings.items(), key=lambda item: -item[1]):
        share = 100.0 * seconds / total if total > 0 else 0.0
        parts.append(f"{name} {seconds:.1f}s ({share:.0f}%)")
    return " · ".join(parts)


__all__ = ["ChunkProgress", "StageTimer", "format_timings"]
