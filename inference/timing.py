"""Per-stage time accounting for inference runs."""

from __future__ import annotations

import os
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass

import torch

STAGE_SYNC_ENV = "FLASHVSR_STAGE_SYNC"


class StageTimer:
    """Accumulate seconds per named stage.

    On CUDA each stage is timed with events recorded on the current stream at
    its start and end, i.e. the GPU time from the stage's start to the end of
    the work it queued. Nothing is synchronized, so the CPU can queue the next
    stage while the GPU still runs the previous one: CPU work hidden under GPU
    work counts about 0, and time the GPU waits for the CPU counts to the
    stage the CPU is in. The stages sum to about the inference time. The
    events are read once they have completed (all of them in ``as_dict``).

    With ``synchronize`` (default: the ``FLASHVSR_STAGE_SYNC=1`` environment
    variable) the device is synchronized at each stage boundary instead and
    wall-clock time is taken, as before. That empties the GPU queue about 20
    times per chunk (4K Performance about 2% slower). Without CUDA, wall-clock
    time.
    """

    def __init__(self, device: torch.device | None = None, *, synchronize: bool | None = None):
        self.device = device
        cuda = device is not None and device.type == "cuda" and torch.cuda.is_available()
        if synchronize is None:
            synchronize = os.environ.get(STAGE_SYNC_ENV, "") == "1"
        self.synchronize = cuda and synchronize
        self.events = cuda and not synchronize
        self.totals: dict[str, float] = {}
        # (name, start event, end event), in recording order.
        self._pending: deque = deque()

    def _sync(self) -> None:
        if self.synchronize:
            torch.cuda.synchronize(self.device)

    def _collect(self, *, wait: bool) -> None:
        while self._pending:
            name, start, end = self._pending[0]
            if wait:
                end.synchronize()
            elif not end.query():
                return
            self._pending.popleft()
            self.add(name, start.elapsed_time(end) / 1000.0)

    @contextmanager
    def stage(self, name: str):
        if self.events:
            stream = torch.cuda.current_stream(self.device)
            start = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            try:
                yield
            finally:
                end = torch.cuda.Event(enable_timing=True)
                end.record(stream)
                self._pending.append((name, start, end))
                self._collect(wait=False)
            return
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
        self._collect(wait=True)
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


@dataclass(frozen=True)
class TemporaryFile:
    """Progress event: a temporary file the run creates and removes itself
    (left behind only if the process is killed)."""

    path: str

    def __str__(self) -> str:
        return f"Temporary file: {self.path}"


def format_timings(timings: dict[str, float]) -> str:
    total = sum(timings.values())
    parts = []
    for name, seconds in sorted(timings.items(), key=lambda item: -item[1]):
        share = 100.0 * seconds / total if total > 0 else 0.0
        parts.append(f"{name} {seconds:.1f}s ({share:.0f}%)")
    return " · ".join(parts)


__all__ = ["ChunkProgress", "StageTimer", "format_timings"]
