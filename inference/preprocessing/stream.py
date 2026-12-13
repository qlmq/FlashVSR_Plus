# Modified from the original FlashVSR+ (2026): segment list instead of re-concatenating the buffer.
from __future__ import annotations

import math
from collections.abc import Iterator

import torch

from .gpu_resize import SourceFrames
from .padding import target_frame_count


class TemporalVideoStream:
    """Expand a source timeline on demand and release consumed LQ frames.

    Only EOF introduces temporal padding. Frame indices refer to the expanded
    model timeline, including its unique first frame.
    """

    def __init__(self, chunks: Iterator[torch.Tensor], compression: int, model_compression: int = 4):
        if compression not in (1, 2, 4) or model_compression % compression:
            raise ValueError("invalid temporal compression")
        self.chunks = iter(chunks)
        self.compression = compression
        self.repeat_factor = model_compression // compression
        self.source_frames = 0
        self.effective_frames = 0
        self.expanded_frames = 0
        self.eof = False
        # The expanded timeline is kept as a list of read-only segments, so
        # appending and releasing frames never copies the buffered video
        # (4K LQ frames are 50 MB each in float16). Windows copy only the
        # frames they return.
        self.segments: list[torch.Tensor] = []
        self.offset = 0
        self.last_frame = None
        self.max_buffer_frames = 0

    def _append(self, value: torch.Tensor) -> None:
        if not value.shape[2]:
            return
        self.segments.append(value)
        self.expanded_frames += value.shape[2]
        self.max_buffer_frames = max(self.max_buffer_frames, self.expanded_frames - self.offset)

    def ensure(self, stop: int) -> bool:
        while self.expanded_frames < stop and not self.eof:
            try:
                value = next(self.chunks)
            except StopIteration:
                self.eof = True
                if not self.source_frames:
                    raise ValueError("No frames decoded from input video")
                self.effective_frames = target_frame_count(self.source_frames, self.compression)
                missing = (self.effective_frames - self.source_frames) * self.repeat_factor
                self._append(self.last_frame.repeat(1, 1, missing, 1, 1))
                break
            if value.ndim != 5 or value.shape[:2] != (1, 3) or not value.shape[2]:
                raise ValueError("Input chunks must be nonempty [1,3,F,H,W] tensors")
            if self.last_frame is not None and value.shape[-2:] != self.last_frame.shape[-2:]:
                raise ValueError("Input chunk dimensions changed")
            first = self.source_frames == 0
            self.source_frames += value.shape[2]
            self.last_frame = value[:, :, -1:].clone()
            if isinstance(value, SourceFrames):
                # The decoded frames themselves (references, no pixels).
                if self.repeat_factor != 1 and first:
                    self._append(value[:, :, :1])
                    value = value[:, :, 1:]
                expanded = value.repeat_interleave(self.repeat_factor, dim=2)
            elif self.repeat_factor == 1:
                # Keep the prefetch thread's (numpy-owned) array as the
                # segment. Copying it here instead lowered the Windows process
                # peak by about 0.4 GiB RSS / 0.7 GiB private at 4K but cost
                # about 1.5 s of main-thread time per 180 4K frames.
                expanded = value
            elif first:
                expanded = torch.cat((value[:, :, :1], value[:, :, 1:].repeat_interleave(self.repeat_factor, dim=2)), dim=2)
            else:
                expanded = value.repeat_interleave(self.repeat_factor, dim=2)
            self._append(expanded)
        return self.expanded_frames >= stop

    def lazy_window(self, start: int, stop: int) -> LazyWindow:
        """Frames ``[start, stop)`` as a LazyWindow over the buffered segments."""
        self.ensure(stop)
        if start < self.offset or stop <= start:
            raise ValueError("Requested frames have already been released or window is empty")
        pieces = []
        position = self.offset
        for segment in self.segments:
            length = segment.shape[2]
            low, high = max(start, position), min(stop, position + length)
            if low < high:
                pieces.append(segment[:, :, low - position:high - position])
            position += length
            if position >= stop:
                break
        missing = stop - start - sum(piece.shape[2] for piece in pieces)
        if missing:
            pieces.append(self.last_frame.repeat(1, 1, missing, 1, 1))
        return LazyWindow(pieces, *pieces[0].shape[-2:])

    def window(self, start: int, stop: int, *, copy: bool = True) -> torch.Tensor:
        """Frames ``[start, stop)``. With ``copy`` False a window inside one
        buffered segment is returned as a view of it (read-only; it keeps the
        segment alive until dropped) instead of a copy."""
        window = self.lazy_window(start, stop)
        pieces = window.pieces
        if isinstance(pieces[0], SourceFrames):
            return window.materialize()
        if len(pieces) == 1:
            return pieces[0].clone() if copy else pieces[0]
        return torch.cat(pieces, dim=2)

    def release_before(self, frame: int) -> None:
        frame = min(frame, self.expanded_frames)
        while self.segments and frame > self.offset:
            length = self.segments[0].shape[2]
            if self.offset + length <= frame:
                self.segments.pop(0)
                self.offset += length
            else:
                # Copy the few remaining frames so the consumed part of the
                # segment is freed now.
                self.segments[0] = self.segments[0][:, :, frame - self.offset:].clone()
                self.offset = frame

    def projection_chunks(self, chunk_latents: int, model_compression: int, *, copy: bool = True,
                          lazy: bool = False):
        index = 0
        stride = chunk_latents * model_compression
        while self.ensure(1 + index * stride):
            start = 0 if index == 0 else 1 + index * stride
            stop = 1 + (index + 1) * stride
            value = self.lazy_window(start, stop) if lazy else self.window(start, stop, copy=copy)
            last = self.eof and self.expanded_frames < stop
            yield index, value, start, last
            index += 1

    def close(self) -> None:
        close = getattr(self.chunks, "close", None)
        if close is not None:
            close()
        self.segments = []
        self.last_frame = None


class LazyWindow:
    """A window of buffered LQ frames that is only gathered when uploaded.

    It refers to the stream's segments (views, no copy) and keeps a frame
    range and a row / column range; rows and columns past the source size
    replicate the last row / column (edge padding). Indexing narrows the
    ranges; ``copy_into`` gathers it into a destination tensor (the pinned
    staging buffer), so the CPU copies each byte once.
    """

    ndim = 5

    def __init__(self, pieces, height, width, frames=None, rows=None, cols=None):
        self.pieces = pieces
        self.height, self.width = height, width
        self.frames = frames if frames is not None else (0, sum(p.shape[2] for p in pieces))
        self.rows = rows if rows is not None else (0, height)
        self.cols = cols if cols is not None else (0, width)
        self.dtype = pieces[0].dtype
        self.device = pieces[0].device

    @property
    def shape(self) -> torch.Size:
        return torch.Size((*self.pieces[0].shape[:2], self.frames[1] - self.frames[0],
                           self.rows[1] - self.rows[0], self.cols[1] - self.cols[0]))

    def numel(self) -> int:
        return math.prod(self.shape)

    def element_size(self) -> int:
        return self.pieces[0].element_size()

    def is_pinned(self) -> bool:
        return False

    def padded(self, pad_h: int, pad_w: int) -> "LazyWindow":
        return LazyWindow(self.pieces, self.height, self.width, self.frames,
                          (self.rows[0], self.rows[1] + pad_h), (self.cols[0], self.cols[1] + pad_w))

    def __getitem__(self, key) -> "LazyWindow":
        if not isinstance(key, tuple):
            key = (key,)
        if any(k is Ellipsis for k in key):
            at = key.index(Ellipsis)
            key = key[:at] + (slice(None),) * (5 - len(key) + 1) + key[at + 1:]
        key = key + (slice(None),) * (5 - len(key))
        ranges = [None, None, self.frames, self.rows, self.cols]
        for dim, k in enumerate(key):
            if not isinstance(k, slice) or k.step not in (None, 1):
                raise TypeError("LazyWindow supports plain slices only")
            if dim < 2:
                if k != slice(None):
                    raise TypeError("LazyWindow cannot slice batch or channels")
                continue
            low, high = ranges[dim]
            start, stop, _ = k.indices(high - low)
            ranges[dim] = (low + start, low + max(start, stop))
        return LazyWindow(self.pieces, self.height, self.width, ranges[2], ranges[3], ranges[4])

    def _selected(self) -> list:
        """The pieces cut to the window's frame range."""
        (f0, f1), selected, position = self.frames, [], 0
        for piece in self.pieces:
            length = piece.shape[2]
            low, high = max(f0, position), min(f1, position + length)
            if low < high:
                selected.append(piece[:, :, low - position:high - position])
            position += length
            if position >= f1:
                break
        return selected

    def to_device(self, device, dtype: torch.dtype) -> torch.Tensor | None:
        """The window normalized to [-1, 1] on a CUDA ``device``, when its
        frames are SourceFrames that the GPU can resize; else None."""
        pieces = self._selected()
        if (
            torch.device(device).type != "cuda" or not pieces
            or not all(isinstance(piece, SourceFrames) for piece in pieces)
        ):
            return None
        if self.rows[0] >= self.height or self.cols[0] >= self.width:
            raise ValueError("LazyWindow crop starts in the padding")
        frames = [frame for piece in pieces for frame in piece.frames]
        return pieces[0].resize.region(frames, self.rows, self.cols, device, dtype)

    def copy_into(self, out: torch.Tensor) -> torch.Tensor:
        if tuple(out.shape) != tuple(self.shape):
            raise ValueError(f"LazyWindow of {tuple(self.shape)} into {tuple(out.shape)}")
        (f0, f1), (r0, r1), (c0, c1) = self.frames, self.rows, self.cols
        if r0 >= self.height or c0 >= self.width:
            raise ValueError("LazyWindow crop starts in the padding")
        rows = min(r1, self.height) - r0
        cols = min(c1, self.width) - c0
        written = 0
        for piece in self._selected():
            if isinstance(piece, SourceFrames):
                piece = piece.materialize()
            count = piece.shape[2]
            out[:, :, written:written + count, :rows, :cols].copy_(
                piece[..., r0:r0 + rows, c0:c0 + cols]
            )
            written += count
        if written != f1 - f0:
            raise RuntimeError("LazyWindow frames are not buffered")
        # Edge padding as torch.cat of the expanded last row, then column.
        if rows < r1 - r0:
            edge = out[:, :, :, rows - 1:rows, :cols]
            out[:, :, :, rows:, :cols].copy_(edge.expand(*edge.shape[:3], r1 - r0 - rows, cols))
        if cols < c1 - c0:
            edge = out[..., cols - 1:cols]
            out[..., cols:].copy_(edge.expand(*edge.shape[:4], c1 - c0 - cols))
        return out

    def materialize(self) -> torch.Tensor:
        return self.copy_into(torch.empty(self.shape, dtype=self.dtype, device=self.device))
