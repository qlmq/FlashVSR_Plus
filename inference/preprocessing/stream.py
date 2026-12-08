# Modified from the original FlashVSR+ (2026): segment list instead of re-concatenating the buffer.
from __future__ import annotations

from collections.abc import Iterator

import torch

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
            if self.repeat_factor == 1:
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

    def window(self, start: int, stop: int, *, copy: bool = True) -> torch.Tensor:
        """Frames ``[start, stop)``. With ``copy`` False a window inside one
        buffered segment is returned as a view of it (read-only; it keeps the
        segment alive until dropped) instead of a copy."""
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

    def projection_chunks(self, chunk_latents: int, model_compression: int, *, copy: bool = True):
        index = 0
        stride = chunk_latents * model_compression
        while self.ensure(1 + index * stride):
            start = 0 if index == 0 else 1 + index * stride
            stop = 1 + (index + 1) * stride
            value = self.window(start, stop, copy=copy)
            last = self.eof and self.expanded_frames < stop
            yield index, value, start, last
            index += 1

    def close(self) -> None:
        close = getattr(self.chunks, "close", None)
        if close is not None:
            close()
        self.segments = []
        self.last_frame = None
