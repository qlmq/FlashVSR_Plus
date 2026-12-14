"""Reusable, exact-size page-locked host buffers for parked stream state.

``torch.empty(..., pin_memory=True)`` goes through PyTorch's caching host
allocator, which rounds every request up to a power of two and never returns
freed blocks to the OS. For multi-GB KV caches that are re-allocated every
chunk this can hold far more page-locked RAM than the data itself (a 1.2 GB
cache occupies a 2 GB block), and page-locked memory cannot be swapped out.

This pool instead allocates ordinary host tensors of the exact size, pins
them with ``cudaHostRegister`` and reuses one buffer per key for the whole
run, so resident host memory equals the parked state.
"""

from __future__ import annotations

import sys
from collections.abc import Hashable

import numpy as np
import torch

_PAGE = 4096


def _cuda_ok(result) -> bool:
    try:
        return int(result) == 0
    except (TypeError, ValueError):
        return str(result).rsplit(".", 1)[-1].lower() == "success"


class HostBufferPool:
    def __init__(self, pin: bool = True):
        self.pin = bool(pin) and torch.cuda.is_available()
        # key -> (tensor view, its memory, registered pointer or None)
        self._buffers: dict[Hashable, tuple[torch.Tensor, object, int | None]] = {}
        self._retired: list = []
        self.nbytes = 0

    def _reap(self) -> None:
        if self._retired:
            keep = []
            for entry, event in self._retired:
                if event.query():
                    self._release(entry)
                else:
                    keep.append((entry, event))
            self._retired = keep

    def _allocate(self, shape, dtype) -> tuple[torch.Tensor, object, int | None]:
        itemsize = torch.empty((), dtype=dtype).element_size()
        nbytes = itemsize
        for size in shape:
            nbytes *= int(size)
        if not self.pin or nbytes == 0:
            value = torch.empty(shape, dtype=dtype)
            return value, value, None
        # Page-align the registered range so neighbouring buffers never share
        # a page (overlapping registrations are rejected by the driver).
        size = (nbytes + _PAGE - 1) // _PAGE * _PAGE
        # From numpy: PyTorch's CPU allocator holds on to what is freed here
        # (3 GiB at 4K). The tensor's storage has to start with the pinned
        # range: is_pinned() looks there, and copies are synchronous without.
        backing = np.empty(size + _PAGE, dtype=np.uint8)
        offset = (-backing.ctypes.data) % _PAGE
        region = torch.from_numpy(backing[offset:offset + size])
        pointer = region.data_ptr()
        result = torch.cuda.cudart().cudaHostRegister(pointer, size, 0)
        if not _cuda_ok(result):
            print(
                f"[host memory] cudaHostRegister failed ({result}); "
                "falling back to pageable host buffers",
                file=sys.stderr, flush=True,
            )
            self.pin = False
            value = torch.empty(shape, dtype=dtype)
            return value, value, None
        value = region[:nbytes].view(dtype).view(shape)
        return value, backing, pointer

    def _release(self, entry) -> None:
        value, _, pointer = entry
        self.nbytes -= value.numel() * value.element_size()
        if pointer is not None:
            torch.cuda.cudart().cudaHostUnregister(pointer)

    def get(self, key: Hashable, like: torch.Tensor, retire_after=None) -> torch.Tensor:
        """Return this key's host buffer, (re)allocated to match ``like``.

        When the buffer is replaced, the old one is unregistered once
        ``retire_after`` (a CUDA event recorded after every queued read of the
        old buffer) has completed; without it the device is synchronized first.
        """
        self._reap()
        entry = self._buffers.get(key)
        if entry is not None:
            value = entry[0]
            if value.shape == like.shape and value.dtype == like.dtype:
                return value
            if entry[2] is not None and retire_after is not None:
                self._retired.append((entry, retire_after))
            else:
                if entry[2] is not None:
                    # Asynchronous copies may still read the old buffer.
                    torch.cuda.synchronize()
                self._release(entry)
        entry = self._allocate(tuple(like.shape), like.dtype)
        self._buffers[key] = entry
        self.nbytes += entry[0].numel() * entry[0].element_size()
        return entry[0]

    def stash(self, key: Hashable, value: torch.Tensor) -> torch.Tensor:
        """Copy a GPU tensor into this key's host buffer (stream-ordered)."""
        if value.device.type == "cpu":
            return value
        host = self.get(key, value)
        host.copy_(value, non_blocking=True)
        return host

    def drop(self, key: Hashable) -> None:
        """Free this key's buffer; no queued copy may still use it."""
        entry = self._buffers.pop(key, None)
        if entry is not None:
            self._release(entry)

    def scope(self, *prefix: Hashable) -> "ScopedHostBuffers":
        return ScopedHostBuffers(self, prefix)

    def close(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        for entry in self._buffers.values():
            self._release(entry)
        for entry, _ in self._retired:
            self._release(entry)
        self._retired = []
        self._buffers.clear()
        self.nbytes = 0


class ScopedHostBuffers:
    """A key namespace inside a HostBufferPool (e.g. one per tile)."""

    def __init__(self, pool: HostBufferPool, prefix: tuple):
        self.pool = pool
        self.prefix = prefix

    def get(self, key: Hashable, like: torch.Tensor, retire_after=None) -> torch.Tensor:
        return self.pool.get(self.prefix + (key,), like, retire_after=retire_after)

    def stash(self, key: Hashable, value: torch.Tensor) -> torch.Tensor:
        return self.pool.stash(self.prefix + (key,), value)

    def drop(self, key: Hashable) -> None:
        self.pool.drop(self.prefix + (key,))


__all__ = ["HostBufferPool", "ScopedHostBuffers"]
