"""Weights kept in page-locked host memory while no stage needs them."""

from __future__ import annotations

from collections.abc import Iterable

import torch


class ParkedWeights:
    """Empties and refills the GPU storages behind a set of weights.

    The weights never change during a run: they are copied to the host on the
    first ``park`` and only uploaded again afterwards. The storages are
    emptied in place, so tensors that share one (the INT8 Q / K / V slices of
    the fused projection) stay views of it, and every reference to the
    weights stays valid.
    """

    def __init__(self, tensors: Iterable[torch.Tensor | None], pool, key):
        storages = {}
        for tensor in tensors:
            if tensor is not None and tensor.is_cuda:
                storage = tensor.untyped_storage()
                if storage.nbytes():
                    storages.setdefault(storage.data_ptr(), storage)
        self._storages = [(storage, storage.nbytes()) for storage in storages.values()]
        self.nbytes = sum(size for _, size in self._storages)
        self._pool, self._key = pool, key
        self._host: torch.Tensor | None = None
        self._parked = False

    def _pairs(self, device: torch.device):
        """(bytes on the GPU, their place in the host buffer) per storage."""
        offset = 0
        for storage, size in self._storages:
            yield (torch.empty(0, dtype=torch.uint8, device=device).set_(storage),
                   self._host[offset:offset + size])
            offset += size

    def park(self, device: torch.device) -> None:
        """Free the GPU memory (after the work queued on the current stream)."""
        if self._parked or not self._storages:
            return
        if self._host is None:
            self._host = self._pool.get(
                self._key, torch.empty(self.nbytes, dtype=torch.uint8, device="meta")
            )
            for target, host in self._pairs(device):
                host.copy_(target, non_blocking=True)
        for storage, _ in self._storages:
            storage.resize_(0)
        self._parked = True

    def restore(self, device: torch.device, stream: torch.cuda.Stream) -> None:
        """Upload the weights on ``stream``; the current stream waits for them.

        The memory is taken on the current stream (PyTorch keeps one cache
        per stream), so the upload first waits for that stream's queued work.
        """
        if not self._parked:
            return
        for storage, size in self._storages:
            storage.resize_(size)
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for target, host in self._pairs(device):
                target.copy_(host, non_blocking=True)
            done = stream.record_event()
        current.wait_event(done)
        self._parked = False


__all__ = ["ParkedWeights"]
