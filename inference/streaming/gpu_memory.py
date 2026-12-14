"""Spend spare GPU memory on the decoder's temporal memories, and give it back.

``--decoder-mem-resident auto``: how many decoder sub-tiles fit depends on the
preset, the encoder (AV1 NVENC takes 2.2 GiB at 4K, a CPU encoder nothing) and
whatever else uses the GPU, so the running job measures it instead of
estimating: once its own memory use has settled it keeps as many as the GPU
has room for, and it gives them up again when the GPU gets full. Where the
memories wait between chunks never changes the output.
"""

from __future__ import annotations

import ctypes
import sys

import torch


class _MemoryInfo(ctypes.Structure):
    """nvmlMemory_v2_t: ``used`` leaves out what the driver reserves, like nvidia-smi."""

    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class GpuMemory:
    """The whole GPU's memory use, by every process.

    ``torch.cuda.mem_get_info`` does not show other processes on Windows, and
    NVENC runs in one (ffmpeg). NVML, part of the driver, does (3 us a call).
    """

    def __init__(self, device: torch.device):
        self._nvml = self._handle = None
        try:
            nvml = (ctypes.WinDLL("nvml.dll") if sys.platform == "win32"
                    else ctypes.CDLL("libnvidia-ml.so.1"))
            uuid = str(torch.cuda.get_device_properties(device).uuid)
            handle = ctypes.c_void_p()
            if nvml.nvmlInit_v2() == 0:
                name = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
                if nvml.nvmlDeviceGetHandleByUUID(name.encode(), ctypes.byref(handle)) == 0:
                    self._nvml, self._handle = nvml, handle
        except (OSError, AttributeError, RuntimeError):
            pass

    def read(self) -> tuple[int, int] | None:
        """(used, total) bytes, or None where NVML is not available."""
        if self._nvml is None:
            return None
        info = _MemoryInfo(version=ctypes.sizeof(_MemoryInfo) | 2 << 24)
        try:
            result = self._nvml.nvmlDeviceGetMemoryInfo_v2(self._handle, ctypes.byref(info))
        except AttributeError:  # a driver older than NVML's second memory query
            return None
        return (info.used, info.total) if result == 0 else None


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def commit_free() -> int | None:
    """Bytes Windows can still promise to programs (None on other systems).

    The limit is RAM plus page file, every reservation counts whether used or
    not, and so does GPU memory: with SVT-AV1 at 4K (it commits 20 GiB and
    uses 5) allocations fail while tens of GiB of RAM are still free.
    """
    if sys.platform != "win32":
        return None
    status = _MemoryStatus(dwLength=ctypes.sizeof(_MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.ullAvailPageFile


class ResidentBudget:
    """How many decoder sub-tile memories stay on the GPU, chunk by chunk.

    ``update`` runs between chunks. PyTorch's cache is at its high-water mark
    there, so the GPU's use then is the peak of the chunks so far.
    """

    # Add while the GPU (the encoder, the desktop and other programs included)
    # stays below the first share, and make room above the second one; PyTorch's
    # cache may still grow by up to 0.4 GiB in between. From about 95% Windows
    # moves memory to the shared kind, and a job crawls.
    TARGET = 0.87
    LIMIT = 0.90
    # Moving a memory takes about as much commit on one side as it frees on
    # the other; leave this for the difference and for the frames on their
    # way to the encoder (0.76 GiB a chunk at 4K).
    COMMIT_RESERVE = 3 << 30

    def __init__(self, gpu: GpuMemory, count: int, settle_chunks: int, commit=commit_free):
        self.gpu = gpu
        self.commit = commit
        self.count = count  # sub-tiles in the job
        self.resident = 0
        self.wait = settle_chunks  # chunks until the use of memory is known
        self.full = False  # had to make room: do not add again
        self.reserved = None
        self.note = ""  # why not all of them stay

    def update(self, subtile_bytes: int, reserved: int) -> int:
        """The number to keep during the next chunk.

        ``subtile_bytes``: one sub-tile's memories; ``reserved``: PyTorch's
        cache, whose growth means that the job has not settled yet.
        """
        usage = self.gpu.read()
        grew = reserved != self.reserved
        self.reserved = reserved
        self.wait -= 1
        if usage is None or not subtile_bytes:
            return self.resident
        used, total = usage
        room = int(total * self.TARGET) - used
        free = self.commit()
        spare = self.count if free is None else max(0, free - self.COMMIT_RESERVE) // subtile_bytes
        if used > total * self.LIMIT:
            self.resident -= min(self.resident, spare, -(room // subtile_bytes))
            self.full = True
            self.note = "GPU memory"
        elif self.wait <= 0 and not grew and not self.full and self.resident < self.count:
            added = max(0, room // subtile_bytes)
            self.note = "GPU memory" if added <= spare else "RAM + page file"
            added = min(added, spare, self.count - self.resident)
            if added:
                self.resident += added
                # Seen after the next chunk's decoder and the DiT that follows.
                self.wait = 2
        return self.resident


__all__ = ["GpuMemory", "ResidentBudget", "commit_free"]
