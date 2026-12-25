"""CUDA C kernels compiled at run time with NVRTC (installed with PyTorch) and
launched through the CUDA driver API on PyTorch's current stream; no compiler
or build step is needed."""

from __future__ import annotations

import ctypes
import glob
import os
import sys
from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def processors(device: torch.device) -> int:
    """How many blocks run at once with one on each streaming multiprocessor."""
    return torch.cuda.get_device_properties(device).multi_processor_count


def _library(patterns: list[str]):
    for pattern in patterns:
        for path in sorted(glob.glob(pattern), reverse=True):
            try:
                return ctypes.CDLL(path) if sys.platform != "win32" else ctypes.WinDLL(path)
            except OSError:
                continue
    raise RuntimeError(f"cannot load {patterns[0]}")


class NvrtcKernel:
    """One kernel of a CUDA C source, compiled for the current GPU.

    ``label`` names the feature in error messages; ``shared`` is the dynamic
    shared memory per block in bytes.
    """

    def __init__(self, source: str, name: str, options: list[str], shared: int, label: str):
        self.label, self.shared = label, shared
        torch.cuda.init()
        torch.zeros(1, device="cuda")  # make the primary context current
        # In torch/lib up to PyTorch 2.15, in the nvidia-cuda-nvrtc package from 2.16.
        lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        major = (torch.version.cuda or "").split(".")[0]
        nvidia = os.path.join(os.path.dirname(os.path.dirname(torch.__file__)), "nvidia",
                              f"cu{major}")
        try:
            if sys.platform == "win32":
                self.nvrtc = _library([
                    os.path.join(lib, "nvrtc64_*.dll"),
                    os.path.join(nvidia, "bin", "x86_64", "nvrtc64_*.dll")])
                self.cuda = ctypes.WinDLL("nvcuda.dll")
            else:
                self.nvrtc = _library([
                    os.path.join(lib, "libnvrtc*.so*"),
                    os.path.join(nvidia, "lib", "libnvrtc.so*"), "libnvrtc.so*"])
                self.cuda = ctypes.CDLL("libcuda.so.1")
        except (RuntimeError, OSError) as error:
            raise RuntimeError(f"{label}: {error}") from None
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (8, 0):
            raise RuntimeError(f"{label} needs an Ampere (sm_80) or newer GPU")
        self._cubin = self._compile(source, name, [f"-arch=sm_{major}{minor}", "-std=c++17",
                                                   "-default-device", *options])
        self.module = ctypes.c_void_p()
        self._check(self.cuda.cuModuleLoadData(ctypes.byref(self.module), self._cubin),
                    "cuModuleLoadData")
        self.function = ctypes.c_void_p()
        self._check(self.cuda.cuModuleGetFunction(ctypes.byref(self.function), self.module,
                                                  name.encode()), "cuModuleGetFunction")
        if shared:
            # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            self._check(self.cuda.cuFuncSetAttribute(self.function, 8, shared),
                        "cuFuncSetAttribute")

    def _check(self, code: int, what: str) -> None:
        if code != 0:
            raise RuntimeError(f"{self.label}: CUDA driver error {code} in {what}")

    def _compile(self, source: str, name: str, options: list[str]):
        nvrtc = self.nvrtc
        program = ctypes.c_void_p()

        def check(code):
            if code != 0:
                size = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
                log = ctypes.create_string_buffer(size.value)
                nvrtc.nvrtcGetProgramLog(program, log)
                raise RuntimeError(f"{self.label}: NVRTC error {code}\n"
                                   f"{log.value.decode(errors='replace')}")

        check(nvrtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(),
                                       f"{name}.cu".encode(), 0, None, None))
        array = (ctypes.c_char_p * len(options))(*[o.encode() for o in options])
        check(nvrtc.nvrtcCompileProgram(program, len(options), array))
        size = ctypes.c_size_t()
        check(nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size)))
        cubin = ctypes.create_string_buffer(size.value)
        check(nvrtc.nvrtcGetCUBIN(program, cubin))
        nvrtc.nvrtcDestroyProgram(ctypes.byref(program))
        return cubin

    def launch(self, grid: tuple[int, ...], threads: int, arguments) -> None:
        """Queue the kernel: ``grid`` blocks (up to 3 dimensions) of
        ``threads``. ``arguments``: tensors and None (passed as pointers),
        ints and floats (passed as int / float), ctypes structures (by value)
        and addresses (ctypes.c_void_p)."""
        values = []
        for argument in arguments:
            if argument is None or isinstance(argument, torch.Tensor):
                values.append(ctypes.c_void_p(0 if argument is None else argument.data_ptr()))
            elif isinstance(argument, (ctypes.Structure, ctypes.c_void_p)):
                values.append(argument)
            elif isinstance(argument, float):
                values.append(ctypes.c_float(argument))
            else:
                values.append(ctypes.c_int(int(argument)))
        params = (ctypes.c_void_p * len(values))(
            *[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in values])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        blocks = (*grid, 1, 1)[:3]
        self._check(self.cuda.cuLaunchKernel(self.function, *blocks, threads, 1, 1, self.shared,
                                             stream, params, None), "cuLaunchKernel")


__all__ = ["NvrtcKernel", "processors"]
