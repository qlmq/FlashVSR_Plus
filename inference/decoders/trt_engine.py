"""TensorRT FP16 execution of the Tiny Decoder, one latent frame per engine call.

The serial Tiny Decoder turns one latent frame into four output frames and
carries one "previous input" tensor per MemBlock from frame to frame. The
engine wraps exactly that unit, ``DecoderStep``: inputs are the latent frame
(LQ pixel-shuffle + latent channels) and the nine MemBlock memories, outputs
are the four frames and the nine updated memories. ``DecoderStep`` evaluates
the blocks in the same order as ``apply_model_with_memblocks(parallel=False)``
(bit-identical in PyTorch).

One engine is built per latent shape and cached on disk; the file name holds
the weights' fingerprint, the TensorRT version and the GPU, so any change
rebuilds it. The engine's activation memory is taken from PyTorch's caching
allocator for each segment and returned afterwards, so the DiT can reuse it.

Measured on 768x2048 sub-tiles (RTX 4070 Ti SUPER): 124 ms per latent frame
against 169 ms for the fused cuDNN BF16 path, and closer to an FP32 decode
(PSNR 65.5 dB against 59.3 dB).
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn

from . import tiny_model
from .tiny_model import MemBlock, TGrow, TPool

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "ckpts" / "tensorrt"
BUILD_WORKSPACE = 8 << 30  # the fused full-graph tactic needs about 4.4 GiB at 768x2048


def tensorrt_available() -> bool:
    try:
        import tensorrt  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


class DecoderStep(nn.Module):
    """forward(x, *mems) -> (frame_0..frame_3, *new_mems) for one latent frame."""

    def __init__(self, decoder: nn.Sequential):
        super().__init__()
        self.decoder = decoder
        self.mem_index = [i for i, b in enumerate(decoder) if isinstance(b, MemBlock)]
        if any(isinstance(b, TPool) for b in decoder):
            raise ValueError("DecoderStep does not support TPool blocks")

    def forward(self, x, *mems):
        state = dict(zip(self.mem_index, mems))
        outs = []

        def run(i, xt):
            while i < len(self.decoder):
                block = self.decoder[i]
                if isinstance(block, MemBlock):
                    new = block(xt, state[i])
                    state[i] = xt
                    xt = new
                    i += 1
                elif isinstance(block, TGrow):
                    grown = block(xt)
                    n, c, h, w = xt.shape
                    for part in grown.view(n, block.stride * c, h, w).chunk(block.stride, 1):
                        run(i + 1, part)
                    return
                else:
                    xt = block(xt)
                    i += 1
            outs.append(xt)

        run(0, x)
        run = None  # break the closure's self-reference (it would keep old memories alive)
        return (*outs, *[state[i] for i in self.mem_index])


def _mem_shapes(module, height: int, width: int) -> list[tuple[int, int, int, int]]:
    """Shapes of the MemBlock memories for a latent of ``height`` x ``width``."""
    shapes, scale = [], 1
    for block in module.decoder:
        if isinstance(block, nn.Upsample):
            scale *= int(block.scale_factor)
        elif isinstance(block, MemBlock):
            channels = block.conv[0].in_channels // 2
            shapes.append((1, channels, height * scale, width * scale))
    return shapes


def _fingerprint(module) -> str:
    digest = hashlib.sha1()
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().to("cpu", torch.float16).reshape(-1).contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()[:12]


class _Engine:
    def __init__(self, path: Path, logger):
        import tensorrt as trt

        self.trt = trt
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"cannot load TensorRT engine {path}")
        self.context = self.engine.create_execution_context(
            trt.ExecutionContextAllocationStrategy.USER_MANAGED
        )
        self.memory_size = self.engine.device_memory_size_v2
        self.runtime = runtime

    def run_segment(self, x: torch.Tensor, mems: list[torch.Tensor]):
        """x: [1, T, C, h, w] FP16. Returns ([1, 4T, 3, H, W], final memories)."""
        _, steps, _, height, width = x.shape
        frame_shape = tuple(self.engine.get_tensor_shape("frame0"))
        frames = torch.empty(
            (1, 4 * steps, *frame_shape[1:]), device=x.device, dtype=torch.float16
        )
        workspace = torch.empty(self.memory_size, device=x.device, dtype=torch.uint8)
        context = self.context
        context.set_device_memory(workspace.data_ptr(), self.memory_size)
        stream = torch.cuda.current_stream(x.device)
        mems = [m.to(torch.float16).contiguous() for m in mems]
        for t in range(steps):
            step_input = x[:, t].contiguous()
            new_mems = [torch.empty_like(m) for m in mems]
            context.set_tensor_address("x", step_input.data_ptr())
            for i, (old, new) in enumerate(zip(mems, new_mems)):
                context.set_tensor_address(f"mem{i}", old.data_ptr())
                context.set_tensor_address(f"new_mem{i}", new.data_ptr())
            for k in range(4):
                context.set_tensor_address(f"frame{k}", frames[0, 4 * t + k].data_ptr())
            if not context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("TensorRT decoder step failed")
            mems = new_mems
        # Keep the workspace alive until the queued steps have consumed it.
        workspace.record_stream(stream)
        del workspace
        return frames, mems


class TensorRTDecoderRunner:
    """Drop-in for the serial ``apply_model_with_memblocks`` path of a TAEHV module."""

    def __init__(self, module, cache_dir: str | Path | None = None,
                 log: Callable[[str], None] | None = None):
        import tensorrt as trt

        self.trt = trt
        self.module = module
        self.cache_dir = Path(cache_dir or os.environ.get("FLASHVSR_TRT_CACHE") or DEFAULT_CACHE_DIR)
        self.log = log or (lambda message: print(message, file=sys.stderr, flush=True))
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.engines: dict[tuple[int, int], _Engine] = {}
        self.step = DecoderStep(module.decoder)
        self._fingerprint: str | None = None

    # -- engine cache ---------------------------------------------------------
    def _engine_path(self, height: int, width: int) -> Path:
        if self._fingerprint is None:
            self._fingerprint = _fingerprint(self.module)
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        gpu = re.sub(r"[^A-Za-z0-9]+", "-", props.name).strip("-")
        name = (f"tcdecoder_{width * 8}x{height * 8}_fp16_{self._fingerprint}_"
                f"trt{self.trt.__version__}_{gpu}_sm{props.major}{props.minor}.plan")
        return self.cache_dir / name

    def prepare(self, height: int, width: int) -> None:
        """Load (or build and cache) the engine for a latent of height x width."""
        key = (height, width)
        if key in self.engines:
            return
        path = self._engine_path(height, width)
        if not path.exists():
            self.log(f"TensorRT: building the decoder engine for {width * 8}x{height * 8} "
                     f"(first time only, about a minute)")
            started = time.perf_counter()
            self._build(height, width, path)
            self.log(f"TensorRT: decoder engine built in {time.perf_counter() - started:.0f}s")
        self.engines[key] = _Engine(path, self.logger)

    def _build(self, height: int, width: int, path: Path) -> None:
        trt = self.trt
        device = next(self.module.parameters()).device
        x = torch.zeros(1, self.module.latent_channels, height, width, device=device,
                        dtype=torch.float16)
        mems = [torch.zeros(s, device=device, dtype=torch.float16)
                for s in _mem_shapes(self.module, height, width)]
        names_in = ["x"] + [f"mem{i}" for i in range(len(mems))]
        names_out = [f"frame{i}" for i in range(4)] + [f"new_mem{i}" for i in range(len(mems))]
        path.parent.mkdir(parents=True, exist_ok=True)
        fused = tiny_model.FUSE_CONV_RELU
        layout = getattr(self.module, "use_channels_last", False)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            onnx_path = Path(temp) / "step.onnx"
            try:
                # Plain ops in the exported graph (TensorRT fuses them itself).
                tiny_model.FUSE_CONV_RELU = False
                with torch.inference_mode():
                    torch.onnx.export(
                        self.step, (x, *mems), str(onnx_path), input_names=names_in,
                        output_names=names_out, opset_version=20, dynamo=False,
                    )
            finally:
                tiny_model.FUSE_CONV_RELU = fused
                self.module.use_channels_last = layout
            del x, mems
            torch.cuda.empty_cache()
            builder = trt.Builder(self.logger)
            network = builder.create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
            )
            parser = trt.OnnxParser(network, self.logger)
            if not parser.parse_from_file(str(onnx_path)):
                errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
                raise RuntimeError(f"TensorRT could not parse the decoder graph: {errors}")
            config = builder.create_builder_config()
            free = torch.cuda.mem_get_info(device)[0]
            config.set_memory_pool_limit(
                trt.MemoryPoolType.WORKSPACE, int(min(BUILD_WORKSPACE, max(free - (1 << 30), 1 << 30)))
            )
            blob = builder.build_serialized_network(network, config)
            if blob is None:
                raise RuntimeError("TensorRT could not build the decoder engine")
        partial = path.with_suffix(".tmp")
        partial.write_bytes(bytes(blob))
        partial.replace(path)

    # -- execution ------------------------------------------------------------
    def __call__(self, x: torch.Tensor, mem: list) -> tuple[torch.Tensor, list]:
        """x: NTCHW decoder input; mem: TAEHV.mem list. Returns (NTCHW frames, mem)."""
        _, _, _, height, width = x.shape
        self.prepare(height, width)
        index = self.step.mem_index
        current = [
            torch.zeros(shape, device=x.device, dtype=torch.float16) if mem[i] is None else mem[i]
            for i, shape in zip(index, _mem_shapes(self.module, height, width))
        ]
        frames, final = self.engines[(height, width)].run_segment(x.to(torch.float16), current)
        mem = list(mem)
        for i, value in zip(index, final):
            mem[i] = value
        return frames, mem
