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

INT8 (``--decoder-int8``): the convolutions inside the MemBlocks (the three
lower-resolution levels, about 70% of the decoder's work) run as INT8 with
per-tensor activation and per-channel weight scales; the head and the
full-resolution layers, which carry the LQ pixels, stay FP16 (8 bits cost
them over 20 dB). The activation ranges are calibrated once from real decoder
inputs: the first job without a calibration file decodes with the FP16
engine and records them, and the INT8 engines are built from the next job on.

``--decoder-int8-all`` quantizes every decoder convolution the same way,
including the head and the full-resolution layers: faster, but the output
loses detail (about 32.5 dB against an FP32 decode). It keeps its own
calibration file and engines.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from . import tiny_model
from .tiny_model import MemBlock, TGrow, TPool

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "ckpts" / "tensorrt"
# Decoder segments (one sub-tile of one stream chunk each) observed to
# calibrate the INT8 activation ranges; two 3-tile 4K chunks.
INT8_CALIBRATION_SEGMENTS = 12
# Head-room over the largest calibrated activation, for brighter content.
INT8_RANGE_MARGIN = 1.25
BUILD_WORKSPACE = 8 << 30  # the fused full-graph tactic needs about 4.4 GiB at 768x2048
# Engines are built twice: a build that times its tactics serializes, besides
# the kernels, a block of zeros as large as about the engine's activation
# memory (2.7 of 2.75 GB for the INT8 768x2048 engine, 270 of 361 MB for
# FP16), and deserializing it keeps that block on the GPU (2.6 GiB of VRAM for
# the INT8 engine). Building again from the first build's timing cache picks
# the same tactics with the same speed, takes a few seconds and leaves the
# block out (55-92 MB files, 0.06 GiB of VRAM). Part of the file name, so
# engines cached before this are rebuilt.
ENGINE_FORMAT = "r2"
# Builds in all: the first (times the tactics) and up to four from its timing cache.
BUILD_PASSES = 5
# A serialized engine whose longest run of zero bytes is at least this long
# still holds the block above (257 MiB in a 344 MiB FP16 engine); the kernels
# of a clean one have none longer than 0.1 MiB.
ZERO_BLOCK_LIMIT = 16 << 20


def tensorrt_available() -> bool:
    try:
        import tensorrt  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


class DecoderStep(nn.Module):
    """forward(x, *mems) -> (frame_0..frame_3, *new_mems) for one latent frame."""

    def __init__(self, decoder: nn.Sequential, split_grow: bool = False):
        super().__init__()
        self.decoder = decoder
        self.mem_index = [i for i, b in enumerate(decoder) if isinstance(b, MemBlock)]
        if any(isinstance(b, TPool) for b in decoder):
            raise ValueError("DecoderStep does not support TPool blocks")
        # split_grow: each TGrow output frame from its own 1x1 convolution
        # (the matching rows of the weight) instead of one convolution sliced
        # by channel. With every convolution in INT8, TensorRT copies those
        # channel slices (4 x 0.65 ms per step at 2048x768); split, they go.
        self.grow_parts = nn.ModuleDict()
        if split_grow:
            for index, block in enumerate(decoder):
                if isinstance(block, TGrow):
                    weight = block.conv.weight.detach()
                    channels = weight.shape[0] // block.stride
                    parts = nn.ModuleList()
                    for k in range(block.stride):
                        part = nn.Conv2d(weight.shape[1], channels, 1, bias=False).to(weight)
                        part.weight.data.copy_(weight[k * channels:(k + 1) * channels])
                        parts.append(part)
                    self.grow_parts[str(index)] = parts

    def int8_targets(self, targets: dict[str, nn.Conv2d], amax: dict[str, float]):
        """The INT8 targets and ranges with each split TGrow convolution
        replaced by its parts (same input, so the same range)."""
        targets, amax = dict(targets), dict(amax)
        for index, parts in self.grow_parts.items():
            name = f"decoder.{index}.conv"
            if name in targets:
                del targets[name]
                for k, part in enumerate(parts):
                    targets[f"grow_parts.{index}.{k}"] = part
                    amax[f"grow_parts.{index}.{k}"] = amax[name]
        return targets, amax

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
                    if str(i) in self.grow_parts:
                        for conv in self.grow_parts[str(i)]:
                            run(i + 1, conv(xt))
                        return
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


def int8_targets(module, all_layers: bool = False) -> dict[str, nn.Conv2d]:
    """The decoder convolutions run in INT8: those inside MemBlocks (or every
    one with ``all_layers``), keyed by their parameter path under
    ``DecoderStep`` (e.g. ``decoder.5.conv.0``)."""
    if all_layers:
        return {f"decoder.{name}": layer for name, layer in module.decoder.named_modules()
                if isinstance(layer, nn.Conv2d)}
    targets = {}
    for index, block in enumerate(module.decoder):
        if isinstance(block, MemBlock):
            for position, layer in enumerate(block.conv):
                if isinstance(layer, nn.Conv2d):
                    targets[f"decoder.{index}.conv.{position}"] = layer
    return targets


def _cache_dir(cache_dir=None) -> Path:
    return Path(cache_dir or os.environ.get("FLASHVSR_TRT_CACHE") or DEFAULT_CACHE_DIR)


def _ranges_path(module, cache_dir=None, fingerprint: str | None = None,
                 all_layers: bool = False) -> Path:
    fingerprint = fingerprint or _fingerprint(module)
    kind = "int8all" if all_layers else "int8"
    return _cache_dir(cache_dir) / f"tcdecoder_{kind}_ranges_{fingerprint}.json"


def int8_calibrated(module, cache_dir=None, all_layers: bool = False) -> bool:
    """Whether the INT8 activation ranges for these decoder weights exist."""
    return _ranges_path(module, cache_dir, all_layers=all_layers).exists()


class _RangeObserver:
    """Largest absolute input of each INT8 target, from PyTorch decoder steps."""

    def __init__(self, step: DecoderStep, targets: dict[str, nn.Conv2d]):
        self.step = step
        self.amax = {name: 0.0 for name in targets}
        self.segments = 0
        self._handles = [
            conv.register_forward_pre_hook(self._hook(name)) for name, conv in targets.items()
        ]

    def _hook(self, name):
        def hook(_module, inputs):
            value = float(inputs[0].detach().abs().amax())
            if value > self.amax[name]:
                self.amax[name] = value
        return hook

    def observe(self, x: torch.Tensor, mems: list[torch.Tensor]) -> None:
        """x: [1, T, C, h, w] FP16 decoder input; mems: memories before it."""
        fused = tiny_model.FUSE_CONV_RELU
        tiny_model.FUSE_CONV_RELU = False  # fused calls bypass the hooks
        try:
            with torch.inference_mode():
                mems = list(mems)
                for t in range(x.shape[1]):
                    outputs = self.step(x[:, t], *mems)
                    mems = list(outputs[4:])
        finally:
            tiny_model.FUSE_CONV_RELU = fused
        self.segments += 1

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []


def _insert_int8_qdq(onnx_path: Path, targets: dict[str, nn.Conv2d],
                     amax: dict[str, float]) -> None:
    """Rewrite the exported FP16 graph so the INT8 targets run quantized:
    QuantizeLinear/DequantizeLinear on each target's input (per-tensor scale
    from the calibrated range) and an INT8 weight with a per-output-channel
    DequantizeLinear. TensorRT (strongly typed) turns these into INT8 convs."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(onnx_path))
    graph = model.graph
    by_weight = {f"{name}.weight": name for name in targets}
    initializers = {init.name: init for init in graph.initializer}
    # Weights renamed by the exporter are matched by value.
    if not all(name in initializers for name in by_weight):
        digests = {}
        for name, conv in targets.items():
            data = conv.weight.detach().to("cpu", torch.float16).numpy()
            digests[hashlib.sha1(data.tobytes()).hexdigest()] = f"{name}.weight"
        for init in graph.initializer:
            if init.data_type == TensorProto.FLOAT16 and len(init.dims) == 4:
                key = hashlib.sha1(numpy_helper.to_array(init).tobytes()).hexdigest()
                if key in digests:
                    by_weight[init.name] = digests[key]
                    by_weight.pop(digests[key], None)
    missing = set(targets) - set(by_weight.values())
    if missing:
        raise RuntimeError(f"INT8: decoder weights not found in the ONNX graph: {sorted(missing)[:3]}")

    new_initializers, weight_outputs, nodes = [], {}, []
    for node in graph.node:
        if node.op_type == "Conv" and node.input[1] in by_weight:
            name = by_weight[node.input[1]]
            weight_name = node.input[1]
            if weight_name not in weight_outputs:
                weight = targets[name].weight.detach().float().cpu().numpy()
                channel_max = np.abs(weight).reshape(weight.shape[0], -1).max(axis=1)
                scale = np.maximum(channel_max, 1e-8) / 127.0
                quantized = np.clip(np.rint(weight / scale[:, None, None, None]), -127, 127)
                prefix = f"{name}.int8"
                new_initializers += [
                    numpy_helper.from_array(quantized.astype(np.int8), f"{prefix}.w"),
                    numpy_helper.from_array(scale.astype(np.float16), f"{prefix}.w_scale"),
                    numpy_helper.from_array(np.zeros(len(scale), np.int8), f"{prefix}.w_zero"),
                ]
                nodes.append(helper.make_node(
                    "DequantizeLinear", [f"{prefix}.w", f"{prefix}.w_scale", f"{prefix}.w_zero"],
                    [f"{prefix}.w_dq"], name=f"{prefix}/w_dq", axis=0,
                ))
                weight_outputs[weight_name] = f"{prefix}.w_dq"
            act_scale = max(amax[name] * INT8_RANGE_MARGIN, 1e-6) / 127.0
            tag = f"{node.name or name}.int8x"
            new_initializers += [
                numpy_helper.from_array(np.array(act_scale, np.float16), f"{tag}.scale"),
                numpy_helper.from_array(np.array(0, np.int8), f"{tag}.zero"),
            ]
            nodes += [
                helper.make_node("QuantizeLinear", [node.input[0], f"{tag}.scale", f"{tag}.zero"],
                                 [f"{tag}.q"], name=f"{tag}/q"),
                helper.make_node("DequantizeLinear", [f"{tag}.q", f"{tag}.scale", f"{tag}.zero"],
                                 [f"{tag}.dq"], name=f"{tag}/dq"),
            ]
            node.input[0] = f"{tag}.dq"
            node.input[1] = weight_outputs[weight_name]
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    used = {name for node in graph.node for name in node.input}
    kept = [init for init in graph.initializer if init.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept + new_initializers)
    onnx.save(model, str(onnx_path))


def _zero_block(blob) -> int:
    """Length of the longest run of zero bytes in a serialized engine."""
    data = np.frombuffer(blob, dtype=np.uint8)
    edges = np.diff(np.concatenate(([0], (data == 0).view(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int((ends - starts).max()) if len(starts) else 0


class _Engine:
    def __init__(self, source: Path | bytes, logger):
        """``source``: a cached engine file, or the serialized engine."""
        import tensorrt as trt

        self.trt = trt
        runtime = trt.Runtime(logger)
        data = source.read_bytes() if isinstance(source, Path) else source
        self.engine = runtime.deserialize_cuda_engine(data)
        if self.engine is None:
            raise RuntimeError(f"cannot load TensorRT engine {source if isinstance(source, Path) else ''}")
        self.context = self.engine.create_execution_context(
            trt.ExecutionContextAllocationStrategy.USER_MANAGED
        )
        self.memory_size = self.engine.device_memory_size_v2
        self.runtime = runtime

    def run_segment(self, x: torch.Tensor, mems: list[torch.Tensor]):
        """x: [1, T, C, h, w] FP16. Returns ([1, 4T, 3, H, W], final memories).

        FP16 ``mems`` are overwritten (with more than one step)."""
        _, steps, _, height, width = x.shape
        frame_shape = tuple(self.engine.get_tensor_shape("frame0"))
        frames = torch.empty(
            (1, 4 * steps, *frame_shape[1:]), device=x.device, dtype=torch.float16
        )
        # 2-5 GiB. PyTorch returns its cached free memory to the driver and
        # retries on its own before it reports out of memory.
        workspace = torch.empty(self.memory_size, device=x.device, dtype=torch.uint8)
        context = self.context
        context.set_device_memory(workspace.data_ptr(), self.memory_size)
        stream = torch.cuda.current_stream(x.device)
        mems = [m.to(torch.float16).contiguous() for m in mems]
        spare = None
        for t in range(steps):
            step_input = x[:, t].contiguous()
            # Two sets of memories take turns, the caller's being one of them
            # (a third would cost 0.7 GiB for a 2048x1152 region).
            new_mems = [torch.empty_like(m) for m in mems] if spare is None else spare
            context.set_tensor_address("x", step_input.data_ptr())
            for i, (old, new) in enumerate(zip(mems, new_mems)):
                context.set_tensor_address(f"mem{i}", old.data_ptr())
                context.set_tensor_address(f"new_mem{i}", new.data_ptr())
            for k in range(4):
                context.set_tensor_address(f"frame{k}", frames[0, 4 * t + k].data_ptr())
            if not context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("TensorRT decoder step failed")
            mems, spare = new_mems, mems  # the step just queued reads ``spare``
        # Keep the workspace alive until the queued steps have consumed it.
        workspace.record_stream(stream)
        del workspace
        return frames, mems


def _quiet_logger(trt):
    """Errors only, without the out-of-memory reports of tactics the builder
    tries and skips (one asked for 13.6 GB while building an INT8 engine; the
    build still succeeds)."""

    class QuietLogger(trt.ILogger):
        def __init__(self):
            trt.ILogger.__init__(self)

        def log(self, severity, message):
            if severity > trt.ILogger.Severity.ERROR:
                return
            if "OutOfMemory" in message and "Requested size" in message:
                return
            print(f"[TRT] {message}", file=sys.stderr, flush=True)

    return QuietLogger()


class TensorRTDecoderRunner:
    """Drop-in for the serial ``apply_model_with_memblocks`` path of a TAEHV module."""

    def __init__(self, module, cache_dir: str | Path | None = None,
                 log: Callable[[str], None] | None = None, *, int8: bool = False,
                 int8_all: bool = False):
        import tensorrt as trt

        self.trt = trt
        self.module = module
        self.cache_dir = _cache_dir(cache_dir)
        self.log = log or (lambda message: print(message, file=sys.stderr, flush=True))
        self.logger = _quiet_logger(trt)
        self.engines: dict[tuple[int, int], _Engine] = {}
        self.step = DecoderStep(module.decoder)
        self._fingerprint: str | None = None
        self.int8 = bool(int8) or bool(int8_all)
        self.int8_all = bool(int8_all)
        # INT8 activation ranges (calibrated); None until a calibration exists.
        self.amax: dict[str, float] | None = None
        self.observer: _RangeObserver | None = None
        if self.int8:
            self.amax = self._load_ranges()

    @property
    def calibrated(self) -> bool:
        """Whether the engines run in INT8 (else FP16, also while calibrating)."""
        return self.int8 and self.amax is not None

    @property
    def precision(self) -> str:
        """The engines' precision for messages: 'INT8', 'INT8 (all layers)' or 'FP16'."""
        if self.calibrated:
            return "INT8 (all layers)" if self.int8_all else "INT8"
        return "FP16"

    # -- INT8 calibration -----------------------------------------------------
    def _ranges_path(self) -> Path:
        if self._fingerprint is None:
            self._fingerprint = _fingerprint(self.module)
        return _ranges_path(self.module, self.cache_dir, self._fingerprint, self.int8_all)

    def _load_ranges(self) -> dict[str, float] | None:
        path = self._ranges_path()
        if not path.exists():
            return None
        ranges = json.loads(path.read_text(encoding="utf-8"))["amax"]
        if set(ranges) != set(int8_targets(self.module, self.int8_all)):
            raise RuntimeError(f"INT8 calibration {path} does not match the decoder; delete it")
        return ranges

    def _observe(self, x: torch.Tensor, mems: list[torch.Tensor]) -> None:
        if self.observer is None:
            self.observer = _RangeObserver(self.step, int8_targets(self.module, self.int8_all))
            self.log("TensorRT INT8: calibrating the decoder from this job (the INT8 "
                     "engines are used from the next job on)")
        self.observer.observe(x, mems)
        if self.observer.segments >= INT8_CALIBRATION_SEGMENTS:
            self._save_ranges()

    def finish_calibration(self) -> None:
        """At the end of a job: save a calibration still short of
        INT8_CALIBRATION_SEGMENTS (a short job; FHD decodes one segment per
        chunk), so the next job does not calibrate again with the slower
        FP16 engines and observed PyTorch steps."""
        if self.observer is not None and self.observer.segments:
            self._save_ranges()

    def _save_ranges(self) -> None:
        observer, self.observer = self.observer, None
        observer.close()
        path = self._ranges_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"segments": observer.segments, "amax": observer.amax}
        partial = path.with_suffix(".tmp")
        partial.write_text(json.dumps(data, indent=1), encoding="utf-8")
        partial.replace(path)
        self.int8 = False  # this job stays on the FP16 engines
        self.log(f"TensorRT INT8: calibration saved ({observer.segments} segments) to {path}; "
                 "delete it to calibrate again")
        if observer.segments < INT8_CALIBRATION_SEGMENTS:
            self.log(f"TensorRT INT8: warning: calibrated from only {observer.segments} of "
                     f"{INT8_CALIBRATION_SEGMENTS} segments (a short job); brighter scenes "
                     "may clip. Delete the file after a longer job to calibrate again")

    # -- engine cache ---------------------------------------------------------
    def _engine_path(self, height: int, width: int) -> Path:
        if self._fingerprint is None:
            self._fingerprint = _fingerprint(self.module)
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        gpu = re.sub(r"[^A-Za-z0-9]+", "-", props.name).strip("-")
        precision = "fp16"
        if self.calibrated:
            ranges = json.dumps(self.amax, sort_keys=True).encode()
            # int8all2: TGrow split into per-frame convolutions (DecoderStep).
            kind = "int8all2" if self.int8_all else "int8"
            precision = f"{kind}-{hashlib.sha1(ranges).hexdigest()[:8]}"
        name = (f"tcdecoder_{width * 8}x{height * 8}_{precision}_{self._fingerprint}_"
                f"trt{self.trt.__version__}_{gpu}_sm{props.major}{props.minor}_{ENGINE_FORMAT}.plan")
        return self.cache_dir / name

    def prepare(self, height: int, width: int) -> None:
        """Load (or build and cache) the engine for a latent of height x width."""
        key = (height, width)
        if key in self.engines:
            return
        path = self._engine_path(height, width)
        if path.exists():
            self.engines[key] = _Engine(path, self.logger)
            return
        self.log(f"TensorRT: building the {self.precision} decoder engine for "
                 f"{width * 8}x{height * 8} (first time only, about a minute)")
        started = time.perf_counter()
        blob, cache = self._build(height, width, path)
        self.log(f"TensorRT: decoder engine built in {time.perf_counter() - started:.0f}s")
        if cache:
            partial = path.with_suffix(".tmp")
            partial.write_bytes(blob)
            partial.replace(path)
        self.engines[key] = _Engine(blob, self.logger)

    def _build(self, height: int, width: int, path: Path) -> tuple[bytes, bool]:
        """The serialized engine, and whether to cache it."""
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
        # The calibration hooks need the unsplit step (self.step); the
        # exported one splits the TGrow convolutions for INT8 (all layers).
        step = DecoderStep(self.module.decoder, split_grow=self.int8_all and self.calibrated)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            onnx_path = Path(temp) / "step.onnx"
            try:
                # Plain ops in the exported graph (TensorRT fuses them itself).
                tiny_model.FUSE_CONV_RELU = False
                with torch.inference_mode():
                    torch.onnx.export(
                        step, (x, *mems), str(onnx_path), input_names=names_in,
                        output_names=names_out, opset_version=20, dynamo=False,
                    )
            finally:
                tiny_model.FUSE_CONV_RELU = fused
            if self.calibrated:
                targets, amax = step.int8_targets(
                    int8_targets(self.module, self.int8_all), self.amax
                )
                _insert_int8_qdq(onnx_path, targets, amax)
            del step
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
            free = torch.cuda.mem_get_info(device)[0]
            workspace = int(min(BUILD_WORKSPACE, max(free - (1 << 30), 1 << 30)))
            timing = b""
            blob, block = None, 0
            # See ENGINE_FORMAT. Whether a build from the timing cache drops
            # the zero block varies from build to build (a 1920x1152 INT8
            # engine came out at 414 MB once and 52 MB another time, and two
            # bloated builds in a row happen), so rebuild until one comes out
            # without it, keeping the smallest.
            for attempt in range(BUILD_PASSES):
                config = builder.create_builder_config()
                config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace)
                cache = config.create_timing_cache(timing)
                config.set_timing_cache(cache, False)
                built = builder.build_serialized_network(network, config)
                if built is None:
                    raise RuntimeError("TensorRT could not build the decoder engine")
                timing = bytes(cache.serialize())
                if attempt == 0:
                    continue
                if blob is None or built.nbytes < len(blob):
                    blob, block = bytes(built), _zero_block(built)
                del built
                if block < ZERO_BLOCK_LIMIT:
                    break
        if block >= ZERO_BLOCK_LIMIT:
            self.log(f"TensorRT: warning: every build of the {self.precision} decoder engine "
                     f"kept a {block / 2**20:.0f} MiB block of zeros (that much more VRAM); "
                     f"delete {path.name} in {path.parent} to build it again")
        cache = workspace >= BUILD_WORKSPACE
        if not cache:
            # Tactics needing more workspace were left out: maybe slower.
            self.log(f"TensorRT: warning: only {free / 2**30:.1f} GiB of VRAM was free for the "
                     f"build (other programs?); the engine is used for this run only, not cached")
        return blob, cache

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
        x = x.to(torch.float16)
        if self.int8 and self.amax is None:
            self._observe(x, current)
        frames, final = self.engines[(height, width)].run_segment(x, current)
        mem = list(mem)
        for i, value in zip(index, final):
            mem[i] = value
        return frames, mem
