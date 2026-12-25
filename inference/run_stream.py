# Modified from the original FlashVSR+ (2026): tiling, encoder, output path / size, kernels, precision
#   and quantization, KV options, timing report, progress events for front ends, input read-ahead,
#   start-up checks and large imports while the model loads.
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from datetime import datetime
from pathlib import Path

import torch

from inference import (
    InferenceRequest,
    TilingConfig,
    build_inference_pipeline,
)
from inference.console import Console, format_bytes, format_clock
from inference.pipeline import open_tiled_input
from inference.timing import ChunkProgress, TemporaryFile
from inference.output import CODECS, add_video_encoder_args, video_encoder_from_args
from inference.presets import INFERENCE_MODES, model_paths_for_mode, stream_config_for_mode


def _resident_count(value: str) -> int | str:
    """--decoder-mem-resident: a non-negative count, "all" or "auto"."""
    if value.strip().lower() in ("auto", "all"):
        return value.strip().lower()
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, all or auto, got {value!r}") from None
    if count < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a FlashVSR+ stream inference checkpoint"
    )
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--output", default=None,
        help="output file path; overrides --output-dir / --output-name; the codec's "
             "extension is added when it has none",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="output folder (default: the input file's folder)",
    )
    parser.add_argument(
        "--output-name", default=None,
        help="output file name; the codec's extension (.mp4, .mkv for ffv1) is added "
             "when it has none "
             "(default: <input name>-flashvsrp.mp4 / .mkv)",
    )
    parser.add_argument(
        "--height", type=int, default=None,
        help="output height; when omitted it follows the input's display aspect ratio "
             "(rounded to a multiple of 8). Without --tile / --full-frame a size that is not "
             "a multiple of 128 is processed larger and downscaled at the end",
    )
    parser.add_argument(
        "--width", type=int, default=None,
        help="output width; when omitted it follows the input's display aspect ratio",
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--benchmark",
        nargs="?", const="inference", default=None, choices=("inference", "encode"),
        help="measure without saving anything (no warm-up or repeats). inference (the "
             "default when given without a value): run everything up to the encoder "
             "(color correction, quantization to the codec's bit depth, copy to the host) "
             "and drop the frames. encode: also encode them with the selected encoder, "
             "into ffmpeg's null muxer (no file, no audio mux)",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--decode-every", default="auto",
                        help="auto loads the full input; a positive multiple of 4 enables incremental reading and decoding (ignored with --tile / --full-frame)")
    parser.add_argument(
        "--hardware-profile",
        choices=["auto", "generic"],
        default="auto",
        help="backend policy: auto detects installed GPU kernels; generic uses SDPA",
    )
    parser.add_argument(
        "--attn-kernel",
        choices=["auto", "sdpa", "block_sparse", "triton_block_sparse", "fp16_block_sparse",
                 "int8_block_sparse"],
        default="auto",
        help="override the causal/sparse stream attention backend "
        "(int8_block_sparse: the products and the KV cache in INT8, 2.9x the speed of block_sparse "
        "with half the KV memory and transfers, output changes slightly; fp16_block_sparse: only "
        "with --dit-dtype fp16, whose auto it is, 1.6x the speed, closer to FP32 than block_sparse)",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--mode",
        choices=INFERENCE_MODES,
        default="turbo",
        help="inference preset: turbo uses hybrid-b25; base and v1 disable hybrid routing",
    )
    parser.add_argument(
        "--ckpt-dir",
        default=None,
        help="override the mode checkpoint directory containing dit.safetensors and lq_proj_in.safetensors",
    )
    parser.add_argument(
        "--serial-tiny-decoder",
        action="store_true",
        help="force strict serial TinyDecoder execution",
    )
    parser.add_argument(
        "--tiny-decoder-mode",
        choices=["auto", "serial", "parallel"],
        default="auto",
        help="TinyDecoder mode: auto, serial, or full temporal parallel",
    )
    parser.add_argument(
        "--tiny-decoder-channels-last",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use channels-last BF16 TinyDecoder convolutions (default: true)",
    )
    parser.add_argument(
        "--cf",
        "--color-correction",
        dest="color_correction",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="enable low-frequency color correction (default: disabled)",
    )
    parser.add_argument(
        "--color-correction-levels",
        type=int,
        default=5,
        help="wavelet color-correction levels (default: 5)",
    )
    parser.add_argument(
        "--color-correction-chunk-size",
        type=int,
        default=16,
        help="frames processed per color-correction chunk (default: 16)",
    )
    parser.add_argument(
        "--offload-original-cache",
        action="store_true",
        help="keep original-attention layer KV caches on CPU between stream chunks",
    )
    parser.add_argument(
        "--cache-offload-mode",
        choices=["auto", "never", "always"],
        default="auto",
        help="stream KV policy: auto by resolution/VRAM, or force never/always",
    )
    parser.add_argument(
        "--temporal-compression",
        "--temporal_compression",
        type=int,
        choices=[1, 2, 4],
        default=4,
        help="effective temporal compression: 4 is default, 1 disables temporal compression",
    )
    parser.add_argument(
        "--temporal-merge",
        "--temporal_merge",
        choices=["gaussian", "first"],
        default="gaussian",
        help="how repeated decoded frames are collapsed when temporal compression is 1 or 2",
    )
    parser.add_argument(
        "--temporal-gaussian-sigma",
        "--temporal_gaussian_sigma",
        type=float,
        default=1.0,
        help="Gaussian sigma used by --temporal-merge gaussian",
    )
    parser.add_argument(
        "--tile",
        action="store_true",
        help="split each frame into overlapping spatial tiles (for 4K output on 16 GB GPUs); "
             "tiles are blended in memory and --cf color correction runs on the merged frame",
    )
    parser.add_argument(
        "--full-frame",
        action="store_true",
        help="process the whole frame without tiling (4K on 16 GB GPUs): every layer's KV "
             "cache is kept in host RAM between chunks; the frame is padded to a multiple "
             "of 128 internally and cropped back",
    )
    parser.add_argument(
        "--ffn-chunk-tokens",
        type=int,
        default=None,
        help="process the DiT FFN in token slabs of this size to bound VRAM; 0 disables. "
             "Default: 16384 with --dit-quant int8 (a slab that fits the GPU's L2 cache is a few "
             "%% faster; the output is the same), else 32768 with --full-frame (about 130k tokens "
             "per chunk), else 0 like the original. With BF16 Linear layers the slab size can "
             "change the output by rounding (PSNR ~58 dB)",
    )
    # Attention reach (trades quality for speed; the defaults are the released model's).
    parser.add_argument(
        "--sparse-topk-ratio", type=float, default=2.5,
        help="top-k budget of the sparse (original) layers, in spatial-grid units; "
             "smaller attends to fewer key blocks (default: 2.5)",
    )
    parser.add_argument(
        "--kv-cache-blocks", type=int, default=3,
        help="temporal KV cache length of the sparse (original) layers, in 2-frame "
             "latent blocks; smaller is faster and uses less RAM (default: 3)",
    )
    parser.add_argument("--tile-height", type=int, default=1152,
                        help="tile height in output pixels, multiple of 128 (default: 1152)")
    parser.add_argument("--tile-width", type=int, default=2048,
                        help="tile width in output pixels, multiple of 128 (default: 2048)")
    parser.add_argument(
        "--tile-auto",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="with --tile, choose the tile size per video so the DiT and decoder process "
             "the fewest pixels (overlaps, padding and decoder sub-tiles included); "
             "--tile-height / --tile-width are ignored (default: false)",
    )
    parser.add_argument("--tile-max-pixels", type=int, default=768 * 3840,
                        help="largest tile area --tile-auto may choose, in output pixels "
                             "(default: 2949120 = 768x3840, fits 16 GB with --kv-prefetch)")
    parser.add_argument("--tile-overlap", type=int, default=32,
                        help="minimum overlap between tiles in pixels, multiple of 8 (default: 32)")
    parser.add_argument("--decoder-tile-height", type=int,
                        help="decode regions taller/wider than this in overlapping sub-tiles to "
                             "bound decoder VRAM; multiple of 128, 0 disables (default: 1152, "
                             "with --decoder-kernel 0)")
    parser.add_argument("--decoder-tile-width", type=int,
                        help="decoder sub-tile width, multiple of 128, 0 disables (default: 2048, "
                             "with --decoder-kernel 0)")
    parser.add_argument("--decoder-tile-overlap", type=int, default=128,
                        help="minimum decoder sub-tile overlap in pixels, multiple of 8 (default: 128)")
    parser.add_argument("--color-correction-batch", type=int, default=4,
                        help="with --tile / --full-frame, frames per GPU batch of the --cf color "
                             "correction on the merged frames (default: 4)")
    parser.add_argument(
        "--decoder-mem-resident",
        type=_resident_count,
        default="auto",
        metavar="N|all|auto",
        help="with --tile / --full-frame, keep the decoder's temporal memory of the first N "
             "decoder sub-tiles (or all) on the GPU between chunks instead of host memory: "
             "faster for 0.5 GiB (4K tiles) to 0.74 GiB (FHD, 4K full frame) of VRAM per "
             "sub-tile, with --decoder-kernel for a whole 4K frame 2.6 (fp16) or 1.3 GiB (int8); "
             "auto: as many as keep the whole GPU (encoder, desktop and other "
             "programs included) below 90%% of its memory (default: auto, numerically identical)",
    )
    parser.add_argument(
        "--kv-prefetch",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="with --tile / --full-frame, copy the next layer's KV cache to the GPU while "
             "the current layer computes; needs ~1 GiB extra VRAM: ~3%% faster with "
             "768x3840 tiles and --dit-quant int8, slower when VRAM is tight "
             "(default: false, numerically identical)",
    )
    parser.add_argument(
        "--input-depth",
        choices=("auto", "8", "16"),
        default="8",
        help="precision of the decoded input: 8 = 8-bit RGB (original behavior); 16 = "
             "16-bit RGB resized in float, keeping the gradations of 10/12-bit sources "
             "(about 7%% slower); auto = 16 for sources above 8 bits, else 8 (default: 8)",
    )
    parser.add_argument(
        "--cross-attn-dedup",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="attend to each distinct prompt token once in cross-attention, weighting "
             "repeated (padding) tokens by their count: 64 keys instead of 512; the same "
             "math, but the result differs by rounding (default: false)",
    )
    parser.add_argument(
        "--decoder-kernel",
        choices=("none", "fp16", "int8"),
        default="none",
        help="run the Tiny Decoder on this repository's convolution kernels instead of cuDNN, "
             "without sub-tiles, made from its FP32 weights. fp16: 2.5x the speed and much closer to "
             "an FP32 decode (70 dB); int8: 4.1x the speed (46 dB). Needs an Ampere (sm_80) or newer "
             "GPU (default: none)",
    )
    parser.add_argument(
        "--lq-proj-dtype",
        choices=("fp16", "bf16", "int8", "int4"),
        default="bf16",
        help="LQ projection (the input-side conv stack) precision; bf16 is the original "
             "(the model dtype); fp16 and int8 run on this repository's convolution kernels, made "
             "from the FP32 weights: fp16 is 1.6x as fast as bf16 and much closer to FP32; int8 is "
             "3x as fast and nearly as close; int4 runs the convolutions as W4A4 GEMMs like "
             "--dit-quant w4a4 (faster, visibly less precise) (default: bf16)",
    )
    parser.add_argument(
        "--dit-dtype",
        choices=("bf16", "fp16"),
        default="bf16",
        help="working precision of the DiT; bf16 is the original; fp16 is faster (its matrix "
             "products and attention add up in FP16 what bf16 needs FP32 for) and much closer to "
             "an FP32 DiT, also with --dit-quant int8. Without --decoder-kernel the Tiny Decoder "
             "has it too (default: bf16)",
    )
    parser.add_argument(
        "--dit-quant",
        choices=("none", "int8", "w4a4"),
        default="none",
        help="run the DiT's 240 large Linear layers as quantized GEMMs, with at least 1.2 GiB less "
             "VRAM. int8: comfy-kitchen INT8 GEMMs (ConvRot, per-channel weights; about 17%% faster). "
             "w4a4: INT4 weights and activations (Ampere or newer; another 6%% faster, less precise: "
             "about 30 dB against an FP32 DiT) (default: none)",
    )
    parser.add_argument(
        "--no-audio", dest="audio", action="store_false",
        help="write the video only, straight to the output: the input's audio and "
             "chapters are not muxed in (default: they are)",
    )
    parser.add_argument(
        "--progress-json",
        action="store_true",
        help="also print machine-readable progress lines ('@@progress {json}') for "
             "front ends (such as Migaki), and stop the run like Ctrl+C on a 'cancel' "
             "line on stdin (default: false)",
    )
    add_video_encoder_args(parser)
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


PROGRESS_PREFIX = "@@progress "


# Exit status of a canceled run (Ctrl+C, or "cancel" from a front end).
CANCELED_EXIT_CODE = 130


def _watch_cancel() -> None:
    """With --progress-json (started by a front end): a "cancel" line on stdin
    stops the run like Ctrl+C, so the encoder is stopped and the temporary
    files are removed. A front end has no console to send Ctrl+C to, and killing
    the process would leave them behind. Raised in the main thread once it
    returns from what it is waiting for (a CUDA sync, a queue).

    Every ffmpeg this process starts must get its own stdin (a pipe for the
    encoder, DEVNULL elsewhere): ffmpeg polls stdin for key presses, and on a
    handle shared with this thread's blocking read it waits for that read to
    end (the SVT-AV1 test encode hung for minutes)."""
    import _thread

    if sys.stdin is None:
        return

    def watch() -> None:
        try:
            for line in sys.stdin:
                if line.strip() == "cancel":
                    _thread.interrupt_main()
                    return
        except (OSError, ValueError):
            pass

    threading.Thread(target=watch, name="cancel-watch", daemon=True).start()


def _preload_modules(args: argparse.Namespace) -> None:
    """Import comfy_kitchen (about 2 s, with torch._dynamo) on a thread if the
    setup is going to, so that it loads during the checks and the weight
    loading. A failed import is ignored here; the import where the package is
    used raises it again."""
    if args.dit_quant != "int8":
        return
    # The DiT is built on the meta device, where the first random
    # initialization imports this module and sympy (about 490 modules,
    # 0.5 s); comfy_kitchen imports them too. Two threads importing the
    # same modules at once can see one partly initialized, so this thread
    # imports them first (the build would anyway).
    try:
        import torch.fx.experimental.symbolic_shapes  # noqa: F401
    except ImportError:
        pass

    def load() -> None:
        try:
            import comfy_kitchen  # noqa: F401
        except Exception:
            pass

    threading.Thread(target=load, name="preload", daemon=True).start()


def _check_result(future: Future):
    """The result of a start-up check, raising its error. Waits in short
    steps: on Windows a wait without a timeout cannot be interrupted (Ctrl+C,
    a front end's cancel)."""
    while not future.done():
        wait_futures([future], timeout=0.1)
    return future.result()


def _ignored_options(args: argparse.Namespace) -> list[str]:
    """Warnings for options that have no effect with the others given."""
    defaults = build_parser()
    split = args.tile or args.full_frame

    def given(*names: str) -> str:
        """The flags among ``names`` (argparse dests) not at their default."""
        flags = []
        for name in names:
            default, value = defaults.get_default(name), getattr(args, name)
            if str(value) != str(default):
                flag = "--" + name.replace("_", "-")
                flags.append("--no-" + flag[2:] if default is True and value is False else flag)
        return " / ".join(flags)

    rules = []
    tile_only = ("tile_auto", "tile_height", "tile_width", "tile_max_pixels", "tile_overlap")
    if split:
        rules += [
            (given("cache_offload_mode", "offload_original_cache"),
             "with --tile / --full-frame (every layer's KV cache is kept in host RAM)"),
            (given("decode_every"),
             "with --tile / --full-frame (input is always read in segments and decoded every "
             "4-latent stream chunk)"),
        ]
        if args.full_frame:
            rules.append((given(*tile_only), "with --full-frame (the frame is one tile)"))
        elif not args.tile_auto:
            rules.append((given("tile_max_pixels"), "without --tile-auto"))
    else:
        rules += [
            (given(*tile_only), "without --tile"),
            (given("decoder_tile_height", "decoder_tile_width", "decoder_tile_overlap",
                   "kv_prefetch", "color_correction_batch"),
             "without --tile / --full-frame"),
            (given("decoder_mem_resident"),
             "without --tile / --full-frame (the decoder memory moves to host memory once per "
             "--decode-every segment)"),
        ]
    if args.decoder_kernel != "none":
        rules.append((given("tiny_decoder_mode", "serial_tiny_decoder", "tiny_decoder_channels_last"),
                      "with --decoder-kernel"))
    if not args.color_correction:
        rules.append((given("color_correction_levels", "color_correction_chunk_size",
                            *(("color_correction_batch",) if split else ())), "without --cf"))
    if args.temporal_compression == 4:
        rules.append((given("temporal_merge", "temporal_gaussian_sigma"),
                      "with --temporal-compression 4"))
    family = CODECS[args.video_codec].family
    if family == "nvenc":
        rules.append((given("video_threads"), f"with {args.video_codec} (a GPU encoder)"))
    for name, owner in (("x265_params", "x265"), ("x264_params", "x264"),
                        ("svtav1_params", "svtav1"), ("nvenc_options", "nvenc")):
        if family != owner:
            rules.append((given(name), f"with {args.video_codec}"))
    if not args.audio:
        rules.append((given("audio_fallback"), "with --no-audio"))
    return [
        f"{flags} {'are' if ' / ' in flags else 'is'} ignored {why}" for flags, why in rules if flags
    ]


def _emit(enabled: bool, event: str, **fields) -> None:
    """Print one machine-readable progress line (see --progress-json)."""
    if enabled:
        import json

        # One write with the newline: the encoder's ffmpeg shares this pipe
        # (merged with stderr by a front end) and could land between two writes.
        sys.stdout.write(
            PROGRESS_PREFIX + json.dumps({"event": event, **fields}, ensure_ascii=False) + "\n"
        )
        sys.stdout.flush()


def _peak_process_ram_gib() -> float | None:
    """Peak resident memory of this process, if the platform exposes it."""
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None)  # Windows
        if peak:
            return peak / 1024**3
    try:
        import resource
    except ImportError:
        return None
    import sys
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is bytes on macOS and KiB on Linux.
    return peak / 1024**3 if sys.platform == "darwin" else peak / 1024**2


def _probe_input(path: str, input_depth: str):
    """(decode depth 8 or 16, probe or None, probe error or None)."""
    from inference.preprocessing.input import probe_video

    try:
        probe = probe_video(Path(path).expanduser())
    except ValueError as error:
        return (16 if input_depth == "16" else 8), None, error
    if input_depth == "auto":
        depth = 16 if probe.bit_depth > 8 else 8
    else:
        depth = int(input_depth)
    return depth, probe, None


def _report_input(console: Console, path: str, depth: int, probe, error, counter) -> None:
    """Show the input and how it will be decoded, warn about interlaced
    sources."""
    console.row("Input", console.bold(str(Path(path).expanduser())))
    if probe is None:
        console.warn(f"could not probe input ({error})")
        return
    matrix = probe.color_matrix.upper().replace("BT", "BT.")
    source = "" if probe.matrix_tagged else " (assumed)"
    parts = [f"{probe.width}×{probe.height}"]
    if probe.fps:
        parts.append(f"{probe.fps:g} fps")
    frames = _input_frame_count(counter, probe)
    if frames is not None:
        parts.append(f"{frames[0]} frames" if frames[1] else f"≈{frames[0]} frames")
    parts.append(f"{matrix} {probe.color_range}{source}")
    if abs(probe.pixel_aspect - 1.0) > 1e-3:
        parts.append(f"SAR {probe.pixel_aspect:.4g}")
    decode = console.paint(f"→ {depth}-bit RGB", "36")
    console.cont(f"{' · '.join(parts)} · {probe.pixel_format or '?'} {decode}")
    if probe.field_order is not None:
        console.warn(
            f"flagged as interlaced ({probe.field_order}); combing would be enlarged. "
            "Deinterlace / IVTC beforehand if the content is really interlaced."
        )
    if probe.bit_depth > 8 and depth == 8:
        console.note(
            f"the source is {probe.bit_depth}-bit but is decoded as 8-bit; "
            "--input-depth 16 keeps its gradations"
        )


def _input_frame_count(counter, probe) -> tuple[int, bool] | None:
    """(frame count, exact?) of the input: the FrameCounter's once it has
    finished, until then (or when it fails) estimated from duration x fps."""
    if counter.count is not None:
        return counter.count, True
    if probe is not None and probe.estimated_frames:
        return probe.estimated_frames, False
    return None


def _total_ram_gib() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return psutil.virtual_memory().total / 1024**3


OUTPUT_SUFFIX = "-flashvsrp"
# FFN token slab sizes unless --ffn-chunk-tokens is given. INT8: the GEMM reads its input many
# times; where that and the weights fit the L2 cache the FFN is 6 to 9% faster. --full-frame: a 4K
# frame is ~130k tokens per chunk; whole-chunk FFN would need ~2 GB more.
INT8_FFN_CHUNK_TOKENS = 16384
FULL_FRAME_FFN_CHUNK_TOKENS = 32768


def resolve_output_size(args: argparse.Namespace) -> tuple[int, int]:
    """Return (height, width); a missing side follows the input's display
    aspect ratio (SAR applied), rounded to a multiple of 8. Untiled runs whose
    size is not a multiple of 128 are processed larger and downscaled (see
    processing_size)."""
    from inference.preprocessing.input import probe_video
    from inference.tiling import TILE_ALIGN

    if args.height is None and args.width is None:
        raise SystemExit("Specify --width and/or --height")
    if args.height is not None and args.width is not None:
        return args.height, args.width
    probe = probe_video(Path(args.input).expanduser())
    aspect = probe.width * probe.pixel_aspect / probe.height  # display width / height
    multiple = TILE_ALIGN

    def snap(value: float) -> int:
        return max(multiple, int(round(value / multiple)) * multiple)

    if args.width is None:
        return args.height, snap(args.height * aspect)
    return snap(args.width / aspect), args.width


def processing_size(height: int, width: int, multiple: int) -> tuple[int, int]:
    """Size to run the model at for an output of height x width that is not a
    multiple of ``multiple`` (the untiled path needs multiples of 128).

    Both sides are at least the output's, so the final step only downscales.
    The smallest size that keeps the aspect ratio (within 0.5%) is used when
    it adds at most 25% more pixels than rounding each side up on its own:
    1080x1920 runs at 1152x2048 and 1080x1440 at 1152x1536. Otherwise each
    side is rounded up (720x1280 -> 768x1280): the picture is processed
    slightly stretched and the downscale undoes it.
    """
    def up(value: float) -> int:
        return max(multiple, -(-int(value - 1e-6) // multiple) * multiple)

    rounded = (up(height), up(width))
    aspect = width / height
    candidates = []
    for step in range(4):
        h = rounded[0] + step * multiple
        candidates.append((h, up(width * h / height)))
        w = rounded[1] + step * multiple
        candidates.append((up(height * w / width), w))
    limit = 1.25 * rounded[0] * rounded[1]
    kept = [
        size for size in candidates
        if abs(size[1] / size[0] / aspect - 1) <= 0.005 and size[0] * size[1] <= limit
    ]
    return min(kept, key=lambda size: size[0] * size[1]) if kept else rounded


def resolve_output_path(args: argparse.Namespace) -> Path:
    """--output wins; otherwise --output-dir / --output-name with defaults
    next to the input as ``<input stem>-flashvsrp<ext>``, where the extension
    follows the codec (.mp4, or .mkv for ffv1)."""
    source = Path(args.input).expanduser().resolve()
    extension = CODECS[args.video_codec].extension
    if args.output:
        output = Path(args.output).expanduser()
        if not output.suffix:
            # ffmpeg picks the container from the extension; without one the
            # final mux would fail after the whole run.
            output = output.with_name(output.name + extension)
        output = output.resolve()
    else:
        folder = Path(args.output_dir).expanduser() if args.output_dir else source.parent
        name = args.output_name or f"{source.stem}{OUTPUT_SUFFIX}{extension}"
        if not Path(name).suffix:
            name += extension
        output = (folder / name).resolve()
    if output == source:
        raise SystemExit(f"Output would overwrite the input file: {output}")
    return output


def main() -> None:
    from inference.project_env import load_project_env

    load_project_env()  # .env (TEMP etc.) before anything creates temp files
    started_at = datetime.now()
    started = time.perf_counter()
    args = parse_args()
    if args.tile or args.full_frame:
        # Read when CUDA first allocates. Without it the decoder's scratch
        # memory and the DiT's buffers fragment the cache: 4K full frame
        # once reserved 14.6 GiB for an 11.1 GiB peak (11.5 GiB with it),
        # same speed and output. Not without tiles: running out of
        # memory there raises a RuntimeError (cuMemSetAccess) instead of
        # torch.OutOfMemoryError and leaves the allocator unusable, so the
        # Tiny Decoder's parallel-to-serial fallback (auto mode, the
        # original's default) cannot work. A value set by the user (or
        # .env) wins.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _preload_modules(args)
    if args.progress_json:
        _watch_cancel()
    root = Path(__file__).resolve().parents[1]
    output = resolve_output_path(args)
    if not args.benchmark:
        output.parent.mkdir(parents=True, exist_ok=True)
    given = (args.height, args.width)
    args.height, args.width = resolve_output_size(args)
    from inference.preprocessing.input import FrameCounter

    counter = FrameCounter(args.input)
    # Untiled runs need multiples of 128: run at the nearest larger size and
    # downscale the result (tiling pads to its grid instead).
    process_size = (args.height, args.width)
    if not (args.tile or args.full_frame):
        from inference.config import INPUT_MULTIPLE

        if args.height % INPUT_MULTIPLE or args.width % INPUT_MULTIPLE:
            process_size = processing_size(args.height, args.width, INPUT_MULTIPLE)

    tiny_decoder_mode = (
        "serial" if args.serial_tiny_decoder else args.tiny_decoder_mode
    )
    kernel = None if args.decoder_kernel == "none" else args.decoder_kernel
    config = stream_config_for_mode(
        args.mode,
        device=args.device,
        seed=args.seed,
        decode_every=args.decode_every,
        tiny_decoder_mode=tiny_decoder_mode,
        tiny_decoder_channels_last=args.tiny_decoder_channels_last,
        offload_original_cache=args.offload_original_cache,
        cache_offload_mode=args.cache_offload_mode,
        temporal_compression=args.temporal_compression,
        temporal_merge=args.temporal_merge,
        temporal_gaussian_sigma=args.temporal_gaussian_sigma,
        attn_kernel=args.attn_kernel,
        hardware_profile=args.hardware_profile,
        color_correction=args.color_correction,
        color_correction_levels=args.color_correction_levels,
        color_correction_chunk_size=args.color_correction_chunk_size,
        ffn_chunk_tokens=(
            args.ffn_chunk_tokens if args.ffn_chunk_tokens is not None
            else INT8_FFN_CHUNK_TOKENS if args.dit_quant == "int8"
            else FULL_FRAME_FFN_CHUNK_TOKENS if args.full_frame else 0
        ),
        sparse_topk_ratio=args.sparse_topk_ratio,
        sparse_kv_ratio=float(args.kv_cache_blocks),
        decoder_kernel=kernel,
        lq_projection_kernel=args.lq_proj_dtype if args.lq_proj_dtype in ("fp16", "int8") else None,
        dit_dtype=args.dit_dtype,
        tiling=TilingConfig(
            enabled=args.tile or args.full_frame,
            full_frame=args.full_frame,
            tile_height=args.tile_height,
            tile_width=args.tile_width,
            auto=args.tile_auto,
            auto_max_pixels=args.tile_max_pixels,
            min_overlap=args.tile_overlap,
            color_batch_frames=args.color_correction_batch,
            kv_prefetch=args.kv_prefetch,
            decoder_mem_resident=args.decoder_mem_resident,
            # The kernels work in bands of lines: a frame of any size in one piece.
            decoder_tile_height=(args.decoder_tile_height if args.decoder_tile_height is not None
                                 else 0 if kernel else 1152),
            decoder_tile_width=(args.decoder_tile_width if args.decoder_tile_width is not None
                                else 0 if kernel else 2048),
            decoder_min_overlap=args.decoder_tile_overlap,
        ),
    )
    paths = model_paths_for_mode(root, args.mode, args.ckpt_dir)
    warnings = _ignored_options(args)
    video_encoder = video_encoder_from_args(args, preflight=False)
    # The test encode (2.1 s for SVT-AV1) and the audio check run while the
    # model loads; their errors are raised before the Job section, still
    # before any inference.
    checks = ThreadPoolExecutor(max_workers=2, thread_name_prefix="check")
    # --benchmark inference still quantizes to the codec's bit depth but never
    # encodes, so it skips the test encode.
    preflight = None if args.benchmark == "inference" else checks.submit(video_encoder.preflight)
    # The source audio is muxed in at the very end; find out now whether the
    # output container takes it (or how it is converted, --audio-fallback).
    audio_check = None
    if not args.benchmark and args.audio:
        from inference.output import check_source_audio

        audio_check = checks.submit(
            check_source_audio, args.input, output, video_encoder.audio_fallback)
    checks.shutdown(wait=False)  # the submitted checks still run

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; run this command with host GPU access")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    console = Console()
    console.header(started_at)

    input_depth, probe, probe_error = _probe_input(args.input, args.input_depth)
    request = InferenceRequest(
        input_path=args.input,
        output_path=output,
        height=process_size[0],
        width=process_size[1],
        output_height=args.height if process_size != (args.height, args.width) else None,
        output_width=args.width if process_size != (args.height, args.width) else None,
        max_frames=args.max_frames,
        input_depth=input_depth,
        benchmark=args.benchmark,
        keep_audio=args.audio,
    )
    early_input = None

    try:
        # Setup ------------------------------------------------------------------
        console.section("Setup")
        console.live(f"  {console.dim('Model'.ljust(10))} {console.dim('loading weights…')}")
        load_started = time.perf_counter()
        pipeline = build_inference_pipeline(config, paths)
        # Tiled runs read the input on a background thread; start it now so
        # ffmpeg start-up and the first chunk (about 3 s at 4K) overlap the
        # rest of the setup instead of delaying the first chunk. Not before
        # loading the weights: reading and converting them took about 3 s
        # longer while the resize threads ran. The pipeline closes the reader.
        if config.tiling.enabled:
            early_input = open_tiled_input(config, request)
        kernels = []
        # Compiled now rather than in the first chunk (1.8 s the first time, then found on disk).
        if config.attn_kernel == "int8_block_sparse":
            from models.attention_backends import int8

            int8.compile_kernels(torch.float16 if args.dit_dtype == "fp16" else torch.bfloat16)
        elif config.attn_kernel == "fp16_block_sparse":
            from models.attention_backends import fp16

            fp16.compile_kernels()
        pipeline.bundle.denoiser.fp16_sums = args.dit_dtype == "fp16"
        if args.cross_attn_dedup:
            from models.attention import CrossAttention

            CrossAttention.dedup_context = True
            kernels.append(f"cross-attention {console.paint('deduplicated prompt', '32')}")
        if kernel:
            # Compiled now (1.5 s the first time, then found in the driver's cache).
            pipeline.bundle.decoder.prepare()
            kernels.append(f"decoder {console.paint(f'kernel {kernel.upper()}', '32')}")
        else:
            kernels.append("decoder cuDNN")
        projection = getattr(pipeline.bundle.denoiser, "LQ_proj_in", None)
        if args.lq_proj_dtype == "int4" and projection is not None:
            model_dtype = next(projection.parameters()).dtype
            projection.use_compute_dtype(torch.float16, model_dtype)
            projection.use_int4_convs()
        if args.lq_proj_dtype != "bf16" and projection is not None:
            name = "INT4 conv" if args.lq_proj_dtype == "int4" else f"kernel {args.lq_proj_dtype.upper()}"
            kernels.append(f"LQ projection {console.paint(name, '32')}")
        if args.dit_quant != "none":
            from models.quant_linear import quantize_dit_linears

            converted = quantize_dit_linears(pipeline.bundle.denoiser, args.dit_quant)
            name = f"{args.dit_quant.upper()} {converted} DiT Linear layers"
            kernels.append(console.paint(name, "32"))
        torch.cuda.synchronize(device)
        console.live(None)
        console.row(
            "Model",
            f"{console.paint(args.mode, '1;37')} · {config.attn_kernel} · {config.dtype} · "
            f"{config.device} · decoder {config.decoder.kind}",
            f"{console.ok()} {console.dim(f'{time.perf_counter() - load_started:.1f}s')}",
        )
        console.row(
            "Attention",
            "TURBO / HYBRID-B25" if config.is_hybrid_sliding else "BASE",
        )
        console.row("Kernels", " · ".join(kernels))
        torch.cuda.reset_peak_memory_stats(device)
        if preflight is not None:
            _check_result(preflight)
        audio_note = _check_result(audio_check) if audio_check is not None else None

        # Job --------------------------------------------------------------------
        console.section("Job")
        _report_input(console, args.input, input_depth, probe, probe_error, counter)
        console.row("Output", console.bold(str(output)))
        size = console.bold(f"{args.width}×{args.height}")
        if None in given:
            derived = "height" if given[0] is None else "width"
            size += " " + console.dim(f"({derived} from aspect)")
        if process_size != (args.height, args.width):
            size += " " + console.dim(
                f"(processed at {process_size[1]}×{process_size[0]}, then downscaled)"
            )
        console.cont(f"{size} · {video_encoder.summary()}")
        for warning in warnings:
            console.warn(warning)
        if audio_note:
            console.note(audio_note)

        # Inference --------------------------------------------------------------
        console.section("Inference")

        def frame_total() -> tuple[int | None, bool]:
            """(frames to expect, exact?); exact once the input is counted,
            which can be after the first chunks."""
            total, exact = _input_frame_count(counter, probe) or (None, False)
            if args.max_frames:
                total = min(total or args.max_frames, args.max_frames)
            return total, exact

        total_frames, exact = frame_total()
        # With --progress-json the front end has each chunk: no line per chunk.
        bar = console.progress(total_frames, lines=not args.progress_json)
        emit = args.progress_json
        _emit(emit, "start", input=str(Path(args.input).expanduser()),
              output=None if args.benchmark else str(output),
              width=args.width, height=args.height, total_frames=total_frames,
              total_exact=exact)

        def on_progress(event) -> None:
            if isinstance(event, TemporaryFile):
                # For the front end, which removes it if it has to kill the run.
                _emit(emit, "temporary", path=event.path)
            elif isinstance(event, ChunkProgress):
                total_frames, exact = frame_total()
                if exact and event.produced > total_frames:
                    # The untiled runner counts DiT chunks, whose last one is padded.
                    # (Not past an estimate: the count may still go beyond it.)
                    event = dataclasses.replace(
                        event, produced=total_frames,
                        frames=max(0, event.frames - (event.produced - total_frames)))
                bar.total = total_frames
                bar.update(event)
                _emit(emit, "chunk", index=event.index, frames=event.frames,
                      produced=event.produced, seconds=round(event.seconds, 3),
                      total_frames=total_frames, total_exact=exact)
            elif str(event) != "Video saved":  # the Done section reports the file
                console.info(str(event))
    except BaseException:
        if early_input is not None:
            early_input.close()
        raise

    inference_started = time.perf_counter()
    finished_ok = False
    try:
        result = pipeline.infer(
            request,
            progress=on_progress,
            video_encoder=video_encoder,
            prefetched_input=early_input,
        )
        torch.cuda.synchronize(device)
        finished_ok = True
        bar.produced = max(bar.produced, result.frames)
    finally:
        bar.close(finished=finished_ok)
    finished = time.perf_counter()
    finished_at = datetime.now()

    # Done -------------------------------------------------------------------
    console.section("Done")
    saved = Path(result.output_path) if result.output_path else None
    if saved is None:
        note = "encoded, not saved" if args.benchmark == "encode" else "not encoded"
        console.row("Saved", console.paint(f"nothing (--benchmark {args.benchmark}: {note})", "33"))
    else:
        size_note = console.dim(format_bytes(saved.stat().st_size)) if saved.exists() else ""
        console.row("Saved", console.paint(str(saved), "1;32"), size_note)
    inference_seconds = finished - inference_started
    total_seconds = finished - started
    fps = result.frames / inference_seconds if inference_seconds > 0 else 0.0
    end_format = "%H:%M:%S" if finished_at.date() == started_at.date() else "%Y-%m-%d %H:%M:%S"
    console.row(
        "Time",
        f"{started_at:%H:%M:%S} → {finished_at:{end_format}} · "
        f"{console.bold(format_clock(total_seconds))} total · "
        f"{console.bold(format_clock(inference_seconds))} inference",
    )
    console.row(
        "Speed",
        f"{console.paint(f'{fps:.3f} fps', '1;32')} {console.dim(f'({result.frames} frames)')}",
    )
    peak_allocated = torch.cuda.max_memory_allocated(device) / 1024**3
    peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**3
    vram_total = torch.cuda.get_device_properties(device).total_memory / 1024**3
    console.row(
        "VRAM",
        f"peak {console.bold(f'{peak_allocated:.2f} GiB')} "
        + console.dim(f"· {peak_reserved:.2f} GiB reserved / {vram_total:.0f} GiB"),
    )
    if args.decoder_mem_resident == "auto" and "decoder_memories" in result.metadata:
        console.info(result.metadata["decoder_memories"])
    pinned = result.metadata.get("pinned_host_peak_mib")
    ram_peak = _peak_process_ram_gib()
    if ram_peak is not None or pinned is not None:
        value = f"peak {console.bold(f'{ram_peak:.2f} GiB')}" if ram_peak is not None else ""
        details = []
        if pinned is not None:
            details.append(f"pinned KV/state {pinned / 1024:.2f} GiB")
        ram_total = _total_ram_gib()
        tail = f" / {ram_total:.0f} GiB" if ram_total else ""
        console.row("RAM", f"{value} {console.dim('· ' + ' · '.join(details) + tail if details else tail)}".strip())
    timings = result.metadata.get("timings")
    if timings:
        console.stage_chart(timings)
    console.rule()
    console.write()
    _emit(
        emit, "done", output=str(saved) if saved else None, frames=result.frames, fps=round(fps, 4),
        total_seconds=round(total_seconds, 1), inference_seconds=round(inference_seconds, 1),
        vram_peak_gib=round(peak_allocated, 2),
        ram_peak_gib=round(ram_peak, 2) if ram_peak is not None else None,
        size_bytes=saved.stat().st_size if saved and saved.exists() else None,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCanceled", file=sys.stderr, flush=True)
        raise SystemExit(CANCELED_EXIT_CODE)
    except Exception as error:
        # The traceback as usual, then the reason on one line ("ValueError: ..."):
        # a front end shows stderr's last line, and a message may span several.
        import traceback

        traceback.print_exc()
        first = next((line.strip() for line in str(error).splitlines() if line.strip()), "")
        print(f"{type(error).__name__}: {first}" if first else type(error).__name__,
              file=sys.stderr, flush=True)
        raise SystemExit(1)
