"""Option schema of ``inference.run_stream`` as seen by the GUI.

One table drives the settings form, the conversion to command-line
arguments, enable/disable rules and preset diffs. It mirrors the CLI parser
without importing it (that would load torch); ``python -m gui.check_options``
verifies the two stay in sync.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from html import escape as _escape
from typing import Any, Callable

from gui.i18n import tr

NVENC_PRESETS = ("p1", "p2", "p3", "p4", "p5", "p6", "p7")
X26X_PRESETS = (
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
)
NVENC_TUNES = ("none", "hq", "uhq", "ll", "ull", "lossless")
H264_NVENC_TUNES = ("none", "hq", "ll", "ull", "lossless")
X265_TUNES = ("none", "grain", "psnr", "ssim", "fastdecode", "zerolatency", "animation")
X264_TUNES = (
    "none", "film", "animation", "grain", "stillimage", "psnr", "ssim", "fastdecode",
    "zerolatency",
)
_X26X_FORMATS = ("yuv420p10le", "p010le", "yuv420p", "yuv422p10le", "yuv444p10le")
SVTAV1_PRESETS = tuple(str(level) for level in range(14))
SVTAV1_TUNES = ("vq", "psnr", "ssim", "ms-ssim", "vmaf")
# Mirrors inference.output.CODECS (check_options compares them).
CODECS = {
    "hevc_nvenc": {"family": "nvenc", "presets": NVENC_PRESETS, "tunes": NVENC_TUNES,
                   "pixel_formats": ("yuv420p10le", "p010le", "yuv420p"),
                   "preset": "p7", "quality": 16.0, "tune": "uhq",
                   "pixel_format": "yuv420p10le", "extension": ".mp4", "threads": None},
    "libx265": {"family": "x265", "presets": X26X_PRESETS, "tunes": X265_TUNES,
                "pixel_formats": _X26X_FORMATS,
                "preset": "slow", "quality": 16.0, "tune": "none",
                "pixel_format": "yuv420p10le", "extension": ".mp4", "threads": 32},
    "h264_nvenc": {"family": "nvenc", "presets": NVENC_PRESETS, "tunes": H264_NVENC_TUNES,
                   "pixel_formats": ("yuv420p", "yuv444p", "yuv420p10le", "p010le"),
                   "preset": "p7", "quality": 16.0, "tune": "hq",
                   "pixel_format": "yuv420p", "extension": ".mp4", "threads": None},
    "av1_nvenc": {"family": "nvenc", "presets": NVENC_PRESETS, "tunes": NVENC_TUNES,
                  "pixel_formats": ("yuv420p10le", "p010le", "yuv420p"),
                  "preset": "p7", "quality": 20.0, "tune": "uhq",
                  "pixel_format": "yuv420p10le", "extension": ".mp4", "threads": None},
    "libx264": {"family": "x264", "presets": X26X_PRESETS, "tunes": X264_TUNES,
                "pixel_formats": _X26X_FORMATS + ("yuv444p",),
                "preset": "slow", "quality": 16.0, "tune": "film",
                "pixel_format": "yuv420p", "extension": ".mp4", "threads": 32},
    "libsvtav1": {"family": "svtav1", "presets": SVTAV1_PRESETS, "tunes": SVTAV1_TUNES,
                  "pixel_formats": ("yuv420p10le", "p010le", "yuv420p"),
                  "preset": "2", "quality": 16.0, "tune": "vq",
                  "pixel_format": "yuv420p10le", "extension": ".mp4", "threads": None},
    "ffv1": {"family": "ffv1", "presets": (), "tunes": (),
             "pixel_formats": _X26X_FORMATS + ("yuv444p",),
             "preset": None, "quality": None, "tune": None,
             "pixel_format": "yuv420p10le", "extension": ".mkv", "threads": 0},
}
CODEC_LABELS = {
    "hevc_nvenc": "hevc_nvenc (HEVC, GPU)", "libx265": "libx265 (HEVC, CPU)",
    "h264_nvenc": "h264_nvenc (H.264, GPU)", "libx264": "libx264 (H.264, CPU)",
    "av1_nvenc": "av1_nvenc (AV1, GPU, RTX 40 or newer)",
    "libsvtav1": "libsvtav1 (AV1, CPU, needs an ffmpeg with libsvtav1)",
    "ffv1": "ffv1 (lossless, .mkv)",
}
SPLIT_LABELS = {"none": "None", "tile": "Tiles", "full_frame": "Full frame"}

# Shared wording of the tooltips' impact lines (each is also a translation key).
SAME = "Bit-identical"
NO_CHANGE = "No change"
NOT_MEASURED = "Not measured"
NEGLIGIBLE = "Negligible"
IMPACTS = (("quality", "Quality"), ("speed", "Speed"), ("vram", "VRAM"), ("ram", "RAM"))


@dataclass(frozen=True)
class Option:
    key: str                    # argparse dest (or a GUI-only key)
    label: str                  # English; translated with gui.i18n.tr when shown
    group: str
    kind: str                   # bool | int | float | str | choice | dir | file
    default: Any = None         # the CLI default; None = argument not passed
    flag: str = ""
    choices: tuple | Callable[[dict], tuple] = ()
    choice_labels: dict = field(default_factory=dict)
    nullable: bool = False      # None is a valid value (left to the CLI)
    placeholder: str | Callable[[dict], str] = ""   # text shown for None
    negatable: bool = False     # BooleanOptionalAction: --x / --no-x
    # Tooltip: what it does, then the change in output quality, speed, VRAM and
    # RAM against the default (measured values where there are any), then
    # what it needs. Impact lines left empty are not shown.
    description: str = ""
    quality: str = ""
    speed: str = ""
    vram: str = ""
    ram: str = ""
    requires: str = ""
    cli: str = ""               # command-line text shown when it is not just the flag
    row: str = ""               # check boxes with the same row title share one line
    enabled: Callable[[dict], bool] | None = None
    resets: tuple = ()          # options put back to their default when this one changes

    def choices_for(self, values: dict) -> tuple:
        return self.choices(values) if callable(self.choices) else self.choices

    def is_enabled(self, values: dict) -> bool:
        return self.enabled is None or bool(self.enabled(values))

    def cli_text(self) -> str:
        if self.cli:
            return self.cli
        if self.negatable:
            return f"{self.flag} / --no-{self.flag[2:]}"
        return self.flag


def escape(text: str) -> str:
    return _escape(text, quote=False)


def tooltip(option: Option) -> str:
    """Rich-text tooltip: CLI option, description, impact lines, requirements."""
    cli = option.cli_text()
    parts = [f"<b>{escape(cli)}</b>" if cli else f"<i>{escape(tr('GUI only'))}</i>"]
    if option.description:
        parts.append(f"<p>{escape(tr(option.description))}</p>")
    rows = "".join(
        f"<tr><td style='padding-right:10px'><b>{escape(tr(caption))}</b></td>"
        f"<td>{escape(tr(getattr(option, key)))}</td></tr>"
        for key, caption in IMPACTS if getattr(option, key))
    if rows:
        parts.append(f"<table cellspacing=0 cellpadding=1>{rows}</table>")
    if option.requires:
        parts.append(f"<p><b>{escape(tr('Requires'))}</b>: {escape(tr(option.requires))}</p>")
    return "<qt>" + "".join(parts) + "</qt>"


def _split(values: dict) -> str:
    return values.get("split", "none")


def _codec(values: dict) -> str:
    codec = values.get("video_codec") or "hevc_nvenc"
    return codec if codec in CODECS else "hevc_nvenc"


def _spec(values: dict) -> dict:
    return CODECS[_codec(values)]


def _family(values: dict) -> str:
    return _spec(values)["family"]


def _codec_default(key: str) -> Callable[[dict], str]:
    def text(values: dict) -> str:
        spec = _spec(values)
        value = spec[key]
        if value is None:
            if spec["family"] == "ffv1":
                return tr("(not used: lossless)")
            if spec["family"] == "nvenc":
                return tr("(not used: GPU encoder)")
            return tr("(not used by this codec)")
        if key == "threads" and value == 0:
            return tr("Default (0 = automatic)")
        return tr("Default ({value})").format(
            value=f"{value:g}" if isinstance(value, float) else value)
    return text


def _output_name_placeholder(values: dict) -> str:
    return tr("(input name{suffix})").format(suffix=f"-flashvsrp{_spec(values)['extension']}")


def _tiled(values: dict) -> bool:
    return _split(values) != "none"


# Group titles, in display order (every group starts expanded).
GROUPS = (
    "Output",
    "Model",
    "Speed & precision",
    "Color correction",
    "Frame split",
    "Memory",
    "Attention range",
    "Temporal",
    "Encoding",
    "Advanced",
)

OPTIONS: tuple[Option, ...] = (
    # -- output ---------------------------------------------------------------
    Option("output_dir", "Output folder", "Output", "dir", None, "--output-dir", nullable=True,
           placeholder="(same folder as the input)",
           description="Folder for the output file.",
           enabled=lambda v: not v.get("output")),
    Option("output_name", "File name", "Output", "str", None, "--output-name", nullable=True,
           placeholder=_output_name_placeholder,
           description="Output file name. Without an extension the codec's default is added "
                       "(.mp4; .mkv for ffv1).",
           enabled=lambda v: not v.get("output")),
    Option("output", "Output path (overrides)", "Output", "file", None, "--output",
           nullable=True, placeholder="(overrides the folder and file name)",
           description="Full output path; overrides the output folder and file name."),
    Option("height", "Height", "Output", "int", None, "--height", nullable=True,
           placeholder="Automatic (from the width and aspect ratio)",
           description="Output height. With only the height or the width given, the other "
                       "follows the input's aspect ratio (rounded to a multiple of 8). Without "
                       "a frame split, a size that is not a multiple of 128 is processed at the "
                       "next larger multiple and shrunk at the end.",
           quality="Larger outputs are upscaled further",
           speed="Roughly proportional to the output pixels",
           vram="Grows with the output size (4K needs a frame split on 16 GB)",
           ram="Grows with the output size"),
    Option("width", "Width", "Output", "int", None, "--width", nullable=True,
           placeholder="Automatic (from the height and aspect ratio)",
           description="Output width; see Height."),
    Option("max_frames", "Max frames", "Output", "int", None, "--max-frames", nullable=True,
           placeholder="All",
           description="Process at most this many input frames."),
    Option("benchmark", "Benchmark (save nothing)", "Output", "choice", None, "--benchmark",
           choices=("inference", "encode"), nullable=True, placeholder="Off (normal output)",
           choice_labels={"inference": "inference (no encoding)",
                          "encode": "encode (encode, write no file)"},
           description="For measuring speed; nothing is saved. inference runs everything up "
                       "to the quantized frames on the host and discards them; encode also "
                       "runs the chosen encoder (no audio is muxed)."),
    # -- model ----------------------------------------------------------------
    Option("mode", "Mode", "Model", "choice", "turbo", "--mode",
           choices=("turbo", "base", "v1"),
           description="Model variant: turbo (the default), base or v1."),
    Option("ckpt_dir", "Checkpoint folder", "Model", "dir", None, "--ckpt-dir", nullable=True,
           placeholder="(the mode's default)",
           description="Checkpoint folder; overrides the selected mode's default."),
    Option("seed", "Seed", "Model", "int", 1, "--seed",
           description="Latent initialization seed.",
           quality="Another seed gives slightly different details",
           speed=NO_CHANGE, vram=NO_CHANGE, ram=NO_CHANGE),
    Option("input_depth", "Input bit depth", "Model", "choice", "8", "--input-depth",
           choices=("auto", "8", "16"),
           choice_labels={"auto": "auto (16 for 10-bit or higher)", "8": "8-bit (original)",
                          "16": "16-bit"},
           description="Precision of the decoded input. 8: 8-bit RGB (original). 16: 16-bit "
                       "RGB resized in float. auto: 16 for sources above 8 bits, else 8.",
           quality="16: keeps the gradations of 10/12-bit sources",
           speed="16: input decoding about 7% slower (a small part of the total)",
           vram=NEGLIGIBLE, ram="16: the buffered input frames take twice the memory"),
    # -- speed & precision ----------------------------------------------------
    Option("dit_quant", "DiT quantization", "Speed & precision", "choice", "none",
           "--dit-quant", choices=("none", "fp8", "int8", "w4a4"),
           choice_labels={"none": "none (original)", "fp8": "FP8", "int8": "INT8",
                          "w4a4": "W4A4 (INT4)"},
           description="Run the DiT's 240 large Linear layers as quantized matrix "
                       "multiplications. int8 uses comfy-kitchen INT8 kernels (with rotation); "
                       "fp8 uses e4m3; w4a4 uses INT4 weights and activations (visibly noisier).",
           quality="int8: PSNR about 47 dB, fp8: about 46 dB (vs BF16); "
                   "w4a4: 37.7 dB vs int8",
           speed="int8: about 17% faster, fp8: about 7%; w4a4: its matrix multiplications "
                 "are 10-15% faster than int8",
           vram="About 1.2 GiB less (w4a4: smaller weights, not measured)", ram=NO_CHANGE,
           requires="int8: comfy-kitchen; fp8: RTX 40 or newer; w4a4: RTX 30 or newer"),
    Option("attn_kernel", "Attention kernel", "Speed & precision", "choice", "auto",
           "--attn-kernel",
           choices=("auto", "sdpa", "block_sparse", "triton_block_sparse", "sol_attn",
                    "sage_block_sparse"),
           description="Stream attention backend. sage_block_sparse keeps the trained "
                       "attention masks and runs Q·K in INT8 and P·V in FP16 (Triton). "
                       "sol_attn is experimental: it ignores the trained masks.",
           quality="sage_block_sparse: PSNR about 50 dB; sol_attn: 39.9 dB",
           speed="sage_block_sparse: DiT about 12% faster at 4K; sol_attn: no gain",
           vram=NEGLIGIBLE, ram=NO_CHANGE,
           requires="sage_block_sparse: Triton; sol_attn: comfy-kitchen"),
    Option("fast_norm", "Fast normalization", "Speed & precision", "bool", False,
           "--fast-norm", negatable=True,
           description="Run the DiT's RMSNorm as one Triton kernel. With INT8 DiT layers, the "
                       "LayerNorm + modulation and the FFN's GELU are also fused into the INT8 "
                       "quantizers.",
           quality="PSNR about 46 dB vs the exact RMSNorm (the INT8 quantization itself "
                   "becomes more accurate)",
           speed="About 7% faster; with INT8 layers the DiT another 5%",
           vram=NO_CHANGE, ram=NO_CHANGE, requires="Triton"),
    Option("decoder_fusion", "cuDNN fusion", "Speed & precision", "bool", False,
           "--decoder-fusion", negatable=True, row="Decoder",
           description="Run the Tiny Decoder's conv + ReLU and conv + residual + ReLU as fused "
                       "cuDNN calls.",
           quality="Not bit-identical; slightly closer to FP32",
           speed="Decoder about 13% faster", vram=NO_CHANGE, ram=NO_CHANGE),
    Option("decoder_tensorrt", "TensorRT", "Speed & precision", "bool", False,
           "--decoder-tensorrt", negatable=True, row="Decoder",
           description="Run the Tiny Decoder through a TensorRT FP16 engine. The engine for "
                       "each decoder tile size is built once (about a minute) and cached in "
                       "ckpts/tensorrt.",
           quality="Decodes in FP16 (as Decoder precision fp16)",
           speed="Decoder about 27% faster",
           vram="Engine about 0.06 GiB", ram=NO_CHANGE, requires="the tensorrt package"),
    Option("decoder_int8", "INT8 MemBlocks", "Speed & precision", "bool", False,
           "--decoder-int8", negatable=True, row="Decoder",
           enabled=lambda v: bool(v.get("decoder_tensorrt")),
           description="Run the decoder's MemBlock convolutions (its three lower-resolution "
                       "levels) as INT8. The first job measures the activation ranges and "
                       "decodes in FP16; INT8 engines are built and used from the next job on.",
           quality="PSNR 52.4 dB vs the FP16 decoder",
           speed="8-9% faster overall", vram=NO_CHANGE, ram=NO_CHANGE,
           requires="--decoder-tensorrt"),
    Option("decoder_int8_all", "INT8 all layers", "Speed & precision", "bool", False,
           "--decoder-int8-all", negatable=True, row="Decoder",
           enabled=lambda v: bool(v.get("decoder_tensorrt")),
           description="Run every decoder convolution as INT8, including the full-resolution "
                       "layers (visibly softer). Calibrated like INT8 MemBlocks, with its own "
                       "ranges and engines.",
           quality="PSNR 39.6 dB vs INT8 MemBlocks (32.5 dB vs FP32)",
           speed=NOT_MEASURED, vram=NO_CHANGE, ram=NO_CHANGE,
           requires="--decoder-tensorrt"),
    Option("decoder_dtype", "Decoder precision", "Speed & precision", "choice", "bf16",
           "--decoder-dtype", choices=("fp16", "bf16"),
           choice_labels={"fp16": "fp16", "bf16": "bf16 (original)"},
           description="Tiny Decoder precision. TensorRT always decodes in fp16.",
           quality="fp16: much closer to an FP32 decode",
           speed=NO_CHANGE, vram=NO_CHANGE, ram=NO_CHANGE),
    Option("lq_proj_dtype", "LQ projection precision", "Speed & precision", "choice", "bf16",
           "--lq-proj-dtype", choices=("fp16", "bf16", "int8", "int4"),
           choice_labels={"fp16": "fp16", "bf16": "bf16 (original)",
                          "int8": "int8 (convolutions only)",
                          "int4": "int4 (convolutions only, W4A4)"},
           description="Precision of the LQ projection (the input-side convolutions). fp16 "
                       "also takes the input pixels without rounding them to bf16. int8 is fp16 "
                       "with the two convolutions as INT8 matrix multiplications, int4 as INT4 "
                       "ones (like --dit-quant w4a4).",
           quality="fp16: closer to FP32 (final output 58.3 vs 57.8 dB); int8: PSNR 48.5 dB "
                   "vs fp16; int4: PSNR 45.4 dB vs int8",
           speed="fp16: no change; int8: 7-8% faster overall; int4: about 1.5-2% faster "
                 "than int8",
           vram=NEGLIGIBLE, ram=NO_CHANGE, requires="int8, int4: Triton"),
    # -- color correction -----------------------------------------------------
    Option("color_correction", "Color correction", "Color correction", "bool", False, "--cf",
           negatable=True, cli="--cf / --no-color-correction",
           description="Wavelet color correction: pulls the low frequencies (colors) of the "
                       "output toward the input.",
           quality="Colors follow the input", speed="About 2-3% of the processing time",
           vram=NEGLIGIBLE, ram=NO_CHANGE),
    Option("color_correction_levels", "Wavelet levels", "Color correction", "int", 5,
           "--color-correction-levels", enabled=lambda v: v.get("color_correction"),
           description="Number of wavelet levels; frequencies below the finest of them are "
                       "taken from the input.",
           quality="Changes which details are corrected", speed=NEGLIGIBLE, vram=NEGLIGIBLE,
           ram=NO_CHANGE),
    Option("color_correction_chunk_size", "Chunk size (no split)", "Color correction", "int",
           16, "--color-correction-chunk-size",
           enabled=lambda v: v.get("color_correction") and _split(v) == "none",
           description="Frames per color-correction chunk without a frame split.",
           quality=SAME, speed=NEGLIGIBLE, vram="Larger takes more", ram=NO_CHANGE),
    Option("color_correction_batch", "Batch size (split)", "Color correction", "int", 4,
           "--color-correction-batch",
           enabled=lambda v: v.get("color_correction") and _tiled(v),
           description="Frames per GPU batch of the color correction on the merged frames, "
                       "with tiles or full frame.",
           quality=SAME, speed=NEGLIGIBLE, vram="Larger takes more", ram=NO_CHANGE),
    # -- frame split ----------------------------------------------------------
    Option("split", "Split", "Frame split", "choice", "none",
           choices=("none", "tile", "full_frame"), choice_labels=SPLIT_LABELS,
           cli="--tile / --full-frame",
           description="How each frame is processed. None: the whole frame with everything "
                       "on the GPU (original; 4K does not fit in 16 GB). Tiles: overlapping "
                       "tiles blended in memory. Full frame: the whole frame in one piece. "
                       "Both splits keep every layer's KV cache in host RAM between chunks.",
           quality="Full frame: one piece, more coherent; tiles: blended seams (none seen in "
                   "tests)",
           speed="Tiles about 8% faster than full frame at 4K",
           vram="Both fit 4K in 16 GB",
           ram="KV caches in RAM"),
    Option("tile_auto", "Automatic tile size", "Frame split", "bool", False, "--tile-auto",
           negatable=True, enabled=lambda v: _split(v) == "tile",
           description="Choose the tile size per video so the fewest pixels are processed "
                       "(overlaps, padding and decoder sub-tiles included): 768x3840 x 3 for "
                       "16:9, 1024x2176 x 3 for 4:3.",
           quality="Slightly different tile layout", speed="4:3: about 10% faster than "
                                                           "fixed 768x3840 strips",
           vram="Up to the max tile pixels", ram=NO_CHANGE),
    Option("tile_max_pixels", "Auto: max tile pixels", "Frame split", "int", 768 * 3840,
           "--tile-max-pixels", enabled=lambda v: _split(v) == "tile" and v.get("tile_auto"),
           description="Largest tile area the automatic size may choose (default 768x3840 = "
                       "2949120).",
           quality=NO_CHANGE, speed="Larger tiles are usually faster",
           vram="Larger tiles take more", ram=NO_CHANGE),
    Option("tile_height", "Tile height", "Frame split", "int", 1152, "--tile-height",
           enabled=lambda v: _split(v) == "tile" and not v.get("tile_auto"),
           description="Tile height in output pixels, a multiple of 128. A tile that covers "
                       "an axis is padded to cover it in one piece.",
           quality="Slightly different tile layout",
           speed="768x3840 was the fastest measured for 16:9",
           vram="Grows with the tile area", ram=NO_CHANGE),
    Option("tile_width", "Tile width", "Frame split", "int", 2048, "--tile-width",
           enabled=lambda v: _split(v) == "tile" and not v.get("tile_auto"),
           description="Tile width in output pixels, a multiple of 128; see Tile height."),
    Option("tile_overlap", "Tile overlap", "Frame split", "int", 32, "--tile-overlap",
           enabled=lambda v: _split(v) == "tile",
           description="Minimum overlap between tiles in pixels, a multiple of 8. Tiles are "
                       "multiples of 128, so the actual overlap is often larger.",
           quality="More overlap blends seams over a wider band",
           speed="More overlap processes more pixels (often no change)",
           vram=NO_CHANGE, ram=NO_CHANGE),
    Option("decoder_tile_height", "Decoder tile height", "Frame split", "int", 1152,
           "--decoder-tile-height", enabled=_tiled,
           description="Decode regions taller than this in overlapping sub-tiles to bound the "
                       "decoder's VRAM; a multiple of 128, 0 = no sub-tiles.",
           quality="Slightly different sub-tile layout",
           speed="Larger sub-tiles were not faster",
           vram="Larger sub-tiles take more (2176x3840: +2.6-3.5 GiB)", ram=NO_CHANGE),
    Option("decoder_tile_width", "Decoder tile width", "Frame split", "int", 2048,
           "--decoder-tile-width", enabled=_tiled,
           description="Decoder sub-tile width; see Decoder tile height. 3840 ran out of VRAM."),
    Option("decoder_tile_overlap", "Decoder tile overlap", "Frame split", "int", 128,
           "--decoder-tile-overlap", enabled=_tiled,
           description="Minimum decoder sub-tile overlap in pixels, a multiple of 8.",
           quality="More overlap blends seams over a wider band",
           speed="More overlap decodes more pixels", vram=NO_CHANGE, ram=NO_CHANGE),
    # -- memory ---------------------------------------------------------------
    Option("pin_host_memory", "Pinned host memory", "Memory", "bool", True,
           "--pin-host-memory", negatable=True, enabled=_tiled,
           description="With a frame split, keep the caches parked in host RAM in page-locked "
                       "memory for faster transfers.",
           quality=SAME, speed="Off: slower transfers", vram=NO_CHANGE,
           ram="Page-locked memory cannot be swapped out"),
    Option("kv_prefetch", "KV prefetch", "Memory", "bool", False, "--kv-prefetch",
           negatable=True, enabled=_tiled,
           description="With a frame split, copy the next layer's KV cache to the GPU while "
                       "the current layer computes.",
           quality=SAME,
           speed="4K Balanced: 6% faster; 4K Performance: about 3%; 4K Quality: 2-3%. Slower "
                 "when VRAM is tight",
           vram="About 1 GiB more (GPU memory with AV1 NVENC: 4K Balanced 12.3 -> 13.6 GiB)",
           ram=NO_CHANGE),
    Option("kv_resident_layers", "GPU-resident KV layers", "Memory", "int", 0,
           "--kv-resident-layers", enabled=_tiled,
           description="With a frame split, keep the KV caches of the first N DiT layers (of "
                       "30) on the GPU instead of host RAM.",
           quality=SAME, speed="Not faster (prefetch already hides the transfers)",
           vram="More per layer (4 layers ran out of VRAM on long videos)",
           ram="Less per layer"),
    Option("decoder_mem_resident", "GPU-resident decoder memory", "Memory", "str", "auto",
           "--decoder-mem-resident", enabled=_tiled,
           description="With a frame split, keep the decoder's temporal memory on the GPU "
                       "between chunks instead of host RAM: of the first N decoder sub-tiles, "
                       "of all, or (auto) of as many as fit while the whole GPU, with the "
                       "encoder, the desktop and other programs, stays below 90% of its memory.",
           quality=SAME,
           speed="All sub-tiles: 4K +2 to 5%, FHD +3 to 4%",
           vram="0.5 GiB per sub-tile with 4K tiles, 0.7 GiB at 4K full frame and FHD. auto "
                "gives it back when the GPU fills up; all at 4K full frame runs out of VRAM "
                "with the AV1 NVENC encoder (2.2 GiB)",
           ram="Less by the same amount"),
    Option("ffn_chunk_tokens", "FFN token chunk", "Memory", "int", None, "--ffn-chunk-tokens",
           nullable=True, placeholder="Automatic (32768 for full frame, else 0 = whole)",
           description="Run the DiT's FFN in slabs of this many tokens to bound VRAM; 0 = "
                       "whole (original).",
           quality="BF16 slabs differ slightly (PSNR about 58 dB); identical with INT8 layers",
           speed="Whole is a few % faster", vram="Slabs take less (needed for full frame)",
           ram=NO_CHANGE),
    Option("decode_every", "Decode every", "Memory", "str", "auto", "--decode-every",
           enabled=lambda v: _split(v) == "none",
           description="Without a frame split, read and decode in segments of this many "
                       "frames (a multiple of 4); auto loads the whole input first.",
           quality=NOT_MEASURED, speed=NOT_MEASURED, vram="Bounded per segment",
           ram="auto holds the whole input (long videos can run out of RAM); 60 keeps it flat"),
    Option("cache_offload_mode", "KV cache offload (no split)", "Memory", "choice", "auto",
           "--cache-offload-mode", choices=("auto", "never", "always"),
           enabled=lambda v: _split(v) == "none",
           description="Without a frame split: whether KV caches stay on the GPU (never) or "
                       "move to host RAM (always); auto decides by size.",
           quality=SAME, speed="always: slower (transfers)", vram="always: less",
           ram="always: more"),
    Option("offload_original_cache", "Offload original-layer cache", "Memory", "bool", False,
           "--offload-original-cache", enabled=lambda v: _split(v) == "none",
           description="Without a frame split, keep the KV caches of the original (sparse) "
                       "attention layers in host RAM.",
           quality=SAME, speed=NOT_MEASURED, vram="Less", ram="More"),
    # -- attention range ------------------------------------------------------
    Option("sparse_topk_ratio", "Sparse top-k ratio", "Attention range", "float", 2.5,
           "--sparse-topk-ratio",
           description="How many key blocks the 5 original (sparse) layers attend to, in "
                       "spatial-grid units.",
           quality="Smaller changes the output (1.5: PSNR 59 dB)",
           speed="1.5: DiT about 6% faster (4K Performance)",
           vram=NO_CHANGE, ram=NO_CHANGE),
    Option("cross_attn_dedup", "Deduplicate prompt", "Attention range", "bool", False,
           "--cross-attn-dedup", negatable=True,
           description="Cross-attention attends to each distinct prompt token once: the 451 "
                       "identical padding tokens become one key weighted by their count (64 "
                       "keys instead of 512).",
           quality="The same math, but rounding differs: PSNR 52.4 dB",
           speed="About 1.5% faster (4K: Fastest)", vram=NEGLIGIBLE, ram=NO_CHANGE),
    Option("kv_cache_blocks", "KV cache blocks", "Attention range", "int", 3,
           "--kv-cache-blocks",
           description="Temporal KV cache length of the 5 original layers, in 2-frame latent "
                       "blocks.",
           quality="Smaller changes the output (1: no visible difference on long videos)",
           speed="1: a few % faster", vram=NO_CHANGE, ram="1: about 3 GiB less"),
    Option("sliding_local_range", "Sliding local range", "Attention range", "int", 3,
           "--sliding-local-range",
           description="Spatial window of the 25 replacement (sliding) layers.",
           quality="Smaller changes the output", speed="About 2% (within the noise)",
           vram=NO_CHANGE, ram=NO_CHANGE),
    # -- temporal -------------------------------------------------------------
    Option("temporal_compression", "Temporal compression", "Temporal", "choice", 4,
           "--temporal-compression", choices=(4, 2, 1),
           description="Input frames per latent frame; 2 or 1 for large motion.",
           quality="Lower handles large motion better",
           speed="Lower is slower (more latent frames)", vram="Lower takes more",
           ram="Lower takes more"),
    Option("temporal_merge", "Merge", "Temporal", "choice", "gaussian", "--temporal-merge",
           choices=("gaussian", "first"),
           enabled=lambda v: v.get("temporal_compression", 4) != 4,
           description="How the repeated frames of compression 2 or 1 are merged.",
           quality="gaussian averages the repeats; first takes the first",
           speed=NEGLIGIBLE, vram=NO_CHANGE, ram=NO_CHANGE),
    Option("temporal_gaussian_sigma", "Gaussian sigma", "Temporal", "float", 1.0,
           "--temporal-gaussian-sigma",
           enabled=lambda v: v.get("temporal_compression", 4) != 4
           and v.get("temporal_merge", "gaussian") == "gaussian",
           description="Gaussian sigma of the gaussian merge.",
           quality="Larger averages over more frames", speed=NEGLIGIBLE, vram=NO_CHANGE,
           ram=NO_CHANGE),
    # -- encoding -------------------------------------------------------------
    Option("video_codec", "Codec", "Encoding", "choice", "hevc_nvenc", "--video-codec",
           choices=tuple(CODECS), choice_labels=CODEC_LABELS,
           # Settings of one codec rarely suit another (CQ vs CRF, 10-bit H.264).
           resets=("video_preset", "video_quality", "video_tune", "video_pix_fmt"),
           description="Output encoder. Each starts from its own high-quality defaults for "
                       "live-action video. libsvtav1 needs an ffmpeg built with it "
                       "(IMAGEIO_FFMPEG_EXE in .env).",
           quality="Lossless with ffv1; otherwise per codec",
           speed="NVENC keeps up with inference; libsvtav1 preset 2 adds about 23 s at the "
                 "end of a 4K job",
           vram="NVENC: small", ram="libx265 at 4K can take several GB; libsvtav1 uses 5 to "
                                    "8 GB and reserves 12 GB (of RAM and page file)"),
    Option("video_preset", "Preset", "Encoding", "choice", None, "--video-preset",
           nullable=True, placeholder=_codec_default("preset"),
           choices=lambda v: _spec(v)["presets"],
           enabled=lambda v: _family(v) != "ffv1",
           description="Encoder preset: p1-p7 for NVENC, ultrafast-placebo for x264 / x265, "
                       "0 (slowest)-13 for libsvtav1.",
           quality="Slower presets compress better", speed="Slower presets encode slower",
           vram=NEGLIGIBLE, ram="CPU encoders: slower presets take more"),
    Option("video_quality", "Quality (CQ/CRF)", "Encoding", "float", None, "--video-quality",
           nullable=True, placeholder=_codec_default("quality"),
           enabled=lambda v: _family(v) != "ffv1",
           description="CQ for NVENC (0-51, av1_nvenc 0-63), CRF for x264 / x265 (0-51) and "
                       "libsvtav1 (integer 0-63).",
           quality="Lower is higher quality and larger files", speed="Little effect",
           vram=NO_CHANGE, ram=NO_CHANGE),
    Option("video_tune", "Tune", "Encoding", "choice", None, "--video-tune",
           nullable=True, placeholder=_codec_default("tune"),
           choices=lambda v: _spec(v)["tunes"],
           enabled=lambda v: _family(v) != "ffv1",
           description="Encoder tune (uhq: HEVC / AV1 NVENC only).",
           quality="Per tune", speed="uhq is slower than hq", vram=NEGLIGIBLE, ram=NEGLIGIBLE),
    Option("video_pix_fmt", "Pixel format", "Encoding", "choice", None, "--video-pix-fmt",
           nullable=True, placeholder=_codec_default("pixel_format"),
           choices=lambda v: _spec(v)["pixel_formats"],
           description="Output pixel format.",
           quality="10-bit reduces banding; 4:2:2 / 4:4:4 keep more color detail",
           speed=NEGLIGIBLE, vram=NEGLIGIBLE, ram=NEGLIGIBLE,
           requires="10-bit h264_nvenc: RTX 50 series"),
    Option("video_threads", "Threads", "Encoding", "int", None, "--video-threads",
           nullable=True, placeholder=_codec_default("threads"),
           enabled=lambda v: _family(v) not in ("nvenc", "svtav1"),
           description="libx265 thread pool size, libx264 / ffv1 threads; 0 = automatic (not "
                       "for libx265). libsvtav1 takes lp=N in its parameters instead.",
           quality=NO_CHANGE, speed="More threads encode faster", vram=NO_CHANGE,
           ram="More threads take more"),
    Option("nvenc_options", "Extra NVENC options", "Encoding", "str", "", "--nvenc-options",
           placeholder="e.g. -bf 3 -rc-lookahead 48",
           enabled=lambda v: _family(v) == "nvenc",
           description="Extra raw ffmpeg options for the NVENC encoders; they override the "
                       "built-in ones."),
    Option("x265_params", "x265 parameters", "Encoding", "str", "", "--x265-params",
           placeholder="e.g. aq-mode=3:psy-rd=2.0",
           enabled=lambda v: _family(v) == "x265",
           description="Extra libx265 parameters key=value:key=value, overriding the built-in "
                       "tuning."),
    Option("x264_params", "x264 parameters", "Encoding", "str", "", "--x264-params",
           placeholder="e.g. aq-mode=2:psy-rd=1.0,0.15",
           enabled=lambda v: _family(v) == "x264",
           description="Extra libx264 parameters key=value:key=value, overriding the built-in "
                       "tuning."),
    Option("svtav1_params", "SVT-AV1 parameters", "Encoding", "str", "", "--svtav1-params",
           placeholder="e.g. film-grain=8:lp=4",
           enabled=lambda v: _family(v) == "svtav1",
           description="Extra libsvtav1 parameters key=value:key=value, overriding the "
                       "built-in tune and tuning."),
    Option("audio_fallback", "Audio that cannot be copied", "Encoding", "choice", "stop",
           "--audio-fallback", choices=("stop", "flac", "alac", "pcm", "aac"),
           choice_labels={"stop": "stop before the run", "flac": "FLAC (lossless, not .mov)",
                          "alac": "ALAC (lossless)", "pcm": "PCM (lossless)",
                          "aac": "AAC 320 kb/s"},
           description="When the source audio cannot be copied into the output container as "
                       "it is (DVD LPCM into .mp4 / .mkv / .mov, TrueHD into .mp4 / .mov, "
                       "FLAC / Opus into .mov): stop before inference starts, or convert it. "
                       "Checked while the model loads; audio that can be copied is always "
                       "copied."),
    # -- advanced -------------------------------------------------------------
    Option("device", "Device", "Advanced", "str", "cuda:0", "--device",
           description="CUDA device used for inference."),
    Option("hardware_profile", "Hardware profile", "Advanced", "choice", "auto",
           "--hardware-profile", choices=("auto", "generic"),
           description="auto enables the optimized kernels; generic forces PyTorch SDPA.",
           quality=NOT_MEASURED, speed="generic: slower", vram=NOT_MEASURED, ram=NO_CHANGE),
    Option("tiny_decoder_mode", "Tiny Decoder mode", "Advanced", "choice", "auto",
           "--tiny-decoder-mode", choices=("auto", "serial", "parallel"),
           description="Tiny Decoder execution strategy; serial uses less workspace memory.",
           quality=SAME, speed=NOT_MEASURED,
           vram="serial: less; parallel ran out of VRAM at 4K", ram=NO_CHANGE),
    Option("tiny_decoder_channels_last", "Channels-last decoder", "Advanced", "bool", True,
           "--tiny-decoder-channels-last", negatable=True,
           description="Store the Tiny Decoder's convolutions in channels-last layout.",
           quality=NOT_MEASURED, speed=NOT_MEASURED, vram=NOT_MEASURED, ram=NO_CHANGE),
    Option("serial_tiny_decoder", "Serial Tiny Decoder", "Advanced", "bool", False,
           "--serial-tiny-decoder",
           description="Shorthand for Tiny Decoder mode serial."),
    Option("extra_args", "Extra arguments", "Advanced", "str", "",
           placeholder="Free text (appended as is)",
           description="Arguments appended to the end of the command line as they are."),
)

OPTION_BY_KEY = {option.key: option for option in OPTIONS}

# Presets come in two independent kinds: "process" (everything but the
# encoder) and "encode" (the 'Encoding' group).
ENCODE_GROUP = "Encoding"
PRESET_KINDS = ("process", "encode")


def preset_kind(key: str) -> str:
    return "encode" if OPTION_BY_KEY[key].group == ENCODE_GROUP else "process"


def preset_keys(kind: str) -> tuple[str, ...]:
    return tuple(option.key for option in OPTIONS if preset_kind(option.key) == kind)


def default_values() -> dict:
    return {option.key: option.default for option in OPTIONS}


def saved_value_problems(values: dict, keys=None) -> list[str]:
    """Why ``values`` saved in a state file cannot be used by this version:
    unknown options (``keys`` limits the allowed ones), wrong types and
    choices that are not offered. Nothing is converted from older formats."""
    if not isinstance(values, dict):
        return [tr("The settings are not a dictionary")]
    allowed = OPTION_BY_KEY if keys is None else keys
    context = default_values()
    context.update({k: v for k, v in values.items() if k in OPTION_BY_KEY})
    problems = []
    for key, value in values.items():
        if key not in allowed:
            problems.append(tr("Unknown option {key}").format(key=key))
            continue
        option = OPTION_BY_KEY[key]
        if value is None and (option.nullable or option.default is None):
            continue
        kind = option.kind
        if kind == "bool":
            ok = isinstance(value, bool)
        elif kind == "int":
            ok = isinstance(value, int) and not isinstance(value, bool)
        elif kind == "float":
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif kind == "choice":
            ok = value in option.choices_for(context)
        else:
            ok = isinstance(value, str)
        if not ok:
            problems.append(tr("{key}: value {value} is not allowed").format(key=key, value=repr(value)))
    return problems


def sanitize(values: dict) -> dict:
    """Fill missing keys and drop choices that are no longer valid (e.g. an
    NVENC preset after switching to libx265)."""
    for option in OPTIONS:
        values.setdefault(option.key, option.default)
        if option.kind == "choice":
            value = values[option.key]
            if value is not None and value not in option.choices_for(values):
                values[option.key] = option.default
    return values


def _format(value: Any) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def split_extra(text: str) -> list[str]:
    """Split free-form arguments; Windows paths keep their backslashes."""
    parts = shlex.split(text, posix=False)
    return [p[1:-1] if len(p) >= 2 and p[0] == p[-1] == '"' else p for p in parts]


def to_args(values: dict, input_path: str) -> list[str]:
    """Command-line arguments for one job; options left at the CLI default
    (or disabled by other settings) are not passed."""
    args = ["--input", input_path]
    for option in OPTIONS:
        value = values.get(option.key, option.default)
        if option.key in ("split", "extra_args") or not option.is_enabled(values):
            continue
        if value == option.default or (value in (None, "") and option.nullable):
            continue
        if option.kind == "bool":
            if value:
                args.append(option.flag)
            elif option.negatable:
                args.append("--no-" + option.flag[2:])
        else:
            args += [option.flag, _format(value)]
    split = values.get("split", "none")
    if split == "tile":
        args.append("--tile")
    elif split == "full_frame":
        args.append("--full-frame")
    if values.get("extra_args"):
        args += split_extra(values["extra_args"])
    return args


def validate(values: dict) -> list[str]:
    """Problems that would make run_stream refuse the job."""
    problems = []
    if values.get("height") is None and values.get("width") is None:
        problems.append(tr("Set the height or the width"))
    if values.get("extra_args"):
        try:
            split_extra(values["extra_args"])
        except ValueError as error:
            problems.append(tr("Cannot parse the extra arguments: {error}").format(error=error))
    return problems


def diff_from_defaults(values: dict) -> dict:
    return {k: v for k, v in values.items() if k in OPTION_BY_KEY and v != OPTION_BY_KEY[k].default}
