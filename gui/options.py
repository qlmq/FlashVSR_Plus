"""Option schema of ``inference.run_stream`` as seen by the GUI.

One table drives the settings form, the conversion to command-line
arguments, enable/disable rules and preset diffs. It mirrors the CLI parser
without importing it (that would load torch); ``python -m gui.check_options``
verifies the two stay in sync.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from typing import Any, Callable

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
    "hevc_nvenc": "hevc_nvenc（HEVC・GPU）", "libx265": "libx265（HEVC・CPU）",
    "h264_nvenc": "h264_nvenc（H.264・GPU）", "libx264": "libx264（H.264・CPU）",
    "av1_nvenc": "av1_nvenc（AV1・GPU、RTX 40 以降）",
    "libsvtav1": "libsvtav1（AV1・CPU、libsvtav1 入りの ffmpeg が必要）",
    "ffv1": "ffv1（ロスレス・.mkv）",
}
SPLIT_LABELS = {"none": "なし", "tile": "tile（タイル分割）", "full_frame": "full-frame（分割なし4K）"}


@dataclass(frozen=True)
class Option:
    key: str                    # argparse dest (or a GUI-only key)
    label: str
    group: str
    kind: str                   # bool | int | float | str | choice | dir | file
    default: Any = None         # the CLI default; None = argument not passed
    flag: str = ""
    choices: tuple | Callable[[dict], tuple] = ()
    choice_labels: dict = field(default_factory=dict)
    nullable: bool = False      # None is a valid value (left to the CLI)
    placeholder: str = ""       # text shown for None
    negatable: bool = False     # BooleanOptionalAction: --x / --no-x
    help: str = ""
    enabled: Callable[[dict], bool] | None = None
    resets: tuple = ()          # options put back to their default when this one changes

    def choices_for(self, values: dict) -> tuple:
        return self.choices(values) if callable(self.choices) else self.choices

    def is_enabled(self, values: dict) -> bool:
        return self.enabled is None or bool(self.enabled(values))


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
                return "（ロスレスのため不要）"
            if spec["family"] == "nvenc":
                return "（GPU エンコードのため不要）"
            return "（このコーデックでは不要）"
        if key == "threads" and value == 0:
            return "既定（0 = 自動）"
        return f"既定（{value:g}）" if isinstance(value, float) else f"既定（{value}）"
    return text


def _output_name_placeholder(values: dict) -> str:
    return f"（入力名-flashvsrp{_spec(values)['extension']}）"


# (group title, collapsed by default)
GROUPS = (
    ("出力", False),
    ("処理方式", False),
    ("色補正", False),
    ("タイル", False),
    ("時間方向", True),
    ("エンコード", True),
    ("詳細", True),
)

OPTIONS: tuple[Option, ...] = (
    # -- output ---------------------------------------------------------------
    Option("output_dir", "出力先フォルダ", "出力", "dir", None, "--output-dir", nullable=True,
           placeholder="（入力と同じフォルダ）",
           enabled=lambda v: not v.get("output")),
    Option("output_name", "ファイル名", "出力", "str", None, "--output-name", nullable=True,
           placeholder=_output_name_placeholder,
           help="拡張子がなければコーデックの既定（.mp4、ffv1 は .mkv）を付けます",
           enabled=lambda v: not v.get("output")),
    Option("output", "出力パス（直接指定）", "出力", "file", None, "--output", nullable=True,
           placeholder="（指定するとフォルダ・ファイル名より優先）"),
    Option("height", "高さ", "出力", "int", None, "--height", nullable=True,
           placeholder="自動（幅と縦横比から）",
           help="片方だけ指定すると、もう片方は入力の縦横比から計算します"),
    Option("width", "幅", "出力", "int", None, "--width", nullable=True,
           placeholder="自動（高さと縦横比から）"),
    Option("max_frames", "最大フレーム数", "出力", "int", None, "--max-frames", nullable=True,
           placeholder="全部"),
    Option("benchmark", "ベンチマーク（保存しない）", "出力", "choice", None, "--benchmark",
           choices=("inference", "encode"), nullable=True, placeholder="しない（通常の出力）",
           choice_labels={"inference": "inference（推論のみ、エンコードしない）",
                          "encode": "encode（エンコードまで実行、ファイルは作らない）"},
           help="計測用。何も保存しません。inference は量子化・転送までを実行して結果を捨て、"
                "encode は選んだエンコーダーでのエンコードまで実行します（音声の合成はしません）"),
    # -- processing -----------------------------------------------------------
    Option("split", "分割", "処理方式", "choice", "none",
           choices=("none", "tile", "full_frame"), choice_labels=SPLIT_LABELS,
           help="16GB で 4K 出力するには tile か full-frame が必要です"),
    Option("mode", "モード", "処理方式", "choice", "turbo", "--mode",
           choices=("turbo", "base", "v1")),
    Option("ckpt_dir", "チェックポイント", "処理方式", "dir", None, "--ckpt-dir", nullable=True,
           placeholder="（モードの既定）"),
    Option("input_depth", "入力深度", "処理方式", "choice", "8", "--input-depth",
           choices=("auto", "8", "16"),
           choice_labels={"auto": "auto（10bit以上なら16）", "8": "8-bit", "16": "16-bit"}),
    Option("fast_norm", "fast-norm（Triton RMSNorm）", "処理方式", "bool", False, "--fast-norm",
           negatable=True,
           help="約6%高速。INT8 併用時は LayerNorm も量子化に融合（DiT さらに約5%）。ビット単位では一致しません"),
    Option("decoder_fusion", "デコーダー融合（cuDNN）", "処理方式", "bool", False, "--decoder-fusion",
           negatable=True, help="デコーダーが約13%高速。ビット単位では一致しません"),
    Option("decoder_tensorrt", "デコーダー TensorRT", "処理方式", "bool", False, "--decoder-tensorrt",
           negatable=True,
           help="デコーダーが約27%高速（tensorrt が必要）。タイルの大きさごとに初回だけエンジンを作成（約1分）"),
    Option("decoder_int8", "デコーダー INT8（TensorRT）", "処理方式", "bool", False, "--decoder-int8",
           negatable=True, enabled=lambda v: bool(v.get("decoder_tensorrt")),
           help="デコーダーの低解像度部分を INT8 で実行（全体で約8〜9%高速、FP16 比 PSNR 約52dB）。"
                "最初のジョブで値の範囲を計測（そのジョブは FP16）、次のジョブから INT8 エンジンを作成して使用"),
    Option("decoder_dtype", "デコーダー精度", "処理方式", "choice", "bf16", "--decoder-dtype",
           choices=("fp16", "bf16"),
           help="bf16 がオリジナル。fp16 は同じ速度でより正確（TensorRT 使用時は常に fp16）"),
    Option("lq_proj_dtype", "LQ 射影の精度", "処理方式", "choice", "bf16", "--lq-proj-dtype",
           choices=("fp16", "bf16", "int8"),
           choice_labels={"fp16": "fp16", "bf16": "bf16（オリジナル）", "int8": "int8（畳み込みのみ、高速）"},
           help="入力側の畳み込み。bf16 がオリジナル。fp16 は同じ速度でより正確（入力画素も bf16 に丸めない）。"
                "int8 は畳み込みを INT8 で実行（全体で約7%高速、fp16 比 PSNR 約48dB、Triton が必要）"),
    Option("dit_quant", "DiT 量子化（実験的）", "処理方式", "choice", "none", "--dit-quant",
           choices=("none", "fp8", "int8"),
           choice_labels={"none": "なし（オリジナル）", "fp8": "FP8", "int8": "INT8（comfy-kitchen）"},
           help="DiT の大きな Linear 層を量子化 GEMM で実行します。どちらも VRAM 約1.2GiB 減・画質は少し低下。"
                "INT8 は約17%、FP8 は約7% 速くなります"),
    Option("seed", "シード", "処理方式", "int", 1, "--seed"),
    # -- color correction -----------------------------------------------------
    Option("color_correction", "色補正（--cf）", "色補正", "bool", False, "--cf", negatable=True),
    Option("color_correction_levels", "レベル", "色補正", "int", 5,
           "--color-correction-levels", enabled=lambda v: v.get("color_correction")),
    Option("color_correction_chunk_size", "チャンク", "色補正", "int", 16,
           "--color-correction-chunk-size",
           enabled=lambda v: v.get("color_correction") and _split(v) == "none"),
    # -- tiles ----------------------------------------------------------------
    Option("tile_auto", "タイルサイズ自動", "タイル", "bool", False, "--tile-auto",
           negatable=True,
           help="動画ごとに処理する画素数（重なり・パディング・デコーダの分割込み）が最小のサイズを選ぶ",
           enabled=lambda v: _split(v) == "tile"),
    Option("tile_max_pixels", "自動の最大画素数", "タイル", "int", 768 * 3840, "--tile-max-pixels",
           help="タイル 1 枚の上限（既定 768x3840 = 2949120）",
           enabled=lambda v: _split(v) == "tile" and v.get("tile_auto")),
    Option("tile_height", "タイル高さ", "タイル", "int", 1152, "--tile-height",
           enabled=lambda v: _split(v) == "tile" and not v.get("tile_auto")),
    Option("tile_width", "タイル幅", "タイル", "int", 2048, "--tile-width",
           enabled=lambda v: _split(v) == "tile" and not v.get("tile_auto")),
    Option("tile_overlap", "タイル重なり", "タイル", "int", 32, "--tile-overlap",
           enabled=lambda v: _split(v) == "tile"),
    Option("decoder_tile_height", "デコーダ高さ", "タイル", "int", 1152, "--decoder-tile-height",
           enabled=lambda v: _split(v) != "none"),
    Option("decoder_tile_width", "デコーダ幅", "タイル", "int", 2048, "--decoder-tile-width",
           enabled=lambda v: _split(v) != "none"),
    Option("decoder_tile_overlap", "デコーダ重なり", "タイル", "int", 128,
           "--decoder-tile-overlap", enabled=lambda v: _split(v) != "none"),
    Option("tile_color_batch", "色補正バッチ", "タイル", "int", 4, "--tile-color-batch",
           enabled=lambda v: _split(v) != "none"),
    Option("tile_pin_memory", "pin memory", "タイル", "bool", True, "--tile-pin-memory",
           negatable=True, enabled=lambda v: _split(v) != "none"),
    Option("kv_resident_layers", "KV を GPU に残す層数", "タイル", "int", 0,
           "--kv-resident-layers", help="0〜30。VRAM を使う代わりに RAM と転送を減らす",
           enabled=lambda v: _split(v) != "none"),
    Option("kv_prefetch", "KV prefetch", "タイル", "bool", False, "--kv-prefetch",
           negatable=True, help="VRAM に余裕がある時に有効（768x3840 タイルで約3%速い）",
           enabled=lambda v: _split(v) != "none"),
    # -- temporal -------------------------------------------------------------
    Option("temporal_compression", "temporal-compression", "時間方向", "choice", 4,
           "--temporal-compression", choices=(4, 2, 1)),
    Option("temporal_merge", "merge", "時間方向", "choice", "gaussian", "--temporal-merge",
           choices=("gaussian", "first"),
           enabled=lambda v: v.get("temporal_compression", 4) != 4),
    Option("temporal_gaussian_sigma", "sigma", "時間方向", "float", 1.0,
           "--temporal-gaussian-sigma",
           enabled=lambda v: v.get("temporal_compression", 4) != 4
           and v.get("temporal_merge", "gaussian") == "gaussian"),
    # -- encoding -------------------------------------------------------------
    Option("video_codec", "コーデック", "エンコード", "choice", "hevc_nvenc", "--video-codec",
           choices=tuple(CODECS), choice_labels=CODEC_LABELS,
           # Settings of one codec rarely suit another (CQ vs CRF, 10-bit H.264).
           resets=("video_preset", "video_quality", "video_tune", "video_pix_fmt")),
    Option("video_preset", "preset", "エンコード", "choice", None, "--video-preset",
           nullable=True, placeholder=_codec_default("preset"),
           choices=lambda v: _spec(v)["presets"],
           enabled=lambda v: _family(v) != "ffv1"),
    Option("video_quality", "品質（CQ/CRF）", "エンコード", "float", None, "--video-quality",
           nullable=True, placeholder=_codec_default("quality"),
           help="小さいほど高画質。NVENC は 0〜51（av1_nvenc は 0〜63）、libsvtav1 は整数 0〜63",
           enabled=lambda v: _family(v) != "ffv1"),
    Option("video_tune", "tune", "エンコード", "choice", None, "--video-tune",
           nullable=True, placeholder=_codec_default("tune"),
           choices=lambda v: _spec(v)["tunes"],
           enabled=lambda v: _family(v) != "ffv1"),
    Option("video_pix_fmt", "ピクセル形式", "エンコード", "choice", None, "--video-pix-fmt",
           nullable=True, placeholder=_codec_default("pixel_format"),
           choices=lambda v: _spec(v)["pixel_formats"],
           help="h264_nvenc の 10bit は RTX 50 シリーズが必要"),
    Option("video_threads", "スレッド", "エンコード", "int", None, "--video-threads",
           nullable=True, placeholder=_codec_default("threads"),
           help="0 = 自動（libx265 以外）。libsvtav1 は svtav1-params の lp で指定",
           enabled=lambda v: _family(v) not in ("nvenc", "svtav1")),
    Option("nvenc_options", "NVENC追加オプション", "エンコード", "str", "", "--nvenc-options",
           placeholder="例: -bf 3 -rc-lookahead 48",
           enabled=lambda v: _family(v) == "nvenc"),
    Option("x265_params", "x265-params", "エンコード", "str", "", "--x265-params",
           placeholder="例: aq-mode=3:psy-rd=2.0",
           enabled=lambda v: _family(v) == "x265"),
    Option("x264_params", "x264-params", "エンコード", "str", "", "--x264-params",
           placeholder="例: aq-mode=2:psy-rd=1.0,0.15",
           enabled=lambda v: _family(v) == "x264"),
    Option("svtav1_params", "svtav1-params", "エンコード", "str", "", "--svtav1-params",
           placeholder="例: film-grain=8:lp=4",
           enabled=lambda v: _family(v) == "svtav1"),
    # -- advanced -------------------------------------------------------------
    Option("device", "デバイス", "詳細", "str", "cuda:0", "--device"),
    Option("hardware_profile", "hardware-profile", "詳細", "choice", "auto",
           "--hardware-profile", choices=("auto", "generic")),
    Option("attn_kernel", "attn-kernel", "詳細", "choice", "auto", "--attn-kernel",
           choices=("auto", "sdpa", "block_sparse", "triton_block_sparse", "sol_attn",
                    "sage_block_sparse"),
           help="sage_block_sparse: INT8 化した注意で DiT 約 13% 高速（画質わずかに変化）。"
                "sol_attn は実験用（comfy-kitchen が必要・速度向上なし・画質が変わる）"),
    Option("decode_every", "decode-every", "詳細", "str", "auto", "--decode-every",
           help="auto か 4 の倍数", enabled=lambda v: _split(v) == "none"),
    Option("ffn_chunk_tokens", "ffn-chunk-tokens", "詳細", "int", None, "--ffn-chunk-tokens",
           nullable=True, placeholder="自動（full-frame は 32768、他は 0 = 分割なし）",
           help="0 = 分割なし（オリジナルと同じ）。INT8 では値を変えても出力は同じ"),
    Option("sparse_topk_ratio", "sparse-topk-ratio", "詳細", "float", 2.5, "--sparse-topk-ratio",
           help="元の層（5層）が参照するキーブロックの量。小さいほど速いが画質が変わる"),
    Option("kv_cache_blocks", "kv-cache-blocks", "詳細", "int", 3, "--kv-cache-blocks",
           help="元の層（5層）の時間方向キャッシュ長。小さいほど速く RAM も減るが画質が変わる"),
    Option("sliding_local_range", "sliding-local-range", "詳細", "int", 3, "--sliding-local-range",
           help="置き換え層（25層）の空間参照範囲。小さいほど速いが画質が変わる"),
    Option("cache_offload_mode", "KVキャッシュ退避", "詳細", "choice", "auto",
           "--cache-offload-mode", choices=("auto", "never", "always"),
           enabled=lambda v: _split(v) == "none"),
    Option("offload_original_cache", "offload-original-cache", "詳細", "bool", False,
           "--offload-original-cache", enabled=lambda v: _split(v) == "none"),
    Option("tiny_decoder_mode", "TinyDecoder", "詳細", "choice", "auto", "--tiny-decoder-mode",
           choices=("auto", "serial", "parallel")),
    Option("tiny_decoder_channels_last", "channels-last", "詳細", "bool", True,
           "--tiny-decoder-channels-last", negatable=True),
    Option("serial_tiny_decoder", "serial TinyDecoder", "詳細", "bool", False,
           "--serial-tiny-decoder"),
    Option("extra_args", "追加引数", "詳細", "str", "", placeholder="自由入力（そのまま末尾に追加）"),
)

OPTION_BY_KEY = {option.key: option for option in OPTIONS}

# Presets come in two independent kinds: "process" (everything but the
# encoder) and "encode" (the 'エンコード' group).
ENCODE_GROUP = "エンコード"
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
        return ["設定が辞書形式ではありません"]
    allowed = OPTION_BY_KEY if keys is None else keys
    context = default_values()
    context.update({k: v for k, v in values.items() if k in OPTION_BY_KEY})
    problems = []
    for key, value in values.items():
        if key not in allowed:
            problems.append(f"不明な項目 {key}")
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
            problems.append(f"{key} の値 {value!r} は使えません")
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
        problems.append("高さか幅のどちらかを指定してください")
    if values.get("extra_args"):
        try:
            split_extra(values["extra_args"])
        except ValueError as error:
            problems.append(f"追加引数を解釈できません: {error}")
    return problems


def diff_from_defaults(values: dict) -> dict:
    return {k: v for k, v in values.items() if k in OPTION_BY_KEY and v != OPTION_BY_KEY[k].default}
