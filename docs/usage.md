# Command-line usage

[← README](../README.md) · [Installation](installation.md) · [Usage](usage.md) · [Speed and memory](performance.md) · [Original README](README_ORIGINAL.md)

The fork keeps the original command line (`python -m inference.run_stream`,
modes `turbo` / `base` / `v1`, `--decode-every`, `--temporal-compression`; see
the [original README](README_ORIGINAL.md#command-line-inference)) and adds the
options below. Measurements are from an RTX 4070 Ti SUPER 16 GB, 64 GB RAM,
16-core CPU, upscaling 1080p sources to 3840x2160; run-to-run variation is about
±5%.

## Quick start: 4K on a 16 GB GPU

```bash
# Default tiles (2x2 of 2048x1152), color correction
python -m inference.run_stream --input input.mp4 --height 2160 --tile --cf

# Fast with little quality loss (the 4K: Performance preset, see Presets): tile
# size chosen per video (three full-width 768x3840 tiles for 16:9, three
# 1024x2176 tiles for 4:3), INT8 DiT layers (needs comfy-kitchen), INT8
# attention, KV prefetch, fused kernels, decoder through TensorRT with INT8
# MemBlocks (needs tensorrt), INT8 LQ projection convolutions, 16-bit input
# for 10/12-bit sources
python -m inference.run_stream --input input.mp4 --height 2160 --tile \
    --tile-auto --dit-quant int8 --cf --kv-prefetch \
    --fast-norm --decoder-fusion --decoder-dtype fp16 --decoder-tensorrt \
    --decoder-int8 --lq-proj-dtype int8 --input-depth auto \
    --attn-kernel sage_block_sparse \
    --kv-cache-blocks 1

# Speed first, visibly lower quality (the 4K: Fastest preset): the
# above plus INT4 DiT layers and LQ projection convolutions, every decoder
# convolution in INT8, a smaller sparse-attention budget and a deduplicated
# prompt in cross-attention
python -m inference.run_stream --input input.mp4 --height 2160 --tile \
    --tile-auto --dit-quant w4a4 --cf --kv-prefetch \
    --fast-norm --decoder-fusion --decoder-dtype fp16 --decoder-tensorrt \
    --decoder-int8 --decoder-int8-all --lq-proj-dtype int4 --input-depth auto \
    --attn-kernel sage_block_sparse \
    --kv-cache-blocks 1 --sparse-topk-ratio 1.5 --cross-attn-dedup

# Whole frame, no tiling (no tile seams, about 7% slower than --tile)
python -m inference.run_stream --input input.mp4 --height 2160 --full-frame --cf
```

The output goes next to the input as `<input name>-flashvsrp.mp4` and the width
follows the input's display aspect ratio (3840 for 16:9).

Run `python -m inference.run_stream --help` for every option.

## Full frame and tiles

Both modes keep every DiT layer's KV cache in host RAM between stream chunks:
each layer copies its new cache to an exact-size, reused page-locked buffer
on a side CUDA stream (overlapped with compute) and pulls it back just before
it runs. The GPU therefore holds only the weights, the active layer's cache and
the chunk workspace. With `--full-frame` the DiT FFN is also processed in
token slabs (`--ffn-chunk-tokens`, 32768 tokens by default there).

`--full-frame` processes the whole frame as a single tile. The frame is padded
to the model's 128-pixel grid (3840x2160 runs as 3840x2176) and cropped back.
For 4K this needs about 16 GB of page-locked host RAM for the KV caches.
The DiT always sees the whole frame; only the TinyDecoder, which needs several
GB per full-resolution activation, works on overlapping sub-tiles (default
2048x1152 with at least 128 px overlap, each with its own temporal memory,
feather-blended). The decoder is purely convolutional with a local receptive
field, so the blend is seamless.

`--tile` splits each frame into overlapping tiles (default 2048x1152, minimum
overlap 32 px; 2x2 tiles for 3840x2160). All tiles advance through the video
together, one stream chunk at a time; each tile keeps its own KV cache,
LQ-projection cache and TinyDecoder memory in host RAM while the other tiles
run. Decoded tiles are feather-blended in memory.

In both modes there are no intermediate files, `--cf` color correction runs on
the complete frame, the output size only needs to be a multiple of 8, the input
is always read in segments, and `--decode-every` is ignored
(`--cache-offload-mode` / `--offload-original-cache` are ignored with a
warning).

Tile size, measured with `--dit-quant int8 --cf` (45 frames):

| Tiles (height x width) | Count | Speed vs 768 x 3840 | DiT | VRAM peak |
|---|---:|---:|---:|---:|
| 768 x 3840 | 3 | **—** (avg of 3) | 21.7 s | 7.58 GiB |
| 768 x 2048 | 6 | −1.6% | 22.1 s | 6.96 GiB |
| 1152 x 2048 (default) | 4 | −2.8% (avg of 3) | 22.8 s | 8.60 GiB |
| 1152 x 3840 | 2 | −3.0% | 23.4 s | 9.49 GiB |
| 1152 x 1408 | 6 | −4.5% | 23.0 s | 7.06 GiB |
| 640 x 3840 | 4 | −7.4% | 23.3 s | 6.95 GiB |

Three full-width tiles process the least area (2160 is not a multiple of 128,
so a single tile row is not possible). Seam visibility has not been compared.

## Input decoding

Input video is decoded with ffmpeg using the stream's own YUV matrix and
range (untagged sources: BT.709 from 720 lines up, BT.601 below), and the
center crop honours the sample aspect ratio, so anamorphic DVDs fill a 16:9
target. Inputs flagged as interlaced produce a warning: deinterlace them first.
The YUV to RGB conversion uses zimg (`zscale`), which honours the chroma
siting tag (swscale assumed centered chroma, shifting color edges by half a
pixel for the usual left-sited 4:2:0). The original reader (OpenCV) converted
BT.709 HD sources with the BT.601 matrix, shifting their colors.

`--input-depth 16` decodes the input as 16-bit RGB and resizes it in float, so 10/12-bit
sources reach the model without rounding to 8 bits (window stored as float16,
twice the RAM of uint8). It is about 7% slower than the default 8-bit path
(1080p 10-bit to 4K `--tile`). `auto` picks 16
for sources above 8 bits; the default is 8 (the original behavior). The startup report shows the source pixel format and chosen depth.

The total frame count is read exactly (the container's frame count, or a
packet count without decoding) so the progress bar and ETA are correct. The
packet count (mkv) reads the whole file, so it runs in the background: until it
is done, duration × fps is used and the startup report shows `≈`.

## Output path and size

- `--output` is optional. Without it the file is written to `--output-dir`
  (default: the input's folder) as `--output-name` (default:
  `<input name>-flashvsrp.mp4`, `.mkv` for `--video-codec ffv1`). Writing over
  the input is refused.
- `--height` or `--width` alone is enough: the other side follows the input's
  display aspect ratio (sample aspect ratio applied), rounded to a multiple of
  8.
- Without `--tile` / `--full-frame` the model needs multiples of 128. Other
  sizes are processed at a larger multiple of 128 and downscaled at the end
  (bicubic with antialiasing on the GPU, never enlarged): 1920x1080 runs at
  2048x1152 and 1440x1080 at 1536x1152. The aspect ratio is kept when that
  costs at most 25% more pixels than rounding each side up; otherwise each
  side is rounded up (1280x720 runs at 1280x768) and the downscale undoes the
  slight stretch (the input is cropped to the output's aspect ratio, so
  nothing is cut off for the processing size). The console shows the processing size next to the output
  size.

## Output encoding

Without encoding options the output is written as the original FlashVSR+
wrote it: H.264 with `libx264`, `-preset veryfast -crf 25`, 8-bit 4:2:0
(`yuv420p`), no tune and no extra parameters, x264 choosing its own thread
count (the original's imageio writer turns its default quality 5 into CRF 25).
The encoding settings are meant to come from the caller (a front end with its
own encoding presets passes `--video-codec`, `--video-preset`,
`--video-quality`, `--video-tune`, `--video-pix-fmt`, `--video-threads` and the
codec's parameters); a codec the original does not have defaults to roughly
the same quality as the original's (estimated, not measured):

| `--video-codec` | Preset | Quality | Tune | Pixel format | Built-in options |
| --- | --- | --- | --- | --- | --- |
| `libx264` (default) | `veryfast` | CRF 25 | none | `yuv420p` | none |
| `libx265` | `fast` | CRF 27 | none | `yuv420p10le` | none |
| `h264_nvenc` | `p4` | CQ 26 | `hq` | `yuv420p` | NVENC options below |
| `hevc_nvenc` | `p4` | CQ 28 | `hq` | `yuv420p10le` (`p010le`) | NVENC options below, `-maxrate 80M -bufsize 160M` |
| `av1_nvenc` | `p4` | CQ 33 | `hq` | `yuv420p10le` (`p010le`) | NVENC options below |
| `libsvtav1` | `8` | CRF 32 | `vq` | `yuv420p10le` | `enable-variance-boost=1:lp=5` |
| `ffv1` | — | lossless | — | `yuv420p10le` | `-level 3 -coder 1 -context 1 -g 1 -slices 24 -slicecrc 1 -threads 0` |

Until 2026-12-22 the default was `hevc_nvenc` at `-preset p7 -tune uhq -cq 16`,
with every codec set for the highest practical quality and x264 / x265 given
built-in tuning (`aq-mode=3:bframes=8` with `-tune film`;
`aq-mode=3:aq-strength=0.8:psy-rd=2.0:psy-rdoq=1.0:sao=0:deblock=-1,-1:bframes=8`).
To get those, pass them as options.

For 10-bit output formats the frames are piped to ffmpeg as 16-bit RGB
(`rgb48le`), so gradations finer than 8 bits survive into the 10-bit encode;
8-bit formats (`yuv420p`) use `rgb24`. The output is BT.709 (`hvc1` tag for
HEVC in `.mp4`/`.mov`).
The RGB to YUV conversion uses zimg (`zscale`), like the input: chroma is
left-sited, as players assume for 4:2:0, and limited-range levels are exact
(10-bit white is 940). It used swscale until 2026-12-13, which centered the
chroma (colors half a pixel too far left) and made 10-bit output slightly too
bright (white 943).

The NVENC encoders (`h264_nvenc`, `hevc_nvenc`, `av1_nvenc`) encode at
constant quality with
`-rc vbr -b:v 0 -multipass fullres -spatial_aq 1 -temporal_aq 1 -aq-strength 8 -rc-lookahead 20 -b_ref_mode middle -bf 4`;
with `--video-tune lossless` the three AQ options are left out (NVENC refuses
them there; `av1_nvenc` on an RTX 40 series GPU has no lossless mode at all and
fails the test encode). `--nvenc-options` comes after them and wins, `-tune` and the
quality included. They keep CPU and RAM usage low; at 4K, `p7 -tune uhq`
needed about 2 GiB of VRAM for `hevc_nvenc` and 2.2 GiB for `av1_nvenc` (with
constant quality, `-rc-lookahead` 8 to 60 gave the same size and PSNR, while
32 needs about 0.45 GiB and 60 about 1 GiB more than 20).
Without an explicit `-maxrate`, `hevc_nvenc` capped a 4K encode near 21 Mbps
and ignored the CQ value (CQ 12 to 24 gave identical files, PSNR-Y 44.7 dB
on a FlashVSR+ output). The 80 Mbps ceiling lets CQ work below it: on the
same clip CQ 16 gives 81 Mbps (PSNR-Y 48.7 dB, about the same as without any
ceiling), CQ 20 49 Mbps (47.1 dB), CQ 24 30 Mbps (45.6 dB). Change it with
e.g. `--nvenc-options "-maxrate 40M -bufsize 80M"`. `h264_nvenc` and `av1_nvenc`
showed no such cap and get no ceiling. AV1 CQ runs from 0 to 63: on a 4K
FlashVSR+ output, `av1_nvenc` CQ 20 matched the quality of `hevc_nvenc` CQ 16
with its bitrate unrestricted (PSNR-Y 48.6 against 48.7 dB) in a 14% smaller
file. `av1_nvenc` needs an RTX 40 series or newer GPU, 10-bit `h264_nvenc` an
RTX 50 series GPU.

Option spellings differ between ffmpeg builds (e.g. `-spatial_aq` vs
`-spatial-aq`), so the built-in NVENC options are matched against
`ffmpeg -h encoder=hevc_nvenc`; any the bundled ffmpeg lacks are skipped with a
warning. A one-second test encode runs while the model loads, so encoder
problems are reported before inference starts. The input's audio stream is copied as
before, up to the end of the video; every video frame is kept (the original
dropped the last ones when the audio ended first or together with the video).

x264 and x265 get no built-in parameters: `--x264-params` / `--x265-params`
are passed as given, after `threads=N` (x264) or `pools=N` (x265) when
`--video-threads N` is given. x265 at 4K can use several GB of RAM; lower it
with e.g. `--x265-params "rc-lookahead=20:bframes=4:frame-threads=3"`.
libx264 also writes 10-bit (`--video-pix-fmt yuv420p10le`, High 10), which
many hardware decoders cannot play.

`--video-codec libsvtav1` encodes AV1 on the CPU with SVT-AV1 (Main profile)
with `-svtav1-params tune=N:enable-variance-boost=1:lp=5` (`--video-tune`, by
default `vq` = 0; more bits for low-contrast areas; one level less
parallelism than SVT-AV1 picks on 32 threads: the same output with 12 instead
of 20 GiB of memory reserved at 4K, 6 to 13% slower on its own);
`--svtav1-params` appends to or overrides them, and `--video-tune` picks `vq`,
`psnr`, `ssim`, `ms-ssim` or `vmaf`. The ffmpeg
bundled with imageio-ffmpeg has no libsvtav1: point `IMAGEIO_FFMPEG_EXE` (in
`.env`, see below) to an ffmpeg built with it, such as a gyan.dev "full"
build; FlashVSR+ then uses that ffmpeg for reading the input too (the
output was bit-identical with ffmpeg 9.0.2 essentials and 9.1 full). Measured
at 4K on a 16-core / 32-thread CPU, preset 2 encodes about 3 fps on its own
(preset 3 4.7, preset 4 8 fps) with about 15 cores and 5-6.5 GiB of RAM;
SVT-AV1 holds a few dozen frames for its lookahead, so the end of each job
waits for them (about 23 s at preset 2, 15 s at preset 3). On one 4K clip,
CRF 16 at preset 3 gave 55 Mbps at PSNR-Y 48.0 dB (`av1_nvenc` CQ 20:
69 Mbps, 48.6 dB). SVT-AV1's own `Svt[info]` log lines
(version and settings, printed regardless of ffmpeg's log level) are hidden
by setting `SVT_LOG=2` (warnings and errors only) unless `SVT_LOG` is already
set.

`--video-codec ffv1` writes lossless FFV1 version 3 (range coder, large
context, every frame a keyframe, 24 slices with CRCs) into `.mkv`, 10-bit 4:2:0
by default (`yuv422p10le` / `yuv444p10le` keep more chroma). It is meant as an
intermediate for editing or re-encoding: a 4K frame takes about 5 MB, so
expect several GB per minute. `--video-preset`, `--video-quality` and
`--video-tune` do not apply.

```bash
python -m inference.run_stream ... --video-codec libx264 --video-preset slow --video-quality 18
python -m inference.run_stream ... --video-codec hevc_nvenc --video-preset p7 --video-tune uhq --video-quality 16 --nvenc-options "-bf 3"
python -m inference.run_stream ... --video-codec libx265 --video-threads 32 --x265-params "aq-mode=3:psy-rd=1.5"
python -m inference.run_stream ... --video-codec ffv1 --video-pix-fmt yuv444p10le
```

## Presets

The speed and memory figures in [Speed and memory](performance.md) name
these option sets. They were the built-in processing presets of this fork's
batch GUI (removed on 2026-12-22); a front end now holds them. The options
that do not degrade the output are `--cf --decoder-fusion --decoder-dtype fp16
--lq-proj-dtype fp16 --input-depth auto` ("lossless" below). Without the
`tensorrt` package the decoder runs in PyTorch.

| Preset | Options |
| --- | --- |
| `4K: Quality` | `--height 2160 --full-frame`, lossless |
| `4K: Balanced` | `4K: Quality` plus `--kv-prefetch --dit-quant int8 --decoder-tensorrt --decoder-int8 --attn-kernel sage_block_sparse` |
| `4K: Performance` | `--height 2160 --tile --tile-auto --kv-prefetch`, lossless except `--lq-proj-dtype int8`, plus `--fast-norm --dit-quant int8 --decoder-tensorrt --decoder-int8 --attn-kernel sage_block_sparse --kv-cache-blocks 1` |
| `4K: Fastest` | `4K: Performance` with `--dit-quant w4a4 --lq-proj-dtype int4`, plus `--decoder-int8-all --sparse-topk-ratio 1.5 --cross-attn-dedup` |
| `FHD: Quality` | `--height 1080 --decode-every 60`, lossless (no tiling: processed at 1152 and downscaled; without `--decode-every` the whole input is loaded into RAM) |
| `FHD: Balanced` | `--height 1080 --full-frame`, lossless, plus the `4K: Balanced` additions except `--kv-prefetch` |
| `FHD: Performance` | `--height 1080 --tile`, the `4K: Performance` options except `--tile-auto --kv-prefetch` (one default tile covers 1080p) |
| `FHD: Fastest` | `FHD: Performance` with the `4K: Fastest` changes |

`AV1 NVENC` in the measurements is the encoding `--video-codec av1_nvenc
--video-preset p7 --video-tune uhq --video-quality 20` with the NVENC options
of [Output encoding](#output-encoding) (the GUI's default encoding preset).

## Console report and progress

`inference.run_stream` prints a sectioned report: **Setup** (GPU, kernels,
model load time), **Job** (input format and color interpretation, exact frame
count, output size and path, encoder, warnings), **Inference** (a progress bar
with frames, fps, elapsed time and ETA, redrawn in place on a terminal and one
line per chunk otherwise) and **Done** (start / end time, total and inference
time, fps, output file size, peak VRAM and RAM against the installed amounts,
and a per-stage timing chart). Colors are used on terminals only; set
`NO_COLOR` to disable them.

With `--tile` / `--full-frame` the stage chart shows GPU time: each stage is
timed with CUDA events from its start to the end of the work it queued, so
the CPU can prepare the next stage while the GPU still runs the previous one.
CPU work hidden under GPU work counts about 0, and the stages add up to about
the inference time. `FLASHVSR_STAGE_SYNC=1` restores the earlier wall-clock
timing, which synchronizes the GPU at every stage boundary (about 20 times
per chunk; 4K Performance about 2% slower). Shares from the two methods are
not comparable.

Without `--tile` / `--full-frame` the progress counts the frames through the
DiT, reported at most every 10 seconds (chunks take about 3 s at FHD): decoded frames only appear once per `--decode-every`
segment (or at the very end with `auto`), so the bar can reach the total while
the last segment is still being decoded.

`--progress-json` additionally prints `@@progress {json}` lines (`start`,
`chunk`, `done` events, and `temporary` with the path of each temporary file)
for front ends. With it, a `cancel` line on
stdin stops the run like Ctrl+C.

Ctrl+C (or `cancel`) stops the encoder without waiting for it to write out the
frames it holds (SVT-AV1 at 4K would take about 20 s), removes the temporary
files and exits with status 130, within a few seconds (once the GPU finishes
the work already queued). The output file is replaced only by a complete
result, so a canceled run never leaves a broken file under the output's name
or removes an earlier output.

## Environment file (`.env`)

Machine-specific environment variables such as `TEMP` go in a `.env` file in
the repository root, one `KEY=VALUE` per line (`.env` is git-ignored):

```text
TEMP=D:\Temp
TMP=%TEMP%
```

`inference.run_stream` and `inference.cli` load it with python-dotenv
when they start. Values in `.env`
override the environment (Windows always sets `TEMP` and `TMP`), and `${VAR}` /
`%VAR%` are expanded in file order. Importing the
`inference` package does not read it, so host applications are unaffected.

The video is first encoded without audio to a temporary file
(`.<output name>.<random><ext>`), and the source audio is then muxed into
`.<output name>.<random>.partial<ext>` next to the output, which replaces the
output once complete. The first file goes next to the output unless
`FLASHVSR_TEMP_VIDEO_DIR` names another folder (created when missing), for
example:

```text
FLASHVSR_TEMP_VIDEO_DIR=D:\Temp\flashvsr
```

`IMAGEIO_FFMPEG_EXE` (an imageio-ffmpeg setting) selects the ffmpeg used for
reading and writing, e.g. one with libsvtav1 for `--video-codec libsvtav1`:

```text
IMAGEIO_FFMPEG_EXE=C:\Enc\FFmpeg\bin\ffmpeg.exe
```

With `--tile` / `--full-frame`, `run_stream` sets
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless it is already set
(in the environment or `.env`). Without it, PyTorch's cache fragments between
the DiT and the TensorRT decoder's multi-GiB workspace: at 4K the reserved
VRAM was 14.7 GiB for an 11.1 GiB peak (11.6 GiB with it), close enough to
16 GB for Windows to start moving memory to the shared GPU memory. Speed and
output are unchanged. Set the variable to an empty value to use PyTorch's
default. Runs without tiles keep PyTorch's default: there, running out of
memory with expandable segments raises an error that leaves the allocator
unusable, so the Tiny Decoder could not fall back from parallel to serial
decoding (`--tiny-decoder-mode auto`, the default) and the run failed (FHD:
Quality reserves about 0.7 GiB more without it, same output).

## Options added or changed

These rows supersede the corresponding rows of [CLI Options](README_ORIGINAL.md#cli-options).
Options that have no effect with the others given (`--decoder-int8` without `--decoder-tensorrt`, `--tile-auto` without `--tile`, ...) are listed as warnings at the start of the run.

| Option | Default | Description |
|---|---:|---|
| `--output PATH` | none | Output file path; takes precedence over the two options below. The codec's extension is added when it has none (ffmpeg picks the container from it). |
| `--output-dir DIR` | input's folder | Output folder. |
| `--output-name NAME` | `<input name>-flashvsrp.mp4` | Output file name (the codec's extension, `.mp4` or `.mkv` for FFV1, is added when it has none). |
| `--width N` / `--height N` | — | Output size. Give one of them and the other follows the input's display aspect ratio (SAR applied), rounded to a multiple of 8. Untiled sizes that are not multiples of 128 are processed at a larger multiple of 128 and downscaled at the end. |
| `--benchmark [inference\|encode]` | off | Benchmark mode, nothing is saved (no warm-up or repeated runs). `inference` (also plain `--benchmark`): run everything up to the encoder (color correction, quantization to the codec's bit depth, copy to the host) and drop the frames, leaving out the encoder's share of the run (about 6% faster than an `av1_nvenc` encode at 45 frames). `encode`: also encode with the selected encoder into ffmpeg's null muxer (no file, no audio mux), to include the encoder's cost. |
| `--full-frame` | off | Process the whole frame without tiling. |
| `--tile` | off | Enable tiled inference. |
| `--tile-height N` / `--tile-width N` | `1152` / `2048` | Tile size, multiples of 128. When the output fits in one tile along an axis, that axis is padded to a multiple of 128 and covered by one tile (cropped after blending), so 768x3840 tiles give three full-width tiles for both 16:9 (3840x2160) and 4:3 (2880x2160, padded to 2944) output. |
| `--tile-auto` | off | Choose the tile size per video: the fewest pixels processed by the DiT and the decoder (tile count x (tile area + decoder sub-tile area), overlaps and padding included), shortest side at least 512, ties to fewer tiles. `--tile-height` / `--tile-width` are ignored. 16:9 4K gets three 768x3840 tiles; 4:3 4K (2880x2160) gets three 1024x2176 tiles, about 10% faster than 2944x768 strips (1.39 vs 1.25 fps, 4K: Performance settings) with less VRAM (7.9 vs 9.1 GiB), because the decoder no longer splits each tile into overlapping 2048-wide sub-tiles. |
| `--tile-max-pixels N` | `2949120` | Largest tile area (768x3840) `--tile-auto` may choose. |
| `--tile-overlap N` | `32` | Minimum overlap between tiles (multiple of 8). |
| `--color-correction-batch N` | `4` | With `--tile` / `--full-frame`: frames per GPU batch of the `--cf` color correction on the merged frames. |
| `--pin-host-memory/--no-pin-host-memory` | on | With `--tile` / `--full-frame`: keep the caches parked in host RAM in page-locked memory. |
| `--ffn-chunk-tokens N` | `32768` with `--full-frame`, else `0` | FFN token slab size; `0` disables slabbing (as in the original). Tiles of up to 768x3840 have at most 46080 tokens per chunk, and running them as one slab made the DiT about 4% faster than 32768-token slabs with no change in peak VRAM. With `--dit-quant int8` the slab size does not change the output; with BF16 Linear layers cuBLAS rounds differently by slab size (PSNR about 58 dB). |
| `--decoder-tile-height N` / `--decoder-tile-width N` | `1152` / `2048` | Decode larger regions in sub-tiles of this size (multiples of 128); `0` disables. |
| `--decoder-tile-overlap N` | `128` | Minimum decoder sub-tile overlap (multiple of 8). |
| `--kv-prefetch/--no-kv-prefetch` | off | Copy the next layer's KV cache to the GPU during the current layer (about 1 GiB more VRAM). |
| `--kv-resident-layers N` | `0` | Keep the first N DiT layers' KV caches on the GPU for every tile (more VRAM, less RAM). |
| `--decoder-mem-resident N\|all\|auto` | `auto` | With `--tile` / `--full-frame`: keep the Tiny Decoder's temporal memory of the first N decoder sub-tiles (tile by tile), or of all, on the GPU between chunks instead of host memory. Same output; saves a device-to-host and a host-to-device copy per sub-tile and chunk for 0.5 GiB (768x2048 sub-tile) to 0.74 GiB (1152x2048) of VRAM each. `auto` measures the whole GPU once the job's memory use has settled (after about 5 chunks; the encoder, the desktop and other programs count) and keeps as many as fit within 87% of its memory, and while Windows has RAM and page file left to promise; above 90% it moves some back. `0` keeps all of them in host memory. |
| `--kv-cache-blocks N` | `3` | Temporal KV cache length of the 5 sparse (original) layers; `1` saves about 3 GiB RAM at 4K, changes the output (experimental). |
| `--cross-attn-dedup` | off | Attend to each distinct prompt token once (the 451 padding tokens as one, weighted by their count); about 1.5% faster, PSNR 52 dB. |
| `--sparse-topk-ratio R` | `2.5` | Top-k budget of the sparse layers; smaller changes the output, about 2% faster at best (experimental). |
| `--sliding-local-range N` | `3` | Spatial range of the 25 sliding (turbo) layers; `2` visibly changes the output and is not faster (experimental). |
| `--input-depth {8,16,auto}` | `8` | Decode the input as 8-bit or 16-bit RGB (`auto`: 16 for 10/12-bit sources). |
| `--fast-norm/--no-fast-norm` | off | Fused Triton RMSNorm in the DiT (faster, not bit-identical); with `--dit-quant int8` also LayerNorm + modulation fused into the INT8 activation quantizer. |
| `--decoder-fusion/--no-decoder-fusion` | off | Fused cuDNN conv + ReLU / conv + add + ReLU in the Tiny Decoder (about 13% faster decoding, not bit-identical). |
| `--decoder-dtype {fp16,bf16}` | `bf16` | Tiny Decoder precision (`bf16`: the model dtype, as in the original). FP16 is as fast and much closer to FP32; `--decoder-tensorrt` always uses FP16. |
| `--lq-proj-dtype {fp16,bf16,int8,int4}` | `bf16` | LQ projection precision (`bf16`: the model dtype, as in the original). FP16 is as fast and closer to FP32, and takes the input pixels without BF16 rounding. `int8`: FP16 with the two convolutions as INT8 GEMMs (7-8% faster overall, 48.5 dB against FP16; needs Triton). `int4`: the two convolutions as W4A4 GEMMs like `--dit-quant w4a4` (about 1.5-2% faster than `int8`, 45.4 dB against it). |
| `--decoder-tensorrt/--no-decoder-tensorrt` | off | Run the Tiny Decoder through a cached TensorRT FP16 engine (needs `tensorrt`; see [Speed and memory](performance.md)). |
| `--decoder-int8/--no-decoder-int8` | off | With `--decoder-tensorrt`: run the decoder's MemBlock convolutions as INT8 (8-9% faster overall, 52 dB against FP16). The first job calibrates and stays FP16. |
| `--decoder-int8-all/--no-decoder-int8-all` | off | With `--decoder-tensorrt`: run every decoder convolution as INT8, including the full-resolution layers (faster, visibly softer: 39.6 dB against `--decoder-int8`). Calibrated like `--decoder-int8`, with its own ranges. |
| `--dit-quant {none,fp8,int8,w4a4}` | `none` | Experimental quantized Linear layers in the DiT, all with less VRAM and lower quality: `int8` (comfy-kitchen INT8, about 17% faster), `fp8` (about 7% faster) or `w4a4` (INT4 weights and activations, GEMMs 10-15% faster than `int8`, visibly noisier: 37.7 dB against `int8`; see [Speed-first options](performance.md#speed-first-options-fastest-presets)). |
| `--attn-kernel NAME` | `auto` | Adds `sage_block_sparse` (INT8 QK / FP16 PV Triton kernel with the learned mask, faster, not bit-identical) and `sol_attn` (experimental, comfy-kitchen) to the original backends (`auto`, `sdpa`, `block_sparse`, `triton_block_sparse`). |
| `--video-codec NAME` | `libx264` | `libx264` / `h264_nvenc` (H.264), `libx265` / `hevc_nvenc` (HEVC), `av1_nvenc` (AV1, RTX 40 and newer), `libsvtav1` (AV1 on the CPU, needs an ffmpeg with libsvtav1), `ffv1` (lossless, `.mkv`). The default is the original's (until 2026-12-22 `hevc_nvenc`). Each codec's defaults are in [Output encoding](#output-encoding). |
| `--video-preset NAME` | per codec (`veryfast` for libx264) | `p1`-`p7` for NVENC (default `p4`), `ultrafast`-`placebo` for x264 / x265 (default `veryfast` / `fast`), `0` (slowest)-`13` for libsvtav1 (default `8`). |
| `--video-quality N` | per codec (`25` for libx264) | CQ for NVENC (0-51, `av1_nvenc` 0-63; default `h264_nvenc` 26, `hevc_nvenc` 28, `av1_nvenc` 33), CRF for x264 / x265 (default 25 / 27), integer CRF 0-63 for libsvtav1 (default 32); lower is higher quality and larger. |
| `--video-tune NAME` | `none` / `hq` / `vq` | NVENC: `hq` (default), `uhq` (HEVC / AV1 only), `ll`, `ull`, `lossless` (leaves out the built-in AQ options); x264: `film`, `grain`, `animation`, ... (default `none`); x265: `grain`, `psnr`, `ssim`, ... (default `none`); libsvtav1: `vq` (default), `psnr`, `ssim`, `ms-ssim`, `vmaf`. |
| `--video-pix-fmt NAME` | per codec | `yuv420p10le` for HEVC / AV1 / FFV1, `yuv420p` for H.264. 10-bit is mapped to `p010le` for NVENC; x264 / x265 / FFV1 also take `yuv422p10le` / `yuv444p10le`, H.264 and FFV1 `yuv444p`. |
| `--video-threads N` | not set / `0` | x265 thread pool size (`pools=N`) and x264 threads (`threads=N`), put before `--x265-params` / `--x264-params`; when not set, x264 / x265 choose themselves (until 2026-12-22: 32). FFV1 threads (`0`: chosen by ffmpeg). `0` means automatic except for x265. |
| `--x265-params STR` | empty | `key=value:key=value` x265 parameters, passed as given (no built-in tuning since 2026-12-22). |
| `--x264-params STR` | empty | `key=value:key=value` x264 parameters, passed as given (no built-in tuning since 2026-12-22). |
| `--svtav1-params STR` | empty | Extra `key=value:key=value` SVT-AV1 parameters (e.g. `film-grain=8`, `lp=4`); they override the built-in tune and tuning. libsvtav1 does not take `--video-threads`. |
| `--audio-fallback {stop,flac,alac,pcm,aac}` | `stop` | When the source audio cannot be copied into the output container as it is (DVD LPCM into `.mp4` / `.mkv` / `.mov`, TrueHD into `.mp4` / `.mov`, FLAC / Opus into `.mov`): `stop` before inference starts (checked by writing a second of it while the model loads), or convert it to FLAC (lossless, not into `.mov`), ALAC (lossless), PCM (lossless, 16 or 24-bit as the source) or AAC 320 kb/s. Audio that can be copied is always copied. |
| `--nvenc-options STR` | empty | Extra raw ffmpeg options for `hevc_nvenc` / `h264_nvenc` / `av1_nvenc`, e.g. `"-bf 3 -rc-lookahead 48"`; they override the built-in options, `-tune` and the quality included. |
| `--progress-json` | off | Also print machine-readable `@@progress {json}` lines (`start`, `chunk`, `done`, `temporary`) and stop like Ctrl+C on a `cancel` line on stdin. |

## Attention backends

The original backends (`block_sparse`, `triton_block_sparse`, `--hardware-profile
generic` for SDPA) are described in the
[original README](README_ORIGINAL.md#attention-backend-examples). This fork adds:

Try comfy-kitchen's Sol-Attn instead of the learned sparse mask (this fork,
experimental, see [Speed and memory](performance.md)):

```bash
python -m inference.run_stream ... \
    --attn-kernel sol_attn
```

Use the SageAttention-style INT8 kernel with the learned sparse mask (this
fork, faster, output changes slightly):

```bash
python -m inference.run_stream ... \
    --attn-kernel sage_block_sparse
```
