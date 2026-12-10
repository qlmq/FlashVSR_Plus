<div align="center">

<h1>⚡ FlashVSR+</h1>

<p>
  <strong>Ruchang Yao<sup>1,2</sup> &nbsp; Shi Guo<sup>1,†</sup> &nbsp; Junhao Zhuang<sup>3</sup> &nbsp; Mingde Yao<sup>2,4</sup> &nbsp; Xin Cai<sup>1,2</sup></strong><br>
  <strong>Jiahao Zhan<sup>2</sup> &nbsp; Bin Fu<sup>1</sup> &nbsp; Xinyuan Chen<sup>1</sup> &nbsp; Yu Qiao<sup>1</sup> &nbsp; Tianfan Xue<sup>1,2,4,†</sup></strong>
</p>

<p>
  <sup>1</sup>Shanghai AI Lab &nbsp; <sup>2</sup>MMLAB CUHK &nbsp; <sup>3</sup>Tsinghua University &nbsp; <sup>4</sup>CPII under InnoHK<br>
  <sup>†</sup> Corresponding authors.
</p>

<p>
  <a href="https://flashvsr.tech"><img src="https://img.shields.io/badge/Project-333333?style=flat&amp;logo=googlechrome&amp;logoColor=white" alt="Project"></a>
  &nbsp;
  <a href="https://huggingface.co/ruchangyao/FlashVSR_plus"><img src="https://img.shields.io/badge/Models-333333?style=flat&amp;logo=huggingface&amp;logoColor=FFD21E" alt="Models"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/ruchangyao/FlashVSR_Plus_Dataset"><img src="https://img.shields.io/badge/Dataset-333333?style=flat&amp;logo=huggingface&amp;logoColor=FFD21E" alt="Dataset"></a>
  &nbsp;
  <a href="https://arxiv.org/abs/2610.17552"><img src="https://img.shields.io/badge/arXiv-333333?style=flat&amp;logo=arxiv&amp;logoColor=white" alt="arXiv"></a>
</p>

<p>
  <a href="#installation">Installation</a> ·
  <a href="#model-files">Model files</a> ·
  <a href="#command-line-inference">Run inference</a> ·
  <a href="#python-api">Python API</a>
</p>

</div>

**Your star means a lot for us to develop this project!** :star:
## Overview

[![FlashVSR+ teaser: visual comparisons and inference performance](assets/teaser.png)](assets/teaser.pdf)

**FlashVSR+** is an efficient one-step diffusion framework for high-quality video super-resolution, enabling **spatially untiled 4K inference on a single 24GB RTX 4090 GPU**.

FlashVSR+ introduces two key innovations:

- **Hybrid Attention:** Exploits spatial and temporal attention locality while retaining sparse global interactions, achieving up to **2× DiT acceleration** and **45% lower peak memory**.
- **Reward-Yield Distribution Matching Distillation (RY-DMD):** Enables preference alignment with black-box rewards without differentiating through the reward model, improving perceptual quality and generalizing to text-to-image generation.

We release the inference code, pretrained models, and training dataset to facilitate further research and applications.

## Highlights

- **Three presets:** run Turbo, Base, or V1 through the same CLI and Python API. V1 uses the same inference configuration as Base with its own checkpoints.
- **Large-motion support:** lower `--temporal-compression` from `4` (default) to `2` or `1` to better preserve motion details in videos with large motion.
- **Long-video option:** a numeric `--decode-every` reads and writes video in segments; the default `auto` mode loads the full input.
- **Attention backends:** use Block Sparse Attention, the included Triton operator, or PyTorch SDPA.

## This Fork: 4K on a 16 GB GPU

This fork adds 4K output on a 16 GB consumer GPU (developed and measured on
Windows 11 with an RTX 4070 Ti SUPER 16 GB and 64 GB RAM, for DVD to HD
sources). Everything from the original release keeps working; the additions
are documented in [Fork Additions](#fork-additions) and [Batch GUI](#batch-gui).

- **4K without a 24 GB GPU:** `--tile` (overlapping tiles blended in memory) or
  `--full-frame` (whole frame, every layer's KV cache parked in host RAM).
  No intermediate files; `--cf` color correction runs on the merged frame.
- **Faster:** fused Triton kernels, pipelined I/O, `--fast-norm`,
  `--decoder-fusion`, experimental `--dit-quant int8` / `--dit-quant fp8` DiT layers,
  SageAttention-style INT8 attention (`--attn-kernel sage_block_sparse`),
  KV prefetch. About 1.05 fps for
  1080p to 4K with the fastest settings, against 0.48 fps for the first tiled
  version.
- **Correct input colors:** input decoded with ffmpeg/zimg using the stream's
  own YUV matrix, range and chroma siting; anamorphic DVDs keep their display
  aspect; 10/12-bit sources can be read at 16 bits.
- **Original behavior by default:** options of this fork that change the
  output (`--fast-norm`, `--decoder-fusion`, `--decoder-dtype fp16`,
  `--lq-proj-dtype fp16`, `--input-depth auto`, `--dit-quant int8` / `--dit-quant fp8`, `--attn-kernel sage_block_sparse`,
  ...) are off unless given; the
  Batch GUI's `Performance` presets turn them on.
- **HEVC 10-bit output:** `hevc_nvenc` by default; `libx265`, H.264
  (`h264_nvenc`, `libx264`), AV1 (`av1_nvenc`, `libsvtav1`) and lossless FFV1 (`.mkv`)
  optional, with every
  encoder parameter available on the command line.
- **Easier CLI:** output path and size can be derived from the input, a
  sectioned console report with a progress bar, a per-stage timing / memory
  summary, and machine-readable progress for front ends.
- **Batch GUI:** a PySide6 job queue with per-job settings and presets.
- **`.env` support:** machine-specific variables such as `TEMP` live outside
  the repository.

**License:** this fork is distributed under the same Apache License 2.0 as the
original FlashVSR+ (see [LICENSE](LICENSE)). The original authors' copyright and
attribution notices are kept, and every original source file changed here starts
with a `Modified from the original FlashVSR+` comment. This is an unofficial
fork, not affiliated with or endorsed by the FlashVSR+ authors.

## Third-Party Integrations

We appreciate the community's efforts to extend and optimize FlashVSR+:

- **[fal.ai](https://fal.ai/models/openimaginglab/flashvsr-plus)** — Online inference API.
- **[FlashVSR+ ComfyUI](https://huggingface.co/t8star/Flashvsr-Plus-Comfy)** — Community ComfyUI integration.
- **[FlashVSRPlusTiledUpscaleVideo](https://comfy.icu/node/FlashVSRPlusTiledUpscaleVideo)** — ComfyUI video upscaling node.
- **[RTX 5090 Performance Optimization](https://github.com/OpenImagingLab/FlashVSR_Plus/pull/3)** — Community-contributed inference optimizations by [5andr0](https://github.com/5andr0), reducing CPU transfers and improving buffer management.

**Disclaimer:** These community contributions have not been officially tested or verified by our team. We sincerely thank all contributors for their valuable work!

## Requirements

- Linux
- NVIDIA GPU with CUDA
- Conda/Miniconda or Python `venv`
- Python 3.10
- Input height and width must both be divisible by 128

The released inference pipeline is CUDA-only and does not support CPU inference.

> **This fork** is also used on **Windows 11** (Python 3.14, PyTorch 2.15 with
> CUDA 13.2, `triton-windows`). With `--tile` / `--full-frame` the output size
> only needs to be a multiple of 8, and the input can be any size. See
> [Optional packages](#3-optional-packages-this-fork).

## Installation

### 1. Create the environment

#### Option A: Conda (recommended)

```bash
conda create -n flashvsr_plus python=3.10 -y
conda activate flashvsr_plus

pip install -r requirements.txt
pip install -e . --no-deps
```

The editable installation exposes the `flashvsr_plus` Python package and keeps
the `python -m inference.run_stream` command available.

`--no-deps` is intentional. It prevents the package installation from modifying an existing PyTorch/CUDA environment.

#### Option B: Python `venv`

The project also works in a standard Python 3.10 virtual environment. It uses
the host NVIDIA driver/CUDA runtime.

```bash
python3.10 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

After either setup, activate the environment before installing an optional
attention backend or running inference.

### 2. Install an attention backend

FlashVSR+ supports two optimized sparse-attention backends:

1. **Block Sparse Attention (BSA)** from MIT Han Lab — recommended for NVIDIA data-center GPUs such as **A100, H100, and H200**, where the optimized CUDA operator is supported.
2. **FlashVSR Triton Attention** — our custom Triton implementation, compatible with a wide range of NVIDIA GPUs, including **RTX 4090, A100, H100, and H200**. It is particularly recommended for **RTX 4090** and other consumer GPUs where BSA may be unavailable.

PyTorch SDPA is also available as a fallback.

The automatic backend priority is:

```text
BSA → FlashVSR Triton → PyTorch SDPA
```

Only one optimized backend needs to be installed.

#### Option A: Block Sparse Attention (recommended)

Clone the official Block-Sparse-Attention repository:

```bash
cd operators
git clone https://github.com/mit-han-lab/Block-Sparse-Attention.git
```

Then follow the installation instructions in the official BSA repository to build and install the CUDA extension.

BSA requires a working CUDA compilation toolchain, including `nvcc`.

After installation, FlashVSR+ will automatically use BSA when it is available and compatible with the current GPU.

#### Option B: FlashVSR Triton Attention

Our Triton backend depends on FlashAttention utilities. Install FlashAttention first:

```bash
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

Then install the FlashVSR Triton operator:

```bash
pip install -e operators/flashvsr_attn --no-build-isolation --no-deps
```

Unlike BSA, the Triton backend does not compile a custom CUDA extension with `nvcc`.

If neither optimized backend is available, FlashVSR+ falls back to PyTorch SDPA.

To explicitly force SDPA:

```bash
python -m inference.run_stream ... --hardware-profile generic
```

You can also explicitly select an attention backend using `--attn-kernel`. If the requested backend is unavailable, inference will fail early instead of silently switching implementations.

### 3. Optional packages (this fork)

`requirements.txt` also lists the packages used by this fork's additions. All
of them are optional for plain inference:

| Package | Used for |
|---|---|
| `triton-windows` (Windows only) | Fused Triton kernels (`--fast-norm`, RoPE / modulation / residual kernels, `triton_block_sparse`, `sage_block_sparse`). Linux PyTorch wheels already include Triton. |
| `comfy-kitchen` | `--dit-quant int8`, the fused activation quantizer of `--dit-quant fp8`, and `--attn-kernel sol_attn`. |
| `psutil` | Peak RAM and installed RAM in the run summary. |
| `PySide6-Essentials` | The [Batch GUI](#batch-gui). |
| `python-dotenv` | Reading the [`.env` file](#environment-file-env). |
| `tensorrt-cu13` (or `-cu12`), `onnx`, `onnxscript` | `--decoder-tensorrt` only. Not listed as a requirement (large, and tied to the CUDA major version of your PyTorch build). |

### 4. uv (this fork, Windows)

On Windows with Python 3.14 and a CUDA 13 driver, [uv](https://docs.astral.sh/uv/)
can build the whole environment, including the optional packages above and the
attention backends, from the lock file `uv.lock`:

```bash
uv sync
```

This creates `.venv` in the repository root (the [Batch GUI](#batch-gui)
shortcut uses it as before) and installs:

- PyTorch `+cu132` from the PyTorch package index.
- The project itself (`flashvsr-plus`) and `operators/flashvsr_attn`, both
  editable.
- Prebuilt Windows wheels of `flash-attn` and `block-sparse-attn` from a
  third-party Hugging Face repository.
- Every dependency group in `pyproject.toml`: `runtime`, `gui`, `kernels`,
  `tensorrt` and `attn`.

Leave out a group with `--no-group`, e.g. `uv sync --no-group tensorrt`. The
groups are not package dependencies, so `pip install -e .` still installs
nothing, and `requirements.txt` stays available for pip.

- `uv sync` removes packages from `.venv` that are not in the lock file.
- After changing a group, run `uv lock`.
- `uv lock --upgrade` moves everything to newer versions.
- `uv run python -m gui` runs a command in the environment without activating
  it.

## Model Files

Download the Turbo and Base model weights from
[ruchangyao/FlashVSR_plus on Hugging Face](https://huggingface.co/ruchangyao/FlashVSR_plus/tree/main).

For the `v1` preset, download the weights separately from
[JunhaoZhuang/FlashVSR-v1.1 on Hugging Face](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1).
Place `dit.safetensors` and `lq_proj_in.safetensors` in `ckpts/v1/`.

After downloading, arrange the files under the repository root as shown below.
Keep the Turbo, Base, and V1 checkpoints in their respective directories; all
presets share `TCDecoder.ckpt`.

```text
ckpts/
├── turbo/
│   ├── dit.safetensors
│   └── lq_proj_in.safetensors
├── base/
│   ├── dit.safetensors
│   └── lq_proj_in.safetensors
├── v1/
│   ├── dit.safetensors
│   └── lq_proj_in.safetensors
├── TCDecoder.ckpt
└── Wan2.1_VAE.pth          # only required when using the VAE decoder

prompt_tensor/
└── posi_prompt.pth
```

The default streaming pipeline uses `TCDecoder.ckpt`.

`prompt_tensor/posi_prompt.pth` is included in this code repository. Keep it at
the path shown above when using the default presets.

`Wan2.1_VAE.pth` is only required when using the VAE decoder through the unified Python API or `inference.cli`.

## Command-Line Inference

Run from the repository root after installing dependencies and placing the
checkpoints under `ckpts/`.

### Turbo

```bash
python -m inference.run_stream \
    --input examples/case_0.mp4 \
    --mode turbo \
    --output outputs/case_0_turbo.mp4 \
    --height 2048 \
    --width 3840
```

### Base

```bash
python -m inference.run_stream \
    --input examples/case_1.mp4 \
    --mode base \
    --output outputs/case_1_base.mp4 \
    --height 1024 \
    --width 1920
```

### V1

V1 uses the same inference configuration as Base and loads weights from
`ckpts/v1/`.

```bash
python -m inference.run_stream \
    --input examples/case_1.mp4 \
    --mode v1 \
    --output outputs/case_1_v1.mp4 \
    --height 1024 \
    --width 1920
```

### Incremental input and decoding

```bash
python -m inference.run_stream \
    --input examples/case_2.mp4 \
    --mode turbo \
    --output outputs/case_2_turbo.mp4 \
    --height 2176 \
    --width 3840 \
    --decode-every 28
```

`--decode-every` takes a positive multiple of 4. Smaller values reduce the number of frames held for each decoding segment. Without this option, the default `auto` mode loads the full input video before inference.

Both `height` and `width` must be divisible by 128.

The CLI center-crops and resizes the input, then writes an H.264 MP4. It keeps the input FPS and audio stream when present. Incomplete temporal groups are padded internally and cropped back to the original frame count.

> **This fork:** the output is HEVC 10-bit by default (see [Output encoding](#output-encoding)),
> the crop honours the input's sample aspect ratio, and with `--tile` /
> `--full-frame` the output size only needs to be a multiple of 8. `--output`,
> `--height` and `--width` can be omitted (see [Output path and size](#output-path-and-size)).

### Temporal compression

`--temporal-compression` controls the effective number of input frames per VAE latent frame: `4` (default), `2`, or `1`. For videos with large motion, use `2` or `1` to better preserve motion details, at the cost of increased inference time. We recommend `4` for most videos, and `2` or `1` for large-motion videos.

## CLI Options

| Option | Default | Description |
|---|---:|---|
| `--mode {turbo,base,v1}` | `turbo` | Select the model preset. |
| `--input PATH` | required | Input video path. |
| `--output PATH` | required | Output MP4 path. |
| `--height N` | required | Output height. Must be divisible by 128. |
| `--width N` | required | Output width. Must be divisible by 128. |
| `--max-frames N` | all | Maximum number of decoded input frames. |
| `--cache-offload-mode {auto,never,always}` | `auto` | KV-cache residency policy. |
| `--decode-every N` | `auto` | Read and decode in segments. N must be a positive multiple of 4; `auto` loads the full input. |
| `--temporal-compression {1,2,4}` | `4` | Input frames per latent frame. Use `2` or `1` for large motion, with higher inference cost. |
| `--cf` | off | Enable low-frequency color correction. |

For all available options, run `python -m inference.run_stream --help`.

> **This fork** adds many options and changes a few of the defaults above
> (`--output`, `--height` / `--width` and `--video-preset`); see
> [Options added or changed](#options-added-or-changed).

<details>
<summary>Advanced options</summary>

| Option | Default | Description |
|---|---:|---|
| `--seed N` | `1` | Latent initialization seed. |
| `--device DEVICE` | `cuda:0` | CUDA device used for inference. |
| `--ckpt-dir PATH` | preset path | Override the checkpoint directory for the selected model. |
| `--hardware-profile {auto,generic}` | `auto` | `auto` enables optimized kernels; `generic` forces PyTorch SDPA. |
| `--attn-kernel NAME` | `auto` | Stream attention backend: `auto`, `sdpa`, `block_sparse`, or `triton_block_sparse`. FlashAttention 2/3 cannot represent the required causal/sparse block masks. |
| `--tiny-decoder-mode {auto,serial,parallel}` | `auto` | TinyDecoder execution strategy. Serial mode uses less workspace memory. |
| `--serial-tiny-decoder` | off | Shorthand for serial TinyDecoder execution. |
| `--tiny-decoder-channels-last/--no-tiny-decoder-channels-last` | on | Use channels-last BF16 convolution storage. |
| `--color-correction/--no-color-correction` | off | Enable or disable low-frequency color correction; `--cf` enables it. |
| `--color-correction-levels N` | `5` | Wavelet color-correction levels. |
| `--color-correction-chunk-size N` | `16` | Frames processed per color-correction chunk. |
| `--offload-original-cache` | off | Offload selected original-attention KV caches to host memory. |
| `--temporal-merge {gaussian,first}` | `gaussian` | Strategy for merging repeated frames at temporal compression 1 or 2. |
| `--temporal-gaussian-sigma N` | `1.0` | Gaussian sigma used for temporal merging. |
| `--video-preset NAME` | `veryfast` | x264 encoding preset, from `ultrafast` to `slow`. |

</details>

## Fork Additions

Measurements below are from an RTX 4070 Ti SUPER 16 GB, 64 GB RAM, 16-core
CPU, upscaling 1080p sources to 3840x2160. Run-to-run variation is about
±5%, so compare settings back to back.

### Quick start: 4K on a 16 GB GPU

```bash
# Default tiles (2x2 of 2048x1152), color correction
python -m inference.run_stream --input input.mp4 --height 2160 --tile --cf

# Fastest measured settings (about 1.6 fps from 1080p, the GUI's 4K: Performance preset): tile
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

# Whole frame, no tiling (no tile seams, about 7% slower than --tile)
python -m inference.run_stream --input input.mp4 --height 2160 --full-frame --cf
```

The output goes next to the input as `<input name>-flashvsrp.mp4` and the width
follows the input's display aspect ratio (3840 for 16:9).

### Full frame and tiles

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

| Tiles (height x width) | Count | fps | DiT | VRAM peak |
|---|---:|---:|---:|---:|
| 768 x 3840 | 3 | **0.863** (avg of 3) | 21.7 s | 7.58 GiB |
| 768 x 2048 | 6 | 0.849 | 22.1 s | 6.96 GiB |
| 1152 x 2048 (default) | 4 | 0.839 (avg of 3) | 22.8 s | 8.60 GiB |
| 1152 x 3840 | 2 | 0.837 | 23.4 s | 9.49 GiB |
| 1152 x 1408 | 6 | 0.824 | 23.0 s | 7.06 GiB |
| 640 x 3840 | 4 | 0.799 | 23.3 s | 6.95 GiB |

Three full-width tiles process the least area (2160 is not a multiple of 128,
so a single tile row is not possible). Seam visibility has not been compared.

### Input decoding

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
(0.65 vs 0.70 fps, 1080p 10-bit to 4K `--tile`). `auto` picks 16
for sources above 8 bits; the default is 8 (the original behavior). The startup report shows the source pixel format and chosen depth.

The total frame count is read exactly (the container's frame count, or a
packet count without decoding) so the progress bar and ETA are correct.

### Output path and size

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
  slight stretch. The console shows the processing size next to the output
  size.

### Output encoding

By default the output is encoded as HEVC Main 10 (BT.709, `hvc1` tag for `.mp4`/`.mov`).
For 10-bit output formats the frames are piped to ffmpeg as 16-bit RGB
(`rgb48le`), so gradations finer than 8 bits survive into the 10-bit encode;
8-bit formats (`--video-pix-fmt yuv420p`) use `rgb24`.
The default encoder is `hevc_nvenc`, which keeps CPU and RAM usage low and
needs about 2 GiB of VRAM at 4K (`av1_nvenc` about 2.2 GiB; with constant
quality, `-rc-lookahead` 8 to 60 gave the same size and PSNR, while 32 needs
about 0.45 GiB and 60 about 1 GiB more than the default 20):
`-preset p7 -tune uhq -rc vbr -cq 16 -b:v 0 -multipass fullres -spatial_aq 1 -temporal_aq 1 -aq-strength 8 -rc-lookahead 20 -b_ref_mode middle -bf 4 -maxrate 80M -bufsize 160M`.
Without an explicit `-maxrate`, `hevc_nvenc` capped a 4K encode near 21 Mbps
and ignored the CQ value (CQ 12 to 24 gave identical files, PSNR-Y 44.7 dB
on a FlashVSR+ output). The 80 Mbps ceiling lets CQ work below it: on the
same clip CQ 16 gives 81 Mbps (PSNR-Y 48.7 dB, about the same as without any
ceiling), CQ 20 49 Mbps (47.1 dB), CQ 24 30 Mbps (45.6 dB). Change it with
e.g. `--nvenc-options "-maxrate 40M -bufsize 80M"`. `h264_nvenc` and `av1_nvenc`
showed no such cap and get no ceiling.

Option spellings differ between ffmpeg builds (e.g. `-spatial_aq` vs
`-spatial-aq`), so the built-in NVENC options are matched against
`ffmpeg -h encoder=hevc_nvenc`; any the bundled ffmpeg lacks are skipped with a
warning. A one-second test encode runs before the model is loaded, so encoder
problems are reported immediately. The input's audio stream is copied as
before.

`--video-codec libx265` switches to CPU encoding (`--video-preset slow
--video-quality 16` plus
`aq-mode=3:aq-strength=0.8:psy-rd=2.0:psy-rdoq=1.0:sao=0:deblock=-1,-1:rc-lookahead=60:bframes=8`).
x265 at 4K can use several GB of RAM; lower it with e.g.
`--x265-params "rc-lookahead=20:bframes=4:frame-threads=3"`.

H.264 is available for players without HEVC support, 8-bit 4:2:0 by default:
`--video-codec h264_nvenc` (`-preset p7 -tune hq -cq 16` and the NVENC options
above, High profile) or `--video-codec libx264` (`--video-preset slow
--video-tune film --video-quality 16` plus `aq-mode=3:rc-lookahead=60:bframes=8`;
extra parameters with `--x264-params`). libx264 also writes 10-bit
(`--video-pix-fmt yuv420p10le`, High 10), which many hardware decoders cannot
play; 10-bit `h264_nvenc` needs an RTX 50 series GPU.

`--video-codec av1_nvenc` writes AV1 (Main profile, 10-bit 4:2:0 by default)
into `.mp4` with `-preset p7 -tune uhq -cq 20` and the NVENC options above;
it needs an RTX 40 series or newer GPU. AV1 CQ runs from 0 to 63: on a 4K
FlashVSR+ output, CQ 20 matched the quality of `hevc_nvenc` CQ 16 with its
bitrate unrestricted (PSNR-Y 48.6 against 48.7 dB) in a 14% smaller file.

`--video-codec libsvtav1` encodes AV1 on the CPU with SVT-AV1 (Main profile,
10-bit 4:2:0 by default) using `-preset 2 -crf 16` and
`-svtav1-params tune=0:enable-variance-boost=1` (visual-quality tune, more bits
for low-contrast areas); `--svtav1-params` appends to or overrides them, and
`--video-tune` picks `vq`, `psnr`, `ssim`, `ms-ssim` or `vmaf`. The ffmpeg
bundled with imageio-ffmpeg has no libsvtav1: point `IMAGEIO_FFMPEG_EXE` (in
`.env`, see below) to an ffmpeg built with it, such as a gyan.dev "full"
build; FlashVSR+ then uses that ffmpeg for reading the input too (the
output was bit-identical with ffmpeg 9.0.2 essentials and 9.1 full). Measured
at 4K on a 16-core / 32-thread CPU, preset 2 encodes about 3 fps on its own
(preset 3 4.7, preset 4 8 fps) with about 15 cores and 5-6.5 GiB of RAM, so it
keeps up with inference; SVT-AV1 holds a few dozen frames for its lookahead,
so the end of each job waits for them (about 23 s at preset 2, 15 s at preset
3). On one 4K clip, CRF 16 at preset 3 gave 55 Mbps at PSNR-Y 48.0 dB
(`av1_nvenc` CQ 20: 69 Mbps, 48.6 dB). SVT-AV1's own `Svt[info]` log lines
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
python -m inference.run_stream ... --video-quality 18 --nvenc-options "-bf 3"
python -m inference.run_stream ... --video-codec libx265 --x265-params "psy-rd=1.5"
python -m inference.run_stream ... --video-codec libx264 --video-quality 18
python -m inference.run_stream ... --video-codec ffv1 --video-pix-fmt yuv444p10le
```

### Speed and memory

The I/O is pipelined: the next input segment is decoded and resized on a
background thread (kept as uint8), blending, temporal merge, color correction
and quantization run on the GPU, and frames are piped to the encoder from
another thread. RoPE (fused with the attention window partitioning), the
adaptive-norm modulation and the gated residuals use Triton kernels that
reproduce PyTorch's rounding exactly, so outputs are bit-identical to the
unfused code. Measured 1080p to 4K: `--full-frame` about 0.70 fps, `--tile`
about 0.75 fps (the first tiled version ran at 0.48 fps). Host memory stays
constant over long videos.

Without tiling, a numeric `--decode-every` now works the same way: the input
segments are kept as uint8 (float16 for 16-bit input; float32 before), and
each decoded segment stays on the GPU, where color correction, downscaling and
quantization run 16 frames at a time, so only the integer frames reach the
host (before, the segment and every intermediate were float host tensors and
color correction ran on the CPU). The DiT that is moved off the GPU while a
segment decodes is parked in page-locked host copies made once, so later
segments skip the device-to-host copy (about 1.4 s to 0.2 s per segment).
Outputs are bit-identical for 8-bit input (16-bit input: PSNR 86 dB against
the float32 path). At 1080p with the `FHD: Performance` options and
`--decode-every 60`, a 1535-frame video went from about 1.5 fps with a 47 GiB
RAM peak to 5.1 fps with 25 GiB.

With tiles or `--full-frame`, the quantized frames of each chunk go to a
page-locked buffer on a side CUDA stream, and a worker thread hands them to
the encoder, so the device-to-host copy no longer blocks the next chunk. The
input chunks read ahead are kept as they are rather than copied once more,
and the LQ projection reads its window as a view. Outputs are bit-identical.
For 180 4K frames with the `4K: Performance` options, the main thread's input
and color/quantize time went from 7.7 s to 4.4 s (about +1% fps, within the
run-to-run spread), for about 1.6 GiB more RAM (two page-locked frame buffers
and the uncopied input chunks).

The `--cf` wavelet color correction also runs as Triton kernels (CUDA): each
level blurs the output and the reference in one memory-bound pass, and the
last level adds the subtraction, addition and clamp. The taps are summed in
the same order as the cuDNN depthwise convolution and the weights are powers
of two, so the result is bit-identical, about 3x faster (13 vs 41 ms for four
4K frames). The color reference is staged through a reused page-locked buffer
and converted on the GPU, and quantized frames are copied straight into one
array per chunk. The `color` stage went from 1.9 to 1.0 s per 45 frames
(about 2.5-3% faster overall, output unchanged).

The low-quality input windows (4K float16 for a 4K output) are uploaded to
the GPU through a reused page-locked buffer as well: the tile and sub-tile
crops used to be copied from pageable memory at about 2.7 GB/s while the GPU
waited. The buffered input is kept as a list of segments, so reading a chunk
no longer re-concatenates and re-copies the whole buffer. Together these
take about 3.5% off a 4K run (1.24 to 1.29 fps at 90 frames), with the same
output and about 0.35 GiB more peak RAM.

With `--tile` / `--full-frame` the input reader (ffmpeg plus the resize
threads) starts as soon as the model is built, so the first chunk's frames
are ready when inference begins instead of costing about 3 s of waiting.
It overlaps the rest of the setup, which takes a little longer while the
reader runs: per job about 3 s is saved without `--dit-quant int8` and about 1.5 s
with it.

The DiT is built on the meta device and takes the checkpoint tensors as its
parameters (`load_state_dict(assign=True)`), instead of randomly
initializing 1.7 B float32 weights on the CPU and copying the checkpoint
over them. Loading the model went from about 17 s to 4.6 s (with `--dit-quant int8`),
and the FHD peak RAM from 12.3 to 9.9 GiB; the weights and the output are
unchanged. If the checkpoints do not cover every parameter, the model is
built the regular way.

`--fast-norm` (off by default) fuses the DiT
RMSNorm into one Triton kernel (about 7% faster overall: 0.728 vs 0.678 fps,
1080p 10-bit to 4K `--tile`). Its float32 summation order differs from
PyTorch, so rare values differ by one BF16 ulp and the output is not
bit-identical (PSNR about 53 dB on raw frames, about 46 dB after the HEVC
encode, which turns the tiny differences into different coding decisions;
the gap stays constant over the video instead of accumulating).

`--decoder-fusion` (off by default) runs the
Tiny Decoder's conv + ReLU and conv + residual add + ReLU pairs as single fused
cuDNN calls, which removes the separate ReLU and add passes over the full-size
feature maps: the decoder is about 13% faster (15.4 s to 13.3 s for 45 frames,
0.864 to 0.897 fps overall with the fastest settings). The convolutions
themselves already run near the GPU's BF16 peak (about 78 TFLOPS). cuDNN picks
other algorithms for the fused calls and the residual is added before
rounding, so the output is not bit-identical, but it is slightly closer to an
FP32 decode than the unfused path (59.4 vs 58.9 dB).

`--decoder-dtype fp16` runs the Tiny Decoder in FP16 instead of the model's
BF16 (the default, as in the original). Its activations stay below 4, far from the FP16
limit, and the extra mantissa bits bring it much closer to an FP32 decode at
the same speed (PSNR 77.3 vs 59.3 dB, max error 1.8 vs 12.8 of 255, measured
on real decoder inputs).

`--lq-proj-dtype fp16` does the same for the LQ projection (the input-side
conv stack that conditions the DiT): FP16 instead of the model's BF16 (the
default, as in the original). Its activations peak around 64 on real frames,
and the LQ pixels are handed over in FP16 directly instead of being rounded
through BF16 first, so 16-bit input keeps its precision. The projection output
is much closer to FP32 (PSNR 91.7 vs 71.9 dB on real frames) at the same
speed; in the final video the gain is small because the BF16 DiT follows
(58.3 vs 57.8 dB against an FP32 projection).

`--lq-proj-dtype int8` keeps the projection in FP16 but runs its two
convolutions as INT8 GEMMs (`models/lq_int8.py`): Triton kernels quantize the
activations per tensor on every call (no calibration file) and write the
replicate-padded INT8 copy, an im2col copy feeds one cuBLASLt INT8 GEMM
(`torch._int_mm`, about 3x the FP16 convolution's throughput), and a Triton
epilogue dequantizes, adds the bias and applies the RMS norm and SiLU.
conv2's input has a few channels up to 30x above the rest, so its weights are
quantized on the first call with SmoothQuant scales taken from that call's
input (alpha 0.5; scales from different footage give the same result). The
projection takes 42 instead of 99 ms per latent frame of a 768x3840 tile, the
whole run is 7-8% faster (16:9 1.494 to 1.603 fps, 4:3 1.938 to 2.101 fps)
and the output is 48.5 dB PSNR against the FP16 projection (without the
smoothing 46.2 dB). The padded input, im2col and accumulator buffers (up to
about 1.2 GiB) are kept between calls: allocating them every time fragmented
PyTorch's cache until the TensorRT decoder's workspace no longer fit at FHD.

`--decoder-tensorrt` (off by default, needs the `tensorrt` package) runs the
decoder through a TensorRT FP16 engine. The engine covers one latent frame
(four output frames) with the decoder's temporal memories as inputs and
outputs, so it follows the serial decoder exactly; one engine per decoder
tile size is built on first use (about 30-40 s) and cached in
`ckpts/tensorrt/`. TensorRT uses FP16-accumulating convolutions: a decoder
segment takes 579 ms instead of 736 ms, but in a full 4K run the gain is
only about 1-2% (the decoder is a third of the time and other work
overlaps), VRAM peak rises by about 1.4 GiB (10.7 to 12.1 GiB) and the result
is less precise than the PyTorch FP16 path (65.5 vs 77.3 dB against FP32,
still above BF16). INT8 for all convolutions is about 2x faster than FP16
but only 32.5 dB against FP32 (the first convolution and the full-resolution
ones carry pixel detail that 8 bits cannot hold), and FP8 is not faster on
Ada.

`--decoder-int8` (off by default, with `--decoder-tensorrt`) runs only the
convolutions inside the decoder's MemBlocks (its three lower-resolution
levels, about 70% of its work) as INT8, with per-tensor activation and
per-channel weight scales; the head and the full-resolution layers stay
FP16. The activation ranges are calibrated once from real decoder inputs: the
first job without `ckpts/tensorrt/tcdecoder_int8_ranges_*.json` decodes with
the FP16 engine while recording them, and from the next job on INT8 engines
are built (about a minute per decoder tile size) and used. At 4K the decoder
stage drops from 21.4 to 15.9 s per 90 frames and the whole run is 8-9%
faster (16:9 1.353 to 1.478 fps, 4:3 1.777 to 1.913 fps); the output is
52.4 dB PSNR against the FP16 decoder (lowest frame 50.5 dB).

A TensorRT build that times its tactics serializes, besides the kernels, a
block of zeros about as large as the engine's activation memory (2.7 of the
2.75 GB of an INT8 engine, about 270 of 360 MB of an FP16 one), and the
deserialized engine keeps that block in VRAM (2.6 GiB for the INT8 768x2048
engine, so `--full-frame` ran out of memory). Engines are therefore built a
second time from the first build's timing cache: same tactics and speed, a
few seconds more, 55-92 MB files that load in well under a second and about
0.06 GiB of VRAM. Engine file names end in `_r2`; older cached engines are
rebuilt once and the old files can be deleted.

Whether the cached build drops the block varies from build to build: two
cached INT8 engines (1536x1152 and 1920x1152, used at FHD) still had it after
the second build (341 and 414 MB files, 0.35 and 0.41 GiB of VRAM). The
builder now keeps rebuilding from the timing cache, up to four times, while
the file still shrinks, and keeps the smallest result. If a file in
`ckpts/tensorrt/` is much larger than the others (about 52 MB for the INT8
engines), delete it and it is rebuilt.

`--dit-quant fp8` and `--dit-quant int8` (experimental, off) run the DiT's 240 large Linear
layers as quantized GEMMs and save about 1.2 GiB of VRAM. `--dit-quant int8` needs
`comfy-kitchen`: INT8 weights with per-channel scales, activations rotated
(ConvRot Hadamard) and quantized per row inside the GEMM call; the FFN's GELU
is folded into the second GEMM's quantizer. With comfy-kitchen installed,
`--dit-quant fp8` also uses its fused activation quantizer. 4K `--tile`, 45 frames,
back to back:

| Run | fps | DiT | PSNR-Y vs default |
|---|---:|---:|---:|
| default (bf16) | 0.713 | 32.0 s | — |
| `--dit-quant fp8` | 0.763 | 27.9 s | 45.7 dB |
| `--dit-quant int8` | 0.836 | 22.8 s | 46.9 dB |

With `--dit-quant int8`, Q, K and V share one GEMM: their INT8 weights are concatenated,
so the common input is rotated and quantized once instead of three times
(bit-identical; the DiT is about 2% faster). With `--dit-quant int8 --fast-norm`, the
LayerNorm and modulation in front of the self-attention, cross-attention and
FFN layers also run inside the activation quantizer, as one Triton kernel
that reads the token tensor and writes INT8 (LayerNorm + modulation +
quantization 1.38 ms to 0.37 ms for 46080 tokens). The rotation is exact on
the BF16 input, where comfy-kitchen rounds on the way, so the output changes
slightly but moves closer to BF16 Linear layers (PSNR-Y 53.74 against 53.59
dB). 4K: Performance settings, 45 frames, AV1 NVENC, two rounds:

| Input (tiles) | neither | Q/K/V fused | both |
|---|---:|---:|---:|
| 1080p 16:9 (3 x 3840x768) | 1.084 / 1.083 fps, DiT 15.0 / 14.4 s | 1.094 / 1.093, 14.5 / 14.3 s | 1.105 / 1.106, 13.7 / 13.3 s |
| SD 4:3 (3 x 1024x2176) | 1.426 / 1.445 fps, DiT 10.6 / 10.6 s | 1.437 / 1.436, 10.4 / 10.5 s | 1.452 / 1.459, 10.0 / 10.0 s |

The same two options also quantize the input of the FFN's second Linear
(GELU(tanh) of the first one's output) in one Triton kernel with the exact
rotation: 2.8 instead of 3.9 ms per call for a 4K tile, and 99.4% instead of
90.6% of the INT8 values match a float64 reference (PSNR against the
4K: Quality output 48.57 vs 48.56 dB). The fps does not change on the test
machine, whose GPU runs at its power limit (see below).

With the same two options, the cross-attention's residual add runs inside the
FFN input's LayerNorm + quantizer kernel, which writes the sum for the
residual path and reads it back from L2 instead of a separate addition pass
(the same float32 sum and rounding as the eager add, bit-identical).

`--kv-prefetch` copies the next layer's KV cache to the GPU while the current
layer computes (numerically identical). It needs about 1 GiB more VRAM, which
made it slower in an earlier 4K measurement without INT8 (0.587 against 0.677
fps); with `--tile-height 768 --tile-width 3840 --dit-quant int8` there is room for it
and it is about 3% faster (0.85-0.88 against 0.84 fps).

`--kv-resident-layers N` keeps the KV caches of the first N DiT layers on the
GPU for every tile instead of host RAM: per layer about 0.18 GiB of VRAM per
tile instead of the same amount of page-locked RAM (numerically identical).
It is a RAM saver, not a speed-up: with `--kv-prefetch` the copies are
already hidden. With three 768x3840 tiles and `--kv-prefetch`, N=4 lowers
peak RAM from 26.6 to 24.2 GiB (VRAM peak 10.7 GiB); N=10 runs out of VRAM.

`--attn-kernel sol_attn` (experimental) replaces the stream block-sparse
attention with comfy-kitchen's Sol-Attn, which routes key blocks itself
instead of using FlashVSR's learned mask. It was not faster end to end
(0.680 against 0.678 fps; attention is only ~9 s of the DiT time and the
KV cache makes the key sequence longer) and changes the output (PSNR-Y about
40 dB). Tuning: `FLASHVSR_SOL_TAU`, `FLASHVSR_SOL_TOPK` (a fraction or
`match`), `FLASHVSR_SOL_TAIL` (see `models/attention_backends/sol.py`).

`--attn-kernel sage_block_sparse` (off by default) runs the stream attention
through a Triton kernel in the style of SageAttention: the same learned block
mask as `block_sparse`, but QK^T as an INT8 matrix multiply (per-block scales,
K smoothed by its mean) and P·V in FP16 with FP16 accumulation. It needs only
Triton. On an RTX 4070 Ti Super the attention takes 42% less time on the 5
sparse layers and 39% less on the 25 sliding layers; with the 4K: Performance
settings the DiT time drops by about 12% (0.910 → 0.979 fps), at FHD the run
is about 2-3% faster. The output changes slightly (PSNR about 50 dB against
`block_sparse`, less than `--dit-quant int8`). The official SageAttention cannot take a
block mask, and SpargeAttn's block-sparse kernel would need a source build on
Windows.

In the stream attention the current K/V blocks are written by RoPE and the
window partition straight behind the cached blocks (no concatenation copy),
and `sage_block_sparse` stores its output in token order, ready for the output
projection (no reverse window permute and head transpose). Bit-identical; with
the 4K: Performance settings the DiT time drops by about 4% (1.625 → 1.665 fps
for 180 frames).

Without `--fast-norm`, the DiT's Q/K RMSNorm keeps the exact eager result but
runs its element-wise steps as two Triton passes (squares, then the two
rounding steps of the scaling); only the mean and rsqrt stay PyTorch ops, so
the reduction order is unchanged and the output is bit-identical. One call
on a full 4K frame takes 4.6 instead of 11.9 ms; with the 4K: Balanced
settings 1.192 → 1.250 fps for 180 frames (DiT 86.7 → 79.7 s), with
FHD: Quality 3.08 → 3.19 fps for 300 frames.

RoPE keeps the original float64 rotation, but for BF16 Q/K the Triton kernel
evaluates it without float64 (slow on GeForce GPUs): cos and sin are split
into two float32 parts, the products are made exact with FMA and the sums
with TwoSum, which carries about 44 significant bits before the float32 and
BF16 roundings. Against the float64 kernel, 3.7e9 random elements at four
scales gave no bit difference, and the 4K: Performance, 4K: Quality and
FHD: Quality outputs are bit-identical. One call on a 4K tile takes 0.83
instead of 1.90 ms. Together with the residual add above: 4K: Performance
1.983 → 2.004-2.010 fps (DiT 23.6 → 23.0 s), 4K: Balanced 1.448-1.450 →
1.462-1.463 fps (DiT 35.6 → 35.2 s), 90 frames, `--benchmark`, two rounds.

Tried without benefit: decoding a 3840x768 tile without decoder sub-tiles,
`--tiny-decoder-mode parallel` at 4K (out of memory), asynchronous KV copies
without prefetch, `cudnn.benchmark`, fusing each DiT LayerNorm with the
residual add before it and the modulation after it in Triton (about 0.5%
faster, output changed by about 50 dB PSNR), moving the Tiny Decoder's
temporal memory (0.5 GiB per 2048x768 sub-tile, each way every chunk) on a
side CUDA stream (the copies then compete with the DiT's KV transfers and the
DiT slowed down by more than the decoder gained) and tuning the float64 RoPE
kernel.

Also tried without benefit (2026-12-10): TensorRT builder optimization level 5
and full tiling optimization for the decoder engine (same speed); the INT8
LQ projection convolutions as an implicit GEMM in Triton without the im2col
copy (slower: the copy saves 1-3 ms per call, but the GEMM is 2-4 ms slower
than cuBLAS); NVIDIA flashdreams' Triton block-sparse attention instead of
`block_sparse_attn` (about 1.9 times slower on an RTX 4070 Ti Super); and
W4A4 (INT4 weights and activations) for the DiT Linear layers: a hand-written
INT4 tensor-core GEMM was 1.4-1.5 times as fast as cuBLAS INT8, but even with
rotation, 64-element groups and a rank-32 low-rank branch the output was 37.9
dB PSNR against BF16 Linear layers (INT8 with rotation: 53.4 dB).

With the power limit set below the card's default (228 of 285 W on the test
machine), the GPU runs at that limit for most of the 4K inference (86 of 107 s
for 180 frames). Shorter kernels then often do not raise the fps, while less
memory traffic does.

The stream DiT keeps its residual tensor row-major (`patchify` returns a
channels-first view; copying it once lets the fused element-wise kernels
apply and saves a hidden copy before every Linear). The output is
bit-identical and the DiT time drops by about 10% (4K: Performance settings,
1.016-1.019 → 1.052 fps).

### Console report and progress

`inference.run_stream` prints a sectioned report: **Setup** (GPU, kernels,
model load time), **Job** (input format and color interpretation, exact frame
count, output size and path, encoder, warnings), **Inference** (a progress bar
with frames, fps, elapsed time and ETA, redrawn in place on a terminal and one
line per chunk otherwise) and **Done** (start / end time, total and inference
time, fps, output file size, peak VRAM and RAM against the installed amounts,
and a per-stage timing chart). Colors are used on terminals only; set
`NO_COLOR` to disable them.

Without `--tile` / `--full-frame` the progress counts the frames through the
DiT, reported at most every 10 seconds (chunks take about 3 s at FHD): decoded frames only appear once per `--decode-every`
segment (or at the very end with `auto`), so the bar can reach the total while
the last segment is still being decoded.

`--progress-json` additionally prints `@@progress {json}` lines (`start`,
`chunk`, `done` events) for front ends such as the [Batch GUI](#batch-gui).

### Environment file (`.env`)

Machine-specific environment variables such as `TEMP` go in a `.env` file in
the repository root, one `KEY=VALUE` per line (`.env` is git-ignored):

```text
TEMP=D:\Temp
TMP=%TEMP%
```

`inference.run_stream`, `inference.cli` and the GUI load it with python-dotenv
when they start (the GUI's jobs inherit the variables). Values in `.env`
override the environment (Windows always sets `TEMP` and `TMP`), and `${VAR}` /
`%VAR%` are expanded in file order. Importing the
`inference` package does not read it, so host applications are unaffected.

The video is first encoded without audio to a temporary file
(`.<output name>.<random><ext>`), and the source audio is then muxed into the
output. That file goes next to the output unless `FLASHVSR_TEMP_VIDEO_DIR`
names another folder (created when missing), for example:

```text
FLASHVSR_TEMP_VIDEO_DIR=D:\Temp\flashvsr
```

`IMAGEIO_FFMPEG_EXE` (an imageio-ffmpeg setting) selects the ffmpeg used for
reading and writing, e.g. one with libsvtav1 for `--video-codec libsvtav1`:

```text
IMAGEIO_FFMPEG_EXE=C:\Enc\FFmpeg\bin\ffmpeg.exe
```

`run_stream` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless
it is already set (in the environment or `.env`). Without it, PyTorch's cache
fragments between the DiT and the TensorRT decoder's multi-GiB workspace: at
4K the reserved VRAM was 14.7 GiB for an 11.1 GiB peak (11.6 GiB with it),
close enough to 16 GB for Windows to start moving memory to the shared GPU
memory. Speed and output are unchanged. Set the variable to an empty value to
use PyTorch's default.

### Options added or changed

These rows supersede the corresponding rows of [CLI Options](#cli-options).

| Option | Default | Description |
|---|---:|---|
| `--output PATH` | none | Output file path; takes precedence over the two options below. |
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
| `--kv-cache-blocks N` | `3` | Temporal KV cache length of the 5 sparse (original) layers; `1` saves about 3 GiB RAM at 4K, changes the output (experimental). |
| `--sparse-topk-ratio R` | `2.5` | Top-k budget of the sparse layers; smaller changes the output, about 2% faster at best (experimental). |
| `--sliding-local-range N` | `3` | Spatial range of the 25 sliding (turbo) layers; `2` visibly changes the output and is not faster (experimental). |
| `--input-depth {8,16,auto}` | `8` | Decode the input as 8-bit or 16-bit RGB (`auto`: 16 for 10/12-bit sources). |
| `--fast-norm/--no-fast-norm` | off | Fused Triton RMSNorm in the DiT (faster, not bit-identical); with `--dit-quant int8` also LayerNorm + modulation fused into the INT8 activation quantizer. |
| `--decoder-fusion/--no-decoder-fusion` | off | Fused cuDNN conv + ReLU / conv + add + ReLU in the Tiny Decoder (about 13% faster decoding, not bit-identical). |
| `--decoder-dtype {fp16,bf16}` | `bf16` | Tiny Decoder precision (`bf16`: the model dtype, as in the original). FP16 is as fast and much closer to FP32; `--decoder-tensorrt` always uses FP16. |
| `--lq-proj-dtype {fp16,bf16,int8}` | `bf16` | LQ projection precision (`bf16`: the model dtype, as in the original). FP16 is as fast and closer to FP32, and takes the input pixels without BF16 rounding. `int8`: FP16 with the two convolutions as INT8 GEMMs (7-8% faster overall, 48.5 dB against FP16; needs Triton). |
| `--decoder-tensorrt/--no-decoder-tensorrt` | off | Run the Tiny Decoder through a cached TensorRT FP16 engine (needs `tensorrt`; see [Speed and memory](#speed-and-memory)). |
| `--decoder-int8/--no-decoder-int8` | off | With `--decoder-tensorrt`: run the decoder's MemBlock convolutions as INT8 (8-9% faster overall, 52 dB against FP16). The first job calibrates and stays FP16. |
| `--dit-quant {none,fp8,int8}` | `none` | Experimental quantized Linear layers in the DiT, both with less VRAM and lower quality: `int8` (comfy-kitchen INT8, about 17% faster) or `fp8` (about 7% faster). |
| `--attn-kernel NAME` | `auto` | Adds `sage_block_sparse` (INT8 QK / FP16 PV Triton kernel with the learned mask, faster, not bit-identical) and `sol_attn` (experimental, comfy-kitchen) to the backends listed above. |
| `--video-codec NAME` | `hevc_nvenc` | `hevc_nvenc` / `libx265` (HEVC), `h264_nvenc` / `libx264` (H.264), `av1_nvenc` (AV1, RTX 40 and newer), `libsvtav1` (AV1 on the CPU, needs an ffmpeg with libsvtav1), `ffv1` (lossless, `.mkv`). |
| `--video-preset NAME` | `p7` / `slow` / `2` | `p1`-`p7` for NVENC, `ultrafast`-`placebo` for x264 / x265, `0` (slowest)-`13` for libsvtav1. |
| `--video-quality N` | `16` / `20` | CQ for NVENC (0-51; `av1_nvenc` 0-63, default 20), CRF for x264 / x265, integer CRF 0-63 for libsvtav1 (default 16); lower is higher quality and larger. |
| `--video-tune NAME` | `uhq` / `hq` / `film` / `none` | NVENC: `hq`, `uhq` (HEVC / AV1 only), `ll`, `ull`, `lossless`; x264: `film`, `grain`, `animation`, ...; x265: `grain`, `psnr`, `ssim`, ...; libsvtav1: `vq` (default), `psnr`, `ssim`, `ms-ssim`, `vmaf`. |
| `--video-pix-fmt NAME` | per codec | `yuv420p10le` for HEVC / AV1 / FFV1, `yuv420p` for H.264. 10-bit is mapped to `p010le` for NVENC; x264 / x265 / FFV1 also take `yuv422p10le` / `yuv444p10le`, H.264 and FFV1 `yuv444p`. |
| `--video-threads N` | `32` / `0` | x265 thread pool size (`pools`) and x264 threads (`32`, sized for a 16-core / 32-thread CPU); FFV1 threads (`0`: chosen by ffmpeg). `0` means automatic except for x265. |
| `--x265-params STR` | empty | Extra `key=value:key=value` x265 parameters; they override the built-in tuning. |
| `--x264-params STR` | empty | Extra `key=value:key=value` x264 parameters; they override the built-in tuning. |
| `--svtav1-params STR` | empty | Extra `key=value:key=value` SVT-AV1 parameters (e.g. `film-grain=8`, `lp=4`); they override the built-in tune and tuning. libsvtav1 does not take `--video-threads`. |
| `--nvenc-options STR` | empty | Extra raw ffmpeg options for `hevc_nvenc` / `h264_nvenc` / `av1_nvenc`, e.g. `"-bf 3 -rc-lookahead 48"`; they override the built-in options. |
| `--progress-json` | off | Also print machine-readable `@@progress {json}` lines (`start`, `chunk`, `done`). |

## Batch GUI

`gui/` is a PySide6 front end that queues videos and runs `inference.run_stream` for each one in a
separate process (so every job starts with empty VRAM / RAM). It needs `PySide6-Essentials` and is
started from the repository root inside the venv:

```bash
python -m gui
```

On Windows, double-click `make-shortcut.bat` once: it creates a `FlashVSR+` shortcut in the repository
folder (and, if you answer `y` to its questions, on the desktop and in the Start menu) that starts the GUI with the venv's `pythonw` and no console window (jobs run hidden as well;
the GUI sets up the venv's `PATH` itself). They carry the GUI's taskbar ID, so a shortcut pinned to the
taskbar and the running window share one button. Run it again after moving the folder or recreating the
venv. Uncaught GUI errors are written to `gui/state/gui-error.log`.

- On Windows the toolbar sits in the title bar, with a Preferences button (gear) next to the minimize button (resizing, moving, Aero Snap, the Windows 11 snap layouts on the maximize button and the window shadow still come from Windows); set `FLASHVSR_GUI_NATIVE_FRAME=1` (e.g. in `.env`) for the normal title bar instead (Preferences is then the last toolbar button).
- Preferences: the GUI language, the accent color (selection and progress bars; the system's by default) and the processing / encoding presets that newly added videos start with.
- The window and taskbar icon is `gui/assets/icon.svg` (a lightning bolt on a tile); `python -m gui.assets.make_icon` renders it to `icon.png` / `icon.ico`.
- Left: the job list (drag & drop files or folders). Right: settings, the selected job's log (every run of the job in full, each under a separator with its start time) and input info. Bottom: the overall log.
- Every job keeps its own settings, covering every CLI option. With several jobs selected, a field shows `(mixed)` when they differ; changing a field writes only that option to all selected jobs, and a preset can be applied to all of them at once. Labels marked ● differ from the job's preset.
- The settings tab has two sub-tabs, Processing and Encoding, each with its own preset row above its options (choosing a preset applies it to the selected jobs at once, after a confirmation if that would discard edited values); a sub-tab title shows ● when one of its options differs from the preset.
- Presets come in two independent kinds: processing presets (every option except the encoder's) and encoding presets (the encoder options only). Each job records one of each; applying one overwrites only its own options. Your own presets are stored as differences from the CLI defaults.
- Built-in processing presets (without the `tensorrt` package the decoder runs in PyTorch):
  - `4K: Quality`: `--height 2160 --full-frame` (the whole frame in one piece; VRAM is tight without INT8 layers, but 307 frames completed at 0.870 fps), plus the options that do not degrade the output: `--cf --decoder-fusion --decoder-dtype fp16 --lq-proj-dtype fp16 --input-depth auto`.
  - `4K: Balanced` (the default): the `4K: Quality` options (`--full-frame`: more coherent, about 8% slower than tiles; no `--kv-prefetch`, which can run out of VRAM there), plus `--dit-quant int8 --decoder-tensorrt --decoder-int8 --attn-kernel sage_block_sparse` (the `4K: Performance` options that cost the least accuracy for their speed).
  - `4K: Performance` (fastest measured): `--height 2160 --tile --tile-auto` (768x3840 tiles for 16:9) with `--kv-prefetch`, the options that do not degrade the output, plus `--fast-norm --dit-quant int8 --decoder-tensorrt --decoder-int8 --lq-proj-dtype int8 --attn-kernel sage_block_sparse --kv-cache-blocks 1`.
  - `FHD: Quality` / `FHD: Balanced` / `FHD: Performance`: the same options at `--height 1080`. Quality runs without tiling (processed at 1152 and downscaled) with `--decode-every 60` (without it the whole input is loaded into RAM); Balanced adds `--full-frame` and Performance `--tile` (one default tile covers 1080p, so both take the whole frame padded to 1152 in one piece, keep the KV cache in pinned RAM and need no `--decode-every`).
- Built-in encoding presets, each codec at its defaults: `AV1 NVENC` (the default), `AV1 SVT`, `HEVC NVENC`, `HEVC x265`, `H.264 NVENC`, `H.264 x264`, `FFV1`. Changing the codec in the GUI resets preset, quality, tune and pixel format to the new codec's defaults.
- Stopping a job ends the inference process together with its encoder.
- The queue, presets (`presets.json`, `encode_presets.json`) and window layout are saved in `gui/state/` (git-ignored); `FLASHVSR_GUI_STATE` overrides the folder.
- One GUI runs per state folder: starting it again brings the running window to the front instead (a GUI with another `FLASHVSR_GUI_STATE` runs alongside). `FLASHVSR_GUI_MULTI_INSTANCE=1` turns the check off.
- Hovering over an option's label or field shows its CLI option, what it does and, in the same order for every option, how it changes the output quality, speed, VRAM and RAM against the default (measured values where there are any, on an RTX 4070 Ti Super 16 GB), then what it needs.
- The GUI is written in English and can be translated: `gui/translations/<code>.json` maps each English text to its translation (`"_language"` holds the language's own name; `ja.json`, Japanese, is included). Pick the language in Preferences; it applies from the next start (Qt's own buttons such as Yes / Cancel follow it too).
- `python -m gui.check_options` checks that the GUI option table matches the CLI parser and that every translation covers every GUI text (`python -m gui.translation_check --missing <code>` prints the missing entries as JSON).

## Attention Backend Examples

Force BSA:

```bash
python -m inference.run_stream ... \
    --attn-kernel block_sparse
```

Force the FlashVSR Triton backend:

```bash
python -m inference.run_stream ... \
    --attn-kernel triton_block_sparse
```

Force the portable PyTorch SDPA implementation:

```bash
python -m inference.run_stream ... \
    --hardware-profile generic
```

Try comfy-kitchen's Sol-Attn instead of the learned sparse mask (this fork,
experimental, see [Speed and memory](#speed-and-memory)):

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

## Python API

Run this example from the repository root with the model files in place.

```python
from pathlib import Path

from inference import InferenceRequest, build_inference_pipeline
from inference.presets import model_paths_for_mode, stream_config_for_mode

config = stream_config_for_mode("turbo", device="cuda:0")
paths = model_paths_for_mode(Path.cwd(), "turbo")
pipeline = build_inference_pipeline(config, paths)

result = pipeline.infer(
    InferenceRequest(
        input_path="input.mp4",
        output_path="outputs/restored.mp4",
        height=384,
        width=768,
    )
)
```

The same public API is also exposed through the stable package namespace:

```python
from flashvsr_plus import InferenceRequest, build_inference_pipeline
```

Tensor inputs must have one of the following shapes:

```text
[1, 3, F, H, W]
[1, F, 3, H, W]
```

Input values should use the model's `[-1, 1]` range.

The context tensor can either be supplied for each request or loaded from the model bundle.

## Repository Layout

```text
inference/       CLI, inference pipeline, preprocessing, and decoding
models/          DiT, attention, conditioning, and VAE implementations
model_io/        checkpoint loading and key normalization
operators/       optional attention operators
prompt_tensor/   released context tensor
ckpts/           local model weights
gui/             PySide6 batch GUI (this fork; runs inference.run_stream as a subprocess)
make-shortcut.bat creates a Windows shortcut that starts the GUI without a console window (this fork)
```

## Citation

```bibtex
@misc{yao2026flashvsrefficientvideosuperresolution,
      title={FlashVSR+: Efficient Video Super-Resolution via Hybrid Attention and Reward-Yield Distribution Matching}, 
      author={Ruchang Yao and Shi Guo and Junhao Zhuang and Mingde Yao and Xin Cai and Jiahao Zhan and Bin Fu and Xinyuan Chen and Yu Qiao and Tianfan Xue},
      year={2026},
      eprint={2610.17552},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2610.17552}, 
}

@article{zhuang2025flashvsr,
  title={FlashVSR: Towards Real-Time Diffusion-Based Streaming Video Super-Resolution},
  author={Zhuang, Junhao and Guo, Shi and Cai, Xin and Li, Xiaohui and Liu, Yihao and Yuan, Chun and Xue, Tianfan},
  journal={arXiv preprint arXiv:2510.12747},
  year={2025}
}
```

## Star History

<a href="https://www.star-history.com/?repos=OpenImagingLab%2FFlashVSR_Plus&type=date&legend=top-left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=OpenImagingLab/FlashVSR_Plus&type=date&theme=dark&legend=top-left" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=OpenImagingLab/FlashVSR_Plus&type=date&legend=top-left" />
    <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=OpenImagingLab/FlashVSR_Plus&type=date&legend=top-left" />
  </picture>
</a>
