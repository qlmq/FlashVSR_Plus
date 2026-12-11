<div align="center">

<h1>⚡ FlashVSR+ — 4K on a 16 GB GPU</h1>

<p>An unofficial fork of
<a href="https://github.com/OpenImagingLab/FlashVSR_Plus">FlashVSR+</a>
for upscaling DVD to HD video to 4K on a consumer GPU, with a batch GUI.</p>

<p>
  <a href="docs/installation.md">Installation</a> ·
  <a href="docs/usage.md">Command line</a> ·
  <a href="docs/gui.md">Batch GUI</a> ·
  <a href="docs/performance.md">Speed and memory</a> ·
  <a href="docs/README_ORIGINAL.md">Original README</a>
</p>

</div>

## Overview

[FlashVSR+](https://flashvsr.tech) ([paper](https://arxiv.org/abs/2610.17552),
[models](https://huggingface.co/ruchangyao/FlashVSR_plus)) by Ruchang Yao,
Shi Guo, Tianfan Xue et al. is a one-step diffusion model for video
super-resolution. The original release needs a 24 GB GPU for untiled 4K. This
fork runs it on a 16 GB GPU and adds:

- **4K on 16 GB:** `--tile` (overlapping tiles blended in memory) or
  `--full-frame` (the whole frame, KV caches parked in host RAM), with color
  correction on the merged frame and no intermediate files.
- **Faster:** fused Triton kernels, INT8 DiT layers and attention, a TensorRT
  decoder and a pipelined I/O path. With the `4K: Performance` preset, long
  1080p videos upscale to 4K at about 1.3-1.5 fps on an RTX 4070 Ti SUPER.
- **Correct input colors** (the stream's own YUV matrix, range and chroma
  siting; anamorphic DVDs keep their aspect) and 16-bit input for 10/12-bit
  sources.
- **Encoding:** HEVC 10-bit with NVENC by default; AV1, H.264 and lossless
  FFV1, with every encoder parameter available.
- **Batch GUI:** a job queue with processing and encoding presets.
- **Original behavior by default:** options that change the output are off
  unless given; the GUI presets turn them on.

## Requirements

- Windows 11 (developed and measured there; Linux as in the original)
- NVIDIA GPU with 16 GB of VRAM (RTX 40 series or newer for AV1 NVENC)
- 64 GB of RAM recommended for 4K
- [uv](https://docs.astral.sh/uv/) (or pip with Python 3.14)

See [Installation](docs/installation.md) for details.

## Quick start

1. Create the environment (`.venv` in the repository root):

   ```bash
   uv sync
   ```

2. Download the models from
   [Hugging Face](https://huggingface.co/ruchangyao/FlashVSR_plus/tree/main)
   into `ckpts/` (see [Model files](docs/installation.md#model-files)).

3. Start the GUI: double-click `make-shortcut.bat` once to create a
   `FlashVSR+` shortcut, or run

   ```bash
   uv run python -m gui
   ```

   Or use the command line, which writes `input-flashvsrp.mp4` next to the
   input:

   ```bash
   uv run python -m inference.run_stream --input input.mp4 --height 2160 --full-frame --cf
   ```

## Batch GUI

Drop videos or folders onto the job list, pick a processing preset (`4K` /
`FHD`, each in `Quality`, `Balanced` or `Performance`) and an encoding preset,
and start the queue. Every job runs in its own process and keeps its own
settings; hovering over an option shows its CLI option and how it changes
quality, speed, VRAM and RAM. The GUI is in English and can be translated
(Japanese is included).

![Batch GUI](docs/images/gui.png)

See [Batch GUI](docs/gui.md) for details.

## Documentation

- [Installation](docs/installation.md): uv / pip, optional packages, model files
- [Command line](docs/usage.md): tiles and full frame, input decoding, output
  size and encoding, `.env`, every added option
- [Batch GUI](docs/gui.md): presets, settings, translation
- [Speed and memory](docs/performance.md): how each speed-up works, with
  measurements and what did not help
- [Original README](docs/README_ORIGINAL.md): the original FlashVSR+
  documentation, unchanged (Python API, attention backends, citation)

## License and citation

This fork is distributed under the same Apache License 2.0 as the original
FlashVSR+ (see [LICENSE](LICENSE)). The original authors' copyright and
attribution notices are kept, and every original source file changed here
starts with a `Modified from the original FlashVSR+` comment. This is an
unofficial fork, not affiliated with or endorsed by the FlashVSR+ authors.

If you use FlashVSR+ in research, please cite the original papers (see
[Citation](docs/README_ORIGINAL.md#citation)).
