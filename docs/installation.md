# Installation

[← README](../README.md) · [Installation](installation.md) · [Usage](usage.md) · [Batch GUI](gui.md) · [Speed and memory](performance.md) · [Original README](README_ORIGINAL.md)

## Requirements

- Windows 11 (developed and measured there) or Linux, as in the original
- NVIDIA GPU with CUDA; 16 GB of VRAM is enough for 4K output with tiles or
  `--full-frame`
- 64 GB of RAM recommended for 4K (the KV caches are kept in page-locked host
  RAM)
- Python 3.14 with PyTorch 2.15 / CUDA 13.2 on Windows (the original targets
  Python 3.10 on Linux, see the [original README](README_ORIGINAL.md#requirements))

The input can be any size. With `--tile` / `--full-frame` the output size only
needs to be a multiple of 8; without them, sizes that are not multiples of 128
are processed at a larger multiple of 128 and downscaled at the end.

## Install with uv (Windows)

On Windows with Python 3.14 and a CUDA 13 driver, [uv](https://docs.astral.sh/uv/)
can build the whole environment, including the [optional packages](#optional-packages) and the
attention backends, from the lock file `uv.lock`:

```bash
uv sync
```

This creates `.venv` in the repository root (the [Batch GUI](gui.md)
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

## Install with pip

The original steps still work (see the
[original README](README_ORIGINAL.md#installation), including the attention
backends): create a venv, then

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

`--no-deps` keeps an existing PyTorch / CUDA installation untouched. Install
one attention backend (Block Sparse Attention or `operators/flashvsr_attn`) as
described there; without one, PyTorch SDPA is used.

## Optional packages

`requirements.txt` also lists the packages used by this fork's additions. All
of them are optional for plain inference:

| Package | Used for |
|---|---|
| `triton-windows` (Windows only) | Fused Triton kernels (`--fast-norm`, RoPE / modulation / residual kernels, `triton_block_sparse`, `sage_block_sparse`). Linux PyTorch wheels already include Triton. |
| `comfy-kitchen` | `--dit-quant int8`, the fused activation quantizer of `--dit-quant fp8`, and `--attn-kernel sol_attn`. |
| `psutil` | Peak RAM and installed RAM in the run summary. |
| `PySide6-Essentials` | The [Batch GUI](gui.md). |
| `python-dotenv` | Reading the [`.env` file](usage.md#environment-file-env). |
| `tensorrt-cu13` (or `-cu12`), `onnx`, `onnxscript` | `--decoder-tensorrt` only. Not listed as a requirement (large, and tied to the CUDA major version of your PyTorch build). |

## Model files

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
