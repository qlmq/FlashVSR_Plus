# Speed and memory

[← README](../README.md) · [Installation](installation.md) · [Usage](usage.md) · [Speed and memory](performance.md) · [Original README](README_ORIGINAL.md)

Measurements below are from an RTX 4070 Ti SUPER 16 GB, 64 GB RAM, 16-core
CPU, upscaling 1080p sources to 3840x2160 unless noted. Speed-ups are given
relative to the run before the change, measured back to back (run-to-run
variation is about ±5%).

The newest changes come first. The later sections describe earlier ones, with the
speeds and the presets of their time; what the presets use now is in
[Usage](usage.md#presets). Until 2026-12-25 there was one more: what is
`Performance` now was `Fastest`, and `Performance` was `Balanced` with a shorter
KV cache. Options [removed](usage.md#removed-options) since are left out.

## Kernels for the decoder, the LQ projection and attention

The convolutions of the Tiny Decoder and the LQ projection, and the stream
attention, run on kernels of this repository in every [preset](usage.md#presets)
(since 2026-12-25). They are CUDA C compiled at run time with NVRTC, which
PyTorch ships, so no compiler is needed. All of them are off unless given.

A GeForce Ada GPU multiplies FP16 with FP16 sums at twice the rate of FP16 with
FP32 sums (what cuDNN and `block_sparse_attn` use, and the only way for BF16),
and INT8 with INT32 sums at four times that rate. The kernels use the fast
products and keep the error down by turning the sums to FP32 every few products
(FP16), or with many small scales (INT8).

| 4K, `--benchmark`, 77 frames, 2 rounds | Before (fps) | After (fps) | Change | GPU memory (GiB) | RAM (GiB) |
|---|---|---|---|---|---|
| `4K: Quality` | 0.985 | 1.62 | +65% | 12.9 → 13.2 | 24.6 → 24.0 |
| `4K: Balanced` | 1.86 | 2.83 | +52% | 13.9 → 10.4 | 22.1 → 12.2 |
| `4K: Performance` | 2.84 | 3.39 | +19% | 10.7 → 8.9 | 17.9 → 10.6 |

| FHD, 150 frames of a 720p source, 2 rounds | Before (fps) | After (fps) | Change | GPU memory (GiB) | RAM (GiB) |
|---|---|---|---|---|---|
| `FHD: Quality` | 3.82 | 6.14 | +61% | 13.1 → 12.6 | 8.6 → 7.8 |
| `FHD: Balanced` | 7.17 | 10.98 | +53% | 10.5 → 5.6 | 7.3 → 6.4 |
| `FHD: Performance` | 10.65 | 12.64 | +19% | 8.5 → 8.0 | 6.2 → 6.2 |

The `Balanced` rows here and below are without `--cross-attn-dedup`, which these
presets got later: 2.88 → 2.93 fps at 4K (+1.7%, 90 frames) and 11.68 → 11.78 fps
at FHD (+0.9%), two rounds; `4K: Balanced` with AV1 NVENC then runs at 2.96 fps with
the same 11.7 GiB.

GPU memory is the peak of the whole GPU, 1.1 GiB of the desktop included. Most
of the INT8 presets' RAM was the KV cache, which is now INT8 too, and the
decoder no longer needs sub-tiles or a large workspace. `4K: Quality` uses more
only while there is room: 2.6 GiB of it are the decoder's temporal memory
([`--decoder-mem-resident auto`](#decoder-memory-on-the-gpu---decoder-mem-resident)),
which stays in host memory next to NVENC.

| With AV1 NVENC (p7, uhq) | Before (fps) | After (fps) | GPU memory (GiB) |
|---|---|---|---|
| `4K: Quality`, 150 frames | 0.94 | 1.53 | 13.4 → 12.9 |
| `4K: Balanced`, 305 frames | 1.89 | 2.90 | 13.3 → 11.7 |
| `4K: Performance`, 150 frames | | 3.19 | 11.3 |
| `FHD: Quality`, 305 frames | 3.74 | 5.86 | 15.2 → 13.7 |
| `FHD: Balanced`, 305 frames | 7.91 | 11.86 | 10.7 → 5.8 |
| `FHD: Performance`, 305 frames | | 13.8 | 8.0 |

The first job after an installation or an update of PyTorch or Triton takes about
14 s longer, once, to compile the Triton kernels.

The results are also closer to the exact one. FHD, 38 frames of fast motion,
PSNR against the same model with an FP32 DiT (its decoder and LQ projection on
the FP16 kernels, 70 dB or more from FP32):

| Preset | Before (dB) | After (dB) |
|---|---|---|
| `FHD: Balanced` | 40.2 | 46.9 |
| `FHD: Performance` | 28.6 | 29.8 |

**The Tiny Decoder: `--decoder-kernel fp16` / `int8`** (`models/conv_kernel.py`,
`inference/decoders/kernel_decoder.py`). One block per processor goes through
the tiles of a frame, takes all positions of the 3x3 kernel from the pixels it
has in shared memory, and has the next ones copied while it multiplies. The
residual, the ReLU and the conversion for the next convolution happen in the
same pass. An enlargement and the 1x1 and 3x3 convolutions around it are one
convolution (17% less to multiply in all). The level of the output's size is
worked through in bands of lines, so a 4K frame decodes in one piece with 1 GiB
of scratch memory. INT8 has a scale for each pixel and 128 channels, and for
each output channel, position and 128 channels of the weights; the first two
convolutions, which carry the input's pixels, stay FP16.

| One latent frame, 1920x1152 | Time (ms) | PSNR against FP32 (dB) |
|---|---|---|
| cuDNN BF16 (the original) | 268 | 51.3 |
| `--decoder-kernel fp16` | 109 | 70.1 |
| `--decoder-kernel int8` | 66 | 45.9 |

**The LQ projection: `--lq-proj-dtype fp16` / `int8`** (`models/lq_kernel.py`)
uses the same convolution kernel, made from the FP32 weights of the checkpoint.
One latent frame of 1920x1152 takes 52 ms in FP16 and 28 ms in INT8 (cuDNN: 85);
the relative error is 0.0003 and 0.003. The input's pixels are handed over in FP16
instead of being rounded to BF16 first, so 16-bit input keeps its precision.

**Attention: `--attn-kernel int8_block_sparse`** (`models/attention_backends/int8.py`)
keeps the learned block mask and computes the scores and the weighted sums as
INT8 products. The KV cache stays in INT8 between the chunks, which halves its
host memory and its transfers. A sparse layer of a 4K frame takes 202 ms and a
sliding one 12.0 ms (`block_sparse`: 585 and 36.5), with a relative error of 0.008
to 0.012 against FP32.

**The DiT in FP16: `--dit-dtype fp16`** instead of the original's BF16. BF16
keeps 8 bits of a number and FP16 11, and most of the DiT's error comes from
that rounding, also with `--dit-quant int8`. The values stay below 500, far from
FP16's limit of 65504. FP16 is also faster: the matrix products of the blocks
use FP16 sums (61 to 66 instead of 41 TMAC/s with cuBLAS; the embeddings and the
last layer, where half of the error would come from, keep FP32 sums), and
`--attn-kernel fp16_block_sparse` (its `auto`) does the same for attention:
372 and 20.9 ms for the two kinds of layers, with a smaller error than
`block_sparse` in BF16 (0.0007 to 0.0016 against 0.0014 to 0.0018).

| FHD, 38 frames, only the DiT changed | PSNR against an FP32 DiT (dB) |
|---|---|
| BF16 (the original) | 43.2 |
| `--dit-dtype fp16` | 57.7 |
| BF16, `--dit-quant int8`, `--attn-kernel int8_block_sparse` | 42.2 |
| `--dit-dtype fp16`, `--dit-quant int8`, `--attn-kernel int8_block_sparse` | 49.7 |

What changed around them:

- `--dit-quant int8` runs the FFN in slabs of 16384 tokens unless
  `--ffn-chunk-tokens` is given: what the matrix products read again and again
  then fits the L2 cache, 6 to 9% faster per call with the same output.
- Tiles are no longer faster at 4K with `--dit-quant int8` (1%, before: 8%), so
  only `4K: Performance` uses them (4%).

## Pipeline and host memory

The I/O is pipelined: the next input segment is decoded on a background thread
(and enlarged on the GPU, see [Fewer passes over
memory](#fewer-passes-over-memory-bit-identical)), blending, temporal merge,
color correction and quantization run on the GPU, and frames are piped to the
encoder from another thread. RoPE (fused with the attention window partitioning), the
adaptive-norm modulation and the gated residuals use Triton kernels that
reproduce PyTorch's rounding exactly, so outputs are bit-identical to the
unfused code. `--tile` runs about 1.5 times as fast as the first tiled
version. Host memory stays constant over long videos.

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
`--decode-every 60`, a 1535-frame video ran 3.4 times as fast, with a RAM
peak of 25 instead of 47 GiB.

With tiles or `--full-frame`, the quantized frames go, one color-correction
batch at a time, to page-locked buffers on a side CUDA stream, and the
encoder's writer thread pipes them to ffmpeg straight from those buffers once
the copy is done, so the device-to-host copy no longer blocks the next chunk.
The input chunks read ahead are kept as they are rather than copied once more,
and the LQ projection reads its window as a view. Outputs are bit-identical.
For 180 4K frames with the `4K: Performance` options, the main thread's input
and color/quantize time went from 7.7 s to 4.4 s (about 1% faster overall,
within the run-to-run spread), for about 1.6 GiB more RAM at the time (the
uncopied input chunks and two chunks of frame buffers; the frame buffers were
cut later, see [RAM and page file](#ram-and-page-file-windows)).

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
take about 3.5% off a 4K run (90 frames), with the same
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

The test encode and the audio check run on threads while the model loads, and
so does the import of comfy-kitchen for `--dit-quant int8` (about 2 s, with
`torch._dynamo`); a failed check stops the run after loading, still before
inference. The meta-device build no
longer divides the random modulation values (the checkpoint replaces them),
which had imported `torch._dynamo` (1-2 s) also for the presets without
comfy-kitchen. The input is probed once instead of up to three times, and the
tiled runner reads the frame size without enlarging the first frame. From the
start of `main()` to the start of inference, `4K: Balanced` from a 720p input,
three runs each: 6.4 / 6.4 / 6.3 → 4.5 / 4.4 / 4.5 s with AV1 NVENC and
7.6 / 7.6 / 7.5 → 4.5 / 4.5 / 4.5 s with AV1 SVT, same output.

### Fewer GPU stalls (bit-identical)

A set of changes keeps the GPU queue from running empty between layers and
chunks, and removes work whose result is known in advance. The output is
unchanged: the FFV1 MD5 of every built-in preset (61 frames, 4K and FHD, 16:9
and 4:3; 180 frames for 4K Balanced and Performance) matches the code before.

- The stream sparse attention mask skips the draft scores (block means,
  softmax, top-k) where top-k would keep every candidate whatever the scores
  are: every layer of the 4K presets, and the sliding layers elsewhere. The
  empty-row check no longer synchronizes with the GPU. The attention kernels
  read such a mask packed once for one head.
- The time embedding and modulation are computed once per job; the per-chunk
  `torch.cuda.empty_cache()` is gone; the CPU stays at most two DiT layers
  ahead of the GPU (otherwise freed KV blocks pile up in the allocator).
- Without `--kv-prefetch` (full-frame), the host KV cache of each layer is
  uploaded on a side stream that overlaps the Q/K/V projection, instead of a
  synchronous copy. Replaced page-locked host buffers are released once the
  GPU has read them, without a device synchronization.
- The stage timer uses CUDA events instead of synchronizing at every stage
  boundary (see [Usage](usage.md#console-report-and-progress)).
- The input windows are no longer padded and concatenated on the CPU every
  chunk: they are cropped, edge-padded and gathered straight into the
  page-locked upload buffers (4K full-frame: two copies of about 0.4 GB per
  chunk).
- The RMSNorm runs in one Triton pass that reproduces `torch.mean`'s reduction
  order; each shape is checked against the three-pass version on first use (a
  PyTorch update could change the order), which stays in use with a warning if
  they differ.
- The tiles share one set of KV prefetch buffers, and the fp16 weights of
  the LQ projection convolutions are released once quantized: about 1 GiB less
  peak VRAM for 4K Performance / Fastest.
- Color correction uses the Triton kernels for row-padded frames too (4:3
  full-frame used to fall back to the slower convolution).
- All Triton kernels disable FP contraction explicitly; their output no longer
  depends on `TRITON_DEFAULT_FP_FUSION`.

`--benchmark`, 90 frames (FHD: 150 frames of a 720p source), mean of two
back-to-back runs each:

| Preset | Before (fps) | After (fps) | Change | Peak VRAM (GiB) |
|---|---|---|---|---|
| 4K: Quality | 0.928 | 1.015 | +9.4% | 10.50 → 10.50 |
| 4K: Balanced | 1.473 | 1.657 | +12.5% | 11.32 → 11.36 |
| 4K: Performance | 2.042 | 2.202 | +7.8% | 11.14 → 10.09 |
| 4K: Fastest | 2.497 | 2.733 | +9.4% | 7.80 → 6.75 |
| 4K: Balanced, 4:3 source | 1.763 | 1.996 | +13.2% | 10.82 → 10.84 |
| 4K: Performance, 4:3 source | 2.661 | 2.892 | +8.7% | 9.00 → 8.08 |
| FHD: Quality | 3.628 | 3.732 | +2.9% | 9.82 → 9.82 |
| FHD: Balanced | 5.739 | 6.651 | +15.9% | 8.86 → 8.86 |
| FHD: Performance | 6.916 | 8.029 | +16.1% | 9.91 → 9.39 |
| FHD: Fastest | 8.616 | 9.777 | +13.5% | 6.10 → 5.57 |

### Decoder memory on the GPU (`--decoder-mem-resident`)

With `--tile` / `--full-frame`, each decoder sub-tile parks its temporal
memory in page-locked host memory between chunks: a device-to-host and a
host-to-device copy per sub-tile and chunk, on the compute stream.
`--decoder-mem-resident N|all` keeps the memory of the first N sub-tiles (or
all) on the GPU instead, for 0.5 GiB (768x2048) to 0.74 GiB (1152x2048) of
VRAM each. The output is unchanged (FFV1 MD5 of every preset, also with the
number forced up and down at every chunk).

How many fit depends on the preset, on the encoder (AV1 NVENC itself takes
2.2 GiB at 4K, a CPU encoder nothing) and on whatever else uses the GPU, so
the default, `auto`, measures it while the job runs:

- After about 5 chunks, once PyTorch's cache has stopped growing, it keeps as
  many as fit with the whole GPU below 87% of its memory. NVML tells the use
  of all programs; on Windows PyTorch only sees its own, not NVENC's.
- If the GPU passes 90% later, it moves as many back to host memory as needed.
  With another program taking 2.5 GiB in the middle of a job, two chunks were
  slow (15 instead of 7.8 s), then the job was back at 8.0 s a chunk.
- It leaves 3 GiB of what Windows can still promise (RAM plus page file, see
  below), and keeps fewer if there is less.

The memories stay in buffers of their own (one PyTorch memory pool per
sub-tile). Left where the decoder put them, they split the free space of
PyTorch's cache, and one more sub-tile could cost 1.8 instead of 0.74 GiB.

With the encoder, 960x540 10-bit source (FHD: 720p), 361 frames (FHD 192,
`4K: Quality` 241), back-to-back runs. GPU memory includes 0.7 GiB of desktop:

| Preset, encoder | `0` (fps) | `auto` (fps) | Kept on the GPU | GPU memory (GiB) |
|---|---|---|---|---|
| 4K: Balanced, AV1 SVT | 1.833 / 1.760 | 1.836 / 1.825 | 3 of 4 | 11.3 → 13.7 |
| 4K: Performance, AV1 NVENC | 2.457 / 2.452 | 2.506 / 2.504 | 6 of 6 | 10.5 → 13.6 |
| FHD: Balanced, AV1 NVENC | 7.171 / 7.198 | 7.282 / 7.323 | 1 of 1 | 10.0 → 10.7 |
| 4K: Quality, AV1 NVENC | | 1.040 | 1 of 4 | 13.3 |
| 4K: Balanced, AV1 NVENC | | 1.936 | 0 of 4 | 13.4 |
| 4K: Fastest, AV1 NVENC | | 3.180 | 6 of 6 | 12.5 |

Over 719 frames `4K: Balanced` with AV1 SVT stays at 13.7 GiB (1.900 fps,
7.7 to 7.8 s a chunk). FHD Quality runs without tiles and moves the memory
only once per `--decode-every` segment, so the option does not apply.

### RAM and page file (Windows)

Windows counts every reservation, used or not, against RAM plus page file
(Task Manager: "Committed"), and GPU memory too. Allocations fail at that
limit even with RAM free: `4K: Quality` with AV1 SVT stopped after a few
chunks on a PC with 80 GiB of RAM and an 8 GiB page file, 26 GiB of RAM still
free. Two changes, both without effect on the output:

- The page-locked buffers no longer come from PyTorch's CPU allocator, which
  held on to what it had freed: 38.2 → 34.8 GiB for `4K: Balanced`.
- SVT-AV1 runs with `lp=5`: 20 → 12 GiB (see `--video-codec libsvtav1` in
  [usage.md](usage.md)).

The system's total with AV1 SVT, 29 GiB of it in use before the job, went
from 87.6 to 75 GiB for `4K: Balanced`, and `4K: Quality` now peaks at 77 GiB.
A larger page file raises the limit; hardly anything is written to it.

Later, the finished frames went to the encoder straight from the page-locked
buffers they are copied into (each chunk used to be copied once more into
ordinary memory for the encoder's thread), and those buffers are added only
while the encoder falls behind: one chunk (0.74 GiB at 4K) while it keeps up,
three at most (before: always two, plus the copies). Same output and speed;
180 frames from a 720p input, the same code before and after:

| Preset, encoder | Speed (fps) | Peak RAM | Job's commit (python) | System commit during the job |
|---|---|---|---|---|
| `4K: Balanced`, AV1 NVENC | 1.827 / 1.837 → 1.842 / 1.843 | 24.1 → 22.7 GiB | — | +40.3 / +40.6 → +38.7 / +38.4 GiB |
| `4K: Balanced`, AV1 SVT | 1.579 / 1.583 → 1.582 / 1.584 | 24.1 → 22.7 GiB | 36.6 / 36.1 → 34.1 / 34.3 GiB | +47.8 / +47.5 → +45.6 / +45.6 GiB |
| `4K: Quality`, AV1 SVT | 0.950 → 0.954 | 26.6 → 25.1 GiB | 37.7 → 34.9 GiB | +48.9 → +46.0 GiB |

Stopping a job while it waits for a slow encoder also ends sooner (1.3 s
instead of 6.5 s in a test with a deliberately slow encoder).

### Reserved VRAM on long runs

A 16 GB GPU has to hold, besides PyTorch's cache, the AV1 NVENC encoder at
4K (2.2 GiB with the default options: p7, multipass, 20-frame lookahead), the
CUDA context and the desktop: about 3.1 GiB. When the total passes about
15.5 GiB, Windows moves memory to shared GPU memory over PCIe and a job seems
to hang. `4K: Balanced` (full frame) did, from about 60 frames on: PyTorch's
cache kept growing to 13.6 GiB although the peak in use is 11.4 GiB. Two
causes, both fixed without changing the output (FFV1 MD5 of the presets):

- The RoPE tables (about 0.25 GiB at 4K) depend on the chunk's temporal
  offset and were made anew every chunk. Allocated wherever a hole was free
  and alive until the next chunk, they split the free space so that the
  decoder's workspace (then 3.9 GiB in one piece) no longer fit and the
  cache grew. With tiles or `--full-frame` (expandable segments) they are
  now refilled in place. Without tiles PyTorch's default allocator does
  better with new tables (refilled: 11.8 → 12.4 GiB on FHD Quality), so
  they stay as they were there.
- The LQ uploads and the color correction references were allocated on
  their copy streams. PyTorch keeps one cache per stream, and those two held
  1.1 GiB the computation could never use. They are now allocated on the
  compute stream (the copy waits for it to get there; no measurable cost).

| 4K full frame (`4K: Balanced`), 960x540 10-bit source | Reserved (GiB) | GPU memory with AV1 NVENC (GiB) | fps with AV1 NVENC |
|---|---|---|---|
| Before (361 frames) | 13.55 | 15.5 (full) | 0.93 |
| After (361 frames) | 11.70 | 14.7 | 1.54 |

Reserved VRAM of the other presets, 61 frames (`--benchmark`-like FFV1 runs,
so without the encoder): 4K Quality 12.36 → 11.62 GiB, 4K Fastest 11.86 →
11.20, 4:3 Balanced 11.58 → 11.00, 4:3 Performance 8.63 → 8.26, FHD Quality
11.80 → 11.70, FHD Balanced 11.72 → 9.16, FHD Performance 10.02 → 9.82, FHD
Fastest 6.45 → 6.28. `4K: Performance` drops from 13.03 to 10.39 GiB, mostly
by no longer keeping 4 decoder sub-tiles' memory on the GPU; with AV1 NVENC
its GPU memory peaks at 13.3 GiB.

### Less VRAM for 4K

GPU memory with the AV1 NVENC encoder (2.2 GiB of it) and the desktop, 121
frames of a 960x540 10-bit source, two back-to-back runs each. The output is
the same (FFV1 MD5 of all presets, 16:9 and 4:3).

| Preset | GPU memory (GiB) | PyTorch in use / reserved (GiB) | fps |
|---|---|---|---|
| `4K: Quality` | 15.1 → 12.1 | 10.50 / 11.95 → 7.87 / 8.94 | 0.924 / 0.923 → 0.925 / 0.923 |
| `4K: Balanced` | 15.0 → 12.3 | 11.36 / 11.70 → 8.74 / 9.02 | 1.537 / 1.503 → 1.531 / 1.494 |
| `4K: Performance` | 12.6 → 10.7 | 9.07 / 9.37 → 7.18 / 7.39 | 1.890 / 1.887 → 1.885 / 1.886 |
| `FHD: Fastest` | 8.0 → 7.9 | 5.47 / 6.20 → 5.36 / 6.08 | 8.275 / 8.539 → 8.475 / 8.485 |
| `FHD: Quality` | 12.7 → 12.6 | 9.84 / 11.70 → 9.74 / 11.64 | 3.059 / 3.043 → 3.093 / 3.068 |

Over 361 frames `4K: Balanced` stays at 12.3 GiB (1.617 fps) and
`4K: Quality` at 12.1 GiB (0.998 fps), chunk times steady. What changed:

- Decoded tiles and sub-tiles are blended a few frames at a time, right
  before the color correction, not into a float32 copy of the whole chunk
  (1.5 GiB) that sat beside the decoder's workspace.
- The block-sparse attention of the Quality presets gets its Q, K and V as
  views: they were copied for every layer (2.2 GiB at 4K).
- Q, K and V with their cached history, and the LQ condition of the first
  layer, are freed as soon as they have been used, and the CPU runs one layer
  ahead of the GPU, not two.
- 4K with `--full-frame`: the LQ projection's weights and caches (0.9 GiB)
  wait in host RAM except at the start of each chunk, and without
  `--dit-quant` the DiT's weights (2.6 GiB) while the decoder runs. This takes
  about 1 GiB (Balanced) and 3.7 GiB (Quality, 27.8 GiB in all) more RAM.

`4K: Balanced` spends part of it on `--kv-prefetch` (since 2026-12-13): 1.492 /
1.521 → 1.584 / 1.612 fps (+6%, 121 frames, two back-to-back runs) for 13.6
instead of 12.3 GiB of GPU memory (361 frames: 1.690 fps, chunks of 9.0 to
9.2 s), same output. `4K: Quality` stays without it: 2 to 3% for 14.1 GiB.

The INT8 / INT4 LQ projection (Performance and Fastest) also gives its work
buffers (up to 1.2 GiB) back before every decode, where VRAM use peaks: 4K
Performance peaks at 9.07 instead of 10.09 GiB in use (12.5 instead of
13.5 GiB of GPU memory with AV1 NVENC), FHD Performance at 8.62 instead of
9.39 GiB, at the same speed (1.922 / 1.919 → 1.915 / 1.917 and 7.400 /
7.367 → 7.379 / 7.397 fps, 181 frames) and with the same output.

For the two allocator fixes of [Reserved VRAM on long
runs](#reserved-vram-on-long-runs), `--benchmark` speed is unchanged (4K Balanced 1.526 / 1.526 → 1.528 / 1.517
fps, Performance 2.041 / 2.056 → 2.050 / 2.047, FHD Performance 6.73 → 6.72,
FHD Quality 3.238 / 3.237 → 3.233 / 3.246, two back-to-back runs, 90 / 61
frames; Performance still with 4 resident decoder sub-tiles in both). Keeping the LQ projection's causal
caches in place as well saved another 0.14 GiB on 4K Balanced but cost
4K Performance 1 GiB (tiles restore them every chunk anyway), so it was left
out.

### Fewer passes over memory (bit-identical)

Most of what is left beside the matrix multiplications is reading and writing
large tensors. These changes do the same arithmetic in fewer passes, or move
less data. The output is unchanged: the FFV1 MD5 of every built-in preset
(61 frames, 16:9 and 4:3, 8 and 10 bit) matches the code before.

- **The input is enlarged on the GPU.** PIL used to resize every frame to the
  output size on the CPU; the result (25 MB per 4K frame, 50 MB with 10-bit
  input) waited in RAM and was uploaded again for every tile, decoder
  sub-tile and color reference, 1 to 2 GB per 16 frames. Now the decoded
  frames are kept, and each use uploads only the source pixels of its region
  and enlarges them in one kernel that repeats PIL's BICUBIC arithmetic
  exactly (`inference/preprocessing/gpu_resize.py`). Inputs that must be
  shrunk still go through PIL.
- **One pass per Linear input of the DiT.** A residual addition, LayerNorm, the
  modulation and, with `--dit-quant int8`, comfy-kitchen's rotation and
  quantization were four to five passes over the token tensor. One CUDA kernel
  now does all of it with the same operations in the same order
  (`models/row_quant.py`): 5.4 → 2.2 ms for the FFN input of a full 4K frame.
  GELU + quantization of the FFN's hidden layer takes 1.4 instead of 2.8 ms per
  32768 tokens. The FFN's gated residual is added by the next block while it
  reads its input (all presets).
- **KV cache**: with `--kv-prefetch` the host cache goes straight to its place
  in front of the layer's new keys and values, and the next cache is copied to
  the host from there, without the two copies inside the GPU. 0.75 GiB less
  VRAM in use at 4K full frame.
- The Q/K RMSNorm runs inside the RoPE kernel: a small kernel computes each
  token's scale first, and the RoPE kernel normalizes Q and K as it reads them.
  It reads small per-axis tables (0.4 MB) instead of per-token ones (270 MB):
  2.7 → 2.0 ms per call for both.
- Decoded tiles are blended in one pass over their FP16 frames (5.6 → 2.3 ms
  per four 4K frames with one tile in four sub-tiles, 8.6 → 3.6 ms with three
  tiles), and the color correction's last stage writes the integer frames
  (21.3 → 12.5 ms).
- The block-sparse attention's output is reordered in one copy, and without
  tiles the latents wait on the GPU.

`--benchmark`, 90 frames (FHD: 150 frames of a 720p source), two back-to-back
runs each:

| Preset | Before (fps) | After (fps) | Change | VRAM in use (GiB) | RAM peak (GiB) |
|---|---|---|---|---|---|
| 4K: Quality | 1.018 / 1.018 | 1.053 / 1.053 | +3.4% | 7.87 → 7.03 | 27.2 → 26.1 |
| 4K: Balanced | 1.753 / 1.753 | 1.892 / 1.892 | +7.9% | 9.49 → 8.49 | 24.7 → 23.6 |
| 4K: Balanced, 540p 10-bit source | 1.690 / 1.703 | 1.886 / 1.890 | +11.3% | 9.49 → 8.49 | 26.2 → 23.4 |
| 4K: Performance | 2.233 / 2.234 | 2.375 / 2.375 | +6.3% | 7.18 → 6.83 | 21.1 → 19.9 |
| 4K: Fastest | 2.921 / 2.914 | 3.142 / 3.149 | +7.8% | 8.04 → 7.50 | 18.2 → 17.0 |
| 4K: Balanced, 4:3 source | 2.104 / 2.100 | 2.254 / 2.253 | +7.2% | 9.22 → 8.46 | 20.2 → 19.3 |
| 4K: Performance, 4:3 source | 2.939 / 2.952 | 3.143 / 3.137 | +6.6% | 5.87 → 5.60 | 16.5 → 15.6 |
| FHD: Quality | 3.807 / 3.820 | 4.146 / 4.154 | +8.8% | 9.74 → 9.81 | 11.6 → 9.7 |
| FHD: Balanced | 6.885 / 6.875 | 7.796 / 7.789 | +13.3% | 8.04 → 7.97 | 7.5 → 7.0 |
| FHD: Performance | 8.462 / 8.489 | 9.240 / 9.309 | +9.4% | 7.79 → 7.73 | 6.5 → 6.2 |
| FHD: Fastest | 10.501 / 10.520 | 11.844 / 11.792 | +12.4% | 5.36 → 5.36 | 6.5 → 6.2 |

With AV1 NVENC, 361 frames of a 960x540 10-bit source: `4K: Balanced` 1.793 →
1.940 fps, GPU memory 14.2 → 13.5 GiB, steady over the run.

PyTorch's LayerNorm and comfy-kitchen's quantizer do not document their order
of operations, and Pillow may change its resize. So each of these kernels
compares itself with the original once per job and input kind; if an update
changes the original, a warning is printed and the original code runs.

## DiT quantization and attention

`--dit-quant int8` (off by default) runs the DiT's 240 large Linear layers as
INT8 matrix products and saves about 1.2 GiB of VRAM. It needs `comfy-kitchen`:
INT8 weights with per-channel scales, activations rotated (ConvRot Hadamard)
and quantized per row. 4K `--tile`, 45 frames, was 17% faster than the BF16
default (DiT 32.0 → 22.8 s), with a PSNR-Y of 46.9 dB against it. Q, K and V
share one GEMM: their INT8 weights are concatenated, so the common input is
rotated and quantized once instead of three times (bit-identical).

`--kv-prefetch` copies the next layer's KV cache to the GPU while the current
layer computes (numerically identical). It needs about 1 GiB more VRAM, which
made it about 13% slower in an earlier 4K measurement without INT8; with
`--tile-height 768 --tile-width 3840 --dit-quant int8` there is room for it
and it is about 3% faster.

In the stream attention the current K/V blocks are written by RoPE and the
window partition straight behind the cached blocks (no concatenation copy),
and the FP16 and INT8 kernels store their output in token order, ready for the
output projection (no reverse window permute and head transpose).

RoPE keeps the original float64 rotation, but for BF16 Q/K the Triton kernel
evaluates it without float64 (slow on GeForce GPUs): cos and sin are split
into two float32 parts, the products are made exact with FMA and the sums
with TwoSum, which carries about 44 significant bits before the float32 and
BF16 roundings. Against the float64 kernel, 3.7e9 random elements at four
scales gave no bit difference, and the 4K: Performance, 4K: Quality and
FHD: Quality outputs are bit-identical. One call on a 4K tile takes 0.83
instead of 1.90 ms.

The prompt is the same for every chunk and tile, so the DiT embeds it once
per job and each cross-attention layer keeps its K/V instead of projecting
the 512 prompt tokens again every chunk (bit-identical).

Host-to-device uploads of the LQ windows, the color-correction reference and
the decoder's temporal memories no longer wait for the GPU queue. The pinned
staging buffers used to be reused after waiting for an event recorded on the
compute stream (or the memories were copied with a blocking call), so the CPU
waited until all queued GPU work had finished and the GPU then idled while
the next window was gathered (about 37 ms per 4-frame color batch at 4K). The
copies now run on their own stream into two alternating buffers, with the same
output.

## Speed-first options

These trade some quality for speed. All are off by default; the
`Performance` [presets](usage.md#presets) turn them on.

`--dit-quant w4a4` runs the DiT's 240 large Linear layers with
INT4 weights and activations (`models/int4_gemm.py`). Both are rotated in
groups of 256 with the same Hadamard matrix as `--dit-quant int8` and get one
scale per row and group of 256 values. PyTorch has no INT4 matrix multiply
and Triton cannot use the INT4 tensor cores, so the GEMM is CUDA C compiled at
run time with NVRTC (shipped with PyTorch; no compiler needed): 128x128 tiles,
each group of 256 values loaded as one K step, accumulated exactly in INT32
and added, scaled, to float32. K = 1536 (Q/K/V, attention output, FFN up)
loads each group of 256 values as one K step with 2 pipeline stages; longer
K (FFN down, 8960) half a group per step with 3 stages, which is as fast
there. For a 4K tile (46080 tokens) it is 13-23% faster than cuBLAS INT8
(Q/K/V 1.92 vs 2.44 ms, FFN 3.65 / 3.52 vs 4.75 / 4.01 ms; with half a group
per step everywhere Q/K/V and FFN up took 2.08 and 3.98 ms, with identical
results). The residual additions, LayerNorm, modulation and GELU run inside the
INT4 quantizer (`models/int4_rows.py`). Per layer the output is 19.6 dB SNR
against BF16 (INT8: 42.5 dB). Groups of 64 would be about 1.3 dB better but need
four times the rescaling work, which costs most of the speed.

What that costs in the video, against the 1080p originals of two clips (enlarged
from 960x540, 38 and 60 frames):

| Clip, preset | PSNR, worst frame (dB) | SSIM | Flicker |
|---|---|---|---|
| fast motion, `FHD: Balanced` | 21.58, 20.20 | 0.586 | 18.6 |
| fast motion, `FHD: Performance` | 21.33, 19.89 | 0.566 | 19.2 |
| slow pan over a town, `FHD: Balanced` | 26.30, 25.74 | 0.677 | 7.8 |
| slow pan over a town, `FHD: Performance` | 25.94, 25.23 | 0.663 | 8.0 |

Skin and hair get a little rougher; no blocks, seams or broken shapes were seen.

`--kv-cache-blocks 1` keeps one block of two latent frames as the history of the
5 sparse layers instead of three: 5 to 6% faster at 4K and 1 to 3% at FHD, with
2.3 GiB less RAM at 4K.

`--sparse-topk-ratio 1.5` (default 2.5) lets the 5 sparse attention layers
attend to fewer key blocks: the DiT took 19.6 instead of 20.9 s for 45 frames
and the output is 59.2 dB PSNR against the default (lowest frame 41.4 dB).

`--cross-attn-dedup` (in the `Balanced` presets too) attends to each distinct
prompt token once. The prompt is 61 tokens padded with 451 identical rows; the
padding row is kept once with a logit bias of log(451), so the cross-attention
sees 64 keys instead of 512. The bias is split over up to three slots whose
exponentials sum to the count within 1e-5 (a single log(451) rounded to BF16 is
1.6% off). It is the same computation up to rounding: with the `Balanced`
options the PSNR against an FP32 DiT stays at 49.7 dB. 4K runs 1.3 to 2.0%
faster.

`--lq-proj-dtype int4` runs the LQ projection's two convolutions on the same
W4A4 GEMM (`models/lq_int4.py`). A Triton kernel rotates and quantizes every
replicate-padded pixel (one scale per pixel and group of 256 channels), and the
GEMM reads its rows straight from that padded copy (implicit im2col,
`w4a4_conv_gemm`; bit-identical to an im2col copy, which took 2-4 ms per call).
A Triton epilogue applies the RMS norm and SiLU.
conv2's input has a few channels up to 30x above the rest, so its weights are
quantized on the first call with SmoothQuant scales taken from that call's
input (alpha 0.5; scales from different footage give the same result). One
latent frame of 1920x1152 takes 24 to 25 ms (`int8`: 28) with a relative error of
0.04 to 0.05 (`int8`: 0.003). With `--dit-quant w4a4` that makes no
difference: 29.8 dB against an FP32 DiT with either.

## Other notes

With the power limit set below the card's default (228 of 285 W on the test
machine), the GPU runs at that limit for most of the 4K inference (86 of 107 s
for 180 frames). Shorter kernels then often do not make the run faster, while
less memory traffic does.

The stream DiT keeps its residual tensor row-major (`patchify` returns a
channels-first view; copying it once lets the fused element-wise kernels
apply and saves a hidden copy before every Linear). The output is
bit-identical and the DiT time drops by about 10% (4K: Performance settings,
the run is about 3.5% faster).

## Tried without benefit

Tried without benefit: decoding a 3840x768 tile without decoder sub-tiles,
`--tiny-decoder-mode parallel` at 4K (out of memory), asynchronous KV copies
without prefetch, `cudnn.benchmark`, a spatial range of 2 instead of 3 for the
sliding layers (not faster, visibly different), moving the Tiny Decoder's
temporal memory (0.5 GiB per 2048x768 sub-tile, each way every chunk) on a
side CUDA stream (the copies then compete with the DiT's KV transfers and the
DiT slowed down by more than the decoder gained) and tuning the float64 RoPE
kernel.

Also tried without benefit: NVIDIA flashdreams' Triton block-sparse attention
instead of `block_sparse_attn` (about 1.9 times slower on an RTX 4070 Ti
Super); a rank-32 low-rank branch for W4A4 (about 1 dB better per layer, but
an extra pass over every activation); and moving the decoder's temporal memories
out and in at the same time (the PCIe copies of both directions share one
engine: 59 ms together, 59 ms one after the other).

And with the new kernels (2026-12-25): a matrix product of our own for the FP16
Linear layers (56 TMAC/s against the 61 to 63 of cuBLAS; most of the gap is the
copies into shared memory), one scale for all nine positions of a convolution's
weights (35.5 instead of 45.9 dB), Winograd convolutions in INT8 (the
transformed values no longer fit), leaving out the windows whose attention
weights are almost zero (at most 1.2% of the work), FFN slabs of 2048 tokens or
less (the CPU falls behind), `--dit-dtype fp16` with `--dit-quant w4a4` (13%
slower at 4K, no closer to FP32) and `--kv-prefetch` at FHD (no difference).
