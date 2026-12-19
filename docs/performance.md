# Speed and memory

[← README](../README.md) · [Installation](installation.md) · [Usage](usage.md) · [Batch GUI](gui.md) · [Speed and memory](performance.md) · [Original README](README_ORIGINAL.md)

Measurements below are from an RTX 4070 Ti SUPER 16 GB, 64 GB RAM, 16-core
CPU, upscaling 1080p sources to 3840x2160 unless noted. Speed-ups are given
relative to the run before the change, measured back to back (run-to-run
variation is about ±5%).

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
so does the import of the large packages the quantized presets use
(comfy-kitchen, about 2 s with `torch._dynamo`, and TensorRT); a failed check
stops the run after loading, still before inference. The meta-device build no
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
  empty-row check no longer synchronizes with the GPU. The sage kernel reads
  such a mask packed once for one head.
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
- The eager RMSNorm (without `--fast-norm`) runs in one Triton pass that
  reproduces `torch.mean`'s reduction order; each shape is checked against
  the three-pass version on first use (a PyTorch update could change the
  order), which stays in use with a warning if they differ.
- The tiles share one set of KV prefetch buffers, and the fp16 weights of
  the LQ projection convolutions are released once quantized (`--lq-proj-dtype
  int8` / `int4`): about 1 GiB less peak VRAM for 4K Performance / Fastest.
- Color correction uses the Triton kernels for row-padded frames too (4:3
  full-frame used to fall back to the slower convolution).
- The Triton kernels of `sage_block_sparse` and the INT8 / INT4 LQ projection
  disable FP contraction explicitly, like the other kernels; their output no
  longer depends on `TRITON_DEFAULT_FP_FUSION`.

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
  decoder's TensorRT workspace (3.9 GiB in one piece) no longer fit and the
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
- The TensorRT decoder's temporal memories use two sets of buffers in turn
  instead of three (0.7 GiB for a 2048x1152 region).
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
- **One pass per Linear input of the DiT** (without `--fast-norm`: the Quality
  and Balanced presets). A residual addition, LayerNorm, the modulation and,
  with `--dit-quant int8`, comfy-kitchen's rotation and quantization were four
  to five passes over the token tensor. One CUDA kernel now does all of it
  with the same operations in the same order (`models/row_quant.py`): 5.4 →
  2.2 ms for the FFN input of a full 4K frame. GELU + quantization of the
  FFN's hidden layer takes 1.4 instead of 2.8 ms per 32768 tokens. The FFN's
  gated residual is added by the next block while it reads its input (all
  presets).
- **KV cache**: with `--kv-prefetch` the host cache goes straight to its place
  in front of the layer's new keys and values, and the next cache is copied to
  the host from there, without the two copies inside the GPU. 0.75 GiB less
  VRAM in use at 4K full frame.
- The Q/K RMSNorm runs inside the RoPE kernel without `--fast-norm` too, and
  the RoPE kernel reads small per-axis tables (0.4 MB) instead of per-token
  ones (270 MB): 2.7 → 2.0 ms per call for both.
- Decoded tiles are blended in one pass over their FP16 frames (5.6 → 2.3 ms
  per four 4K frames with one tile in four sub-tiles, 8.6 → 3.6 ms with three
  tiles), and the color correction's last stage writes the integer frames
  (21.3 → 12.5 ms).
- The INT8 LQ projection copies its im2col rows in 8-byte units (10 to 25%
  off the projection), the block-sparse attention's output is reordered in one
  copy, and without tiles the latents wait on the GPU.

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

## Precision options

`--fast-norm` (off by default) fuses the DiT
RMSNorm into one Triton kernel, including the mean (about 7% faster overall,
1080p 10-bit to 4K `--tile`). Its float32 summation order differs from
PyTorch, so rare values differ by one BF16 ulp and the output is not
bit-identical (PSNR about 53 dB on raw frames, about 46 dB after the HEVC
encode, which turns the tiny differences into different coding decisions;
the gap stays constant over the video instead of accumulating).

`--decoder-fusion` (off by default) runs the
Tiny Decoder's conv + ReLU and conv + residual add + ReLU pairs as single fused
cuDNN calls, which removes the separate ReLU and add passes over the full-size
feature maps: the decoder is about 13% faster (15.4 s to 13.3 s for 45 frames,
about 4% overall with the fastest settings). The convolutions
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
whole run is 7-8% faster (16:9 and 4:3) and the output is 48.5 dB PSNR against the FP16 projection (without the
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
still above BF16). FP8 is not faster on Ada.

`--decoder-int8` (off by default, with `--decoder-tensorrt`) runs only the
convolutions inside the decoder's MemBlocks (its three lower-resolution
levels, about 70% of its work) as INT8, with per-tensor activation and
per-channel weight scales; the head and the full-resolution layers stay
FP16. The activation ranges are calibrated once from real decoder inputs: the
first job without `ckpts/tensorrt/tcdecoder_int8_ranges_*.json` decodes with
the FP16 engine while recording them (12 decoder segments, or what the job
had at its end, with a warning when fewer: FHD decodes one segment per
chunk), and from the next job on INT8 engines are built (about a minute per
decoder tile size) and used. Delete the file to calibrate again. At 4K the decoder
stage drops from 21.4 to 15.9 s per 90 frames and the whole run is 8-9%
faster (16:9 and 4:3); the output is 52.4 dB PSNR against the FP16 decoder
(lowest frame 50.5 dB).

A TensorRT build that times its tactics serializes, besides the kernels, a
block of zeros about as large as the engine's activation memory (2.7 of the
2.75 GB of an INT8 engine, about 270 of 360 MB of an FP16 one), and the
deserialized engine keeps that block in VRAM (2.6 GiB for the INT8 768x2048
engine, so `--full-frame` ran out of memory). Engines are therefore built a
second time from the first build's timing cache: same tactics and speed, a
few seconds more, 55-92 MB files that load in well under a second and about
0.06 GiB of VRAM. Engine file names end in `_r2`; older cached engines are
rebuilt once and the old files can be deleted. Whether a rebuild drops the
block varies (two bloated builds in a row happen), so up to four rebuilds run
until one has no run of zero bytes of 16 MiB or more (clean engines have none
over 0.1 MiB), keeping the smallest; if none does, a warning names the file to
delete. An engine built while other programs left less than 9 GiB of VRAM free
(a smaller build workspace, possibly slower tactics) is used for that run only
and not cached.

Whether the cached build drops the block varies from build to build: two
cached INT8 engines (1536x1152 and 1920x1152, used at FHD) still had it after
the second build (341 and 414 MB files, 0.35 and 0.41 GiB of VRAM). The
builder now keeps rebuilding from the timing cache, up to four times, while
the file still shrinks, and keeps the smallest result. If a file in
`ckpts/tensorrt/` is much larger than the others (about 52 MB for the INT8
engines), delete it and it is rebuilt.

## DiT quantization and attention

`--dit-quant fp8` and `--dit-quant int8` (experimental, off) run the DiT's 240 large Linear
layers as quantized GEMMs and save about 1.2 GiB of VRAM. `--dit-quant int8` needs
`comfy-kitchen`: INT8 weights with per-channel scales, activations rotated
(ConvRot Hadamard) and quantized per row inside the GEMM call; the FFN's GELU
is folded into the second GEMM's quantizer. With comfy-kitchen installed,
`--dit-quant fp8` also uses its fused activation quantizer. 4K `--tile`, 45 frames,
back to back:

| Run | Speed | DiT | PSNR-Y vs default |
|---|---:|---:|---:|
| default (bf16) | — | 32.0 s | — |
| `--dit-quant fp8` | +7% | 27.9 s | 45.7 dB |
| `--dit-quant int8` | +17% | 22.8 s | 46.9 dB |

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
| 1080p 16:9 (3 x 3840x768) | DiT 15.0 / 14.4 s | +1%, 14.5 / 14.3 s | +2%, 13.7 / 13.3 s |
| SD 4:3 (3 x 1024x2176) | DiT 10.6 / 10.6 s | +0.1%, 10.4 / 10.5 s | +1.4%, 10.0 / 10.0 s |

The same two options also quantize the input of the FFN's second Linear
(GELU(tanh) of the first one's output) in one Triton kernel with the exact
rotation: 2.8 instead of 3.9 ms per call for a 4K tile, and 99.4% instead of
90.6% of the INT8 values match a float64 reference (PSNR against the
4K: Quality output 48.57 vs 48.56 dB). The speed does not change on the test
machine, whose GPU runs at its power limit (see below).

With the same two options, the cross-attention's residual add runs inside the
FFN input's LayerNorm + quantizer kernel, which writes the sum for the
residual path and reads it back from L2 instead of a separate addition pass
(the same float32 sum and rounding as the eager add, bit-identical). The
self-attention's gated residual (`x + gate * attention`) is added the same
way inside the cross-attention input's LayerNorm + quantizer
(bit-identical; also with `--dit-quant w4a4`).

`--kv-prefetch` copies the next layer's KV cache to the GPU while the current
layer computes (numerically identical). It needs about 1 GiB more VRAM, which
made it about 13% slower in an earlier 4K measurement without INT8; with
`--tile-height 768 --tile-width 3840 --dit-quant int8` there is room for it
and it is about 3% faster.

`--kv-resident-layers N` keeps the KV caches of the first N DiT layers on the
GPU for every tile instead of host RAM: per layer about 0.18 GiB of VRAM per
tile instead of the same amount of page-locked RAM (numerically identical).
It is a RAM saver, not a speed-up: with `--kv-prefetch` the copies are
already hidden. With three 768x3840 tiles and `--kv-prefetch`, N=4 lowers
peak RAM from 26.6 to 24.2 GiB (VRAM peak 10.7 GiB); N=10 runs out of VRAM.

`--attn-kernel sol_attn` (experimental) replaces the stream block-sparse
attention with comfy-kitchen's Sol-Attn, which routes key blocks itself
instead of using FlashVSR's learned mask. It was not faster end to end
(attention is only ~9 s of the DiT time and the KV cache makes the key
sequence longer) and changes the output (PSNR-Y about
40 dB). Tuning: `FLASHVSR_SOL_TAU`, `FLASHVSR_SOL_TOPK` (a fraction or
`match`), `FLASHVSR_SOL_TAIL` (see `models/attention_backends/sol.py`).

`--attn-kernel sage_block_sparse` (off by default) runs the stream attention
through a Triton kernel in the style of SageAttention: the same learned block
mask as `block_sparse`, but QK^T as an INT8 matrix multiply (per-block scales,
K smoothed by its mean) and P·V in FP16 with FP16 accumulation. It needs only
Triton. On an RTX 4070 Ti Super the attention takes 42% less time on the 5
sparse layers and 39% less on the 25 sliding layers; with the 4K: Performance
settings the DiT time drops by about 12% (the run is about 8% faster), at FHD
the run is about 2-3% faster. The output changes slightly (PSNR about 50 dB against
`block_sparse`, less than `--dit-quant int8`). The official SageAttention cannot take a
block mask, and SpargeAttn's block-sparse kernel would need a source build on
Windows.

In the stream attention the current K/V blocks are written by RoPE and the
window partition straight behind the cached blocks (no concatenation copy),
and `sage_block_sparse` stores its output in token order, ready for the output
projection (no reverse window permute and head transpose). Bit-identical; with
the 4K: Performance settings the DiT time drops by about 4% (the run is about
2.5% faster, 180 frames).

Without `--fast-norm`, the DiT's Q/K RMSNorm keeps the exact eager result but
runs its element-wise steps as two Triton passes (squares, then the two
rounding steps of the scaling); only the mean and rsqrt stay PyTorch ops, so
the reduction order is unchanged and the output is bit-identical. One call
on a full 4K frame takes 4.6 instead of 11.9 ms; the 4K: Balanced settings
run about 5% faster (180 frames, DiT 86.7 → 79.7 s), FHD: Quality about 3.5%
(300 frames).

RoPE keeps the original float64 rotation, but for BF16 Q/K the Triton kernel
evaluates it without float64 (slow on GeForce GPUs): cos and sin are split
into two float32 parts, the products are made exact with FMA and the sums
with TwoSum, which carries about 44 significant bits before the float32 and
BF16 roundings. Against the float64 kernel, 3.7e9 random elements at four
scales gave no bit difference, and the 4K: Performance, 4K: Quality and
FHD: Quality outputs are bit-identical. One call on a 4K tile takes 0.83
instead of 1.90 ms. Together with the cross-attention residual add above,
4K: Performance runs about 1.2% faster (DiT 23.6 → 23.0 s) and 4K: Balanced
about 0.9% (DiT 35.6 → 35.2 s), 90 frames, `--benchmark`, two rounds.

With `--fast-norm`, the self-attention's Q/K RMSNorm runs inside the RoPE
kernel: a small kernel computes each token's scale first, and the RoPE kernel
normalizes Q/K as it reads them, with the same two roundings as the fused
RMSNorm kernel (bit-identical). This saves writing and re-reading Q and K
once per layer (RMSNorm + RoPE kernels 661 → 538 ms per 45 frames at 4K).

The prompt is the same for every chunk and tile, so the DiT embeds it once
per job and each cross-attention layer keeps its K/V instead of projecting
the 512 prompt tokens again every chunk (bit-identical).

Host-to-device uploads of the LQ windows, the color-correction reference and
the decoder's temporal memories no longer wait for the GPU queue. The pinned
staging buffers used to be reused after waiting for an event recorded on the
compute stream (or the memories were copied with a blocking call), so the CPU
waited until all queued GPU work had finished and the GPU then idled while
the next window was gathered (about 37 ms per 4-frame color batch at 4K). The
copies now run on their own stream into two alternating buffers. Together
with the two items above, 4K: Performance runs about 1% faster and 4K:
Balanced about 0.4% (90 frames, `--benchmark`, two rounds against the
previous version); all outputs are bit-identical.

## Speed-first options (Fastest presets)

These trade visible quality for speed. All are off by default; the GUI's
`4K: Fastest` and `FHD: Fastest` presets turn them on together with the
`Performance` options.

`--dit-quant w4a4` (experimental) runs the DiT's 240 large Linear layers with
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
results). With `--fast-norm` the
LayerNorm + modulation (and the residual adds) run inside the INT4 quantizer
as with INT8. Per layer the output is 19.6 dB SNR against BF16 (INT8: 42.5
dB); the final video is 37.7 dB PSNR against `--dit-quant int8` (4K:
Performance settings, 29 frames), visibly noisier. Groups of 64 would be
about 1.3 dB better but need four times the rescaling work, which costs most
of the speed.

`--decoder-int8-all` (with `--decoder-tensorrt`) quantizes every decoder
convolution to INT8 like `--decoder-int8`, including the head and the
full-resolution layers that carry the pixel detail. It has its own
calibration file (`tcdecoder_int8all_ranges_*.json`, made by the first job)
and engines. Its output is 39.6 dB PSNR against `--decoder-int8` (32.5 dB
against an FP32 decode), visibly softer. With every convolution in INT8,
TensorRT copied the channel slices that split the TGrow convolution's output
into frames, so that convolution is exported as one 1x1 convolution per
output frame: the engine step takes 50.7 instead of 53.3 ms at 2048x768
(71.7 vs 75.4 at 1920x1152) with bit-identical engine outputs.

`--sparse-topk-ratio 1.5` (default 2.5) lets the 5 sparse attention layers
attend to fewer key blocks: the DiT took 19.6 instead of 20.9 s for 45 frames
and the output is 59.2 dB PSNR against the default (lowest frame 41.4 dB).

`--cross-attn-dedup` attends to each distinct prompt token once. The prompt
is 61 tokens padded with 451 identical rows; the padding row is kept once
with a logit bias of log(451), so the cross-attention sees 64 keys instead
of 512. The bias is split over up to three slots whose exponentials sum to
the count within 1e-5 (a single log(451) rounded to BF16 is 1.6% off). It
is the same computation up to rounding, but the differences build up over
the layers and chunks: 52.4 dB PSNR against the default (4K: Performance
settings, 29 frames). The DiT took 19.5 instead of 20.1 s for 90 frames
(4K: Fastest settings, about 1.5% faster, two rounds).

`--lq-proj-dtype int4` runs the LQ projection's two convolutions on the same
W4A4 GEMM. A Triton kernel rotates and quantizes every replicate-padded pixel
(one scale per pixel and group of 256 channels; conv2 keeps the SmoothQuant
scales of `int8`), and the GEMM reads its rows straight from that padded copy
(implicit im2col, `w4a4_conv_gemm`; bit-identical to an im2col copy, which
took 2-4 ms per call). A Triton epilogue applies the RMS norm and SiLU. For a
768x3840 tile the two convolutions take 9.1 + 18.0 instead of 13.6 + 21.3 ms
per latent frame; the whole run is 1.5% (4K: Fastest, 2.535 / 2.540 vs 2.493
/ 2.503 fps) to 2% (FHD: Fastest) faster. The output is 45.4 dB PSNR against
`int8` with the 4K: Performance settings. With the Fastest settings any small
change in the projection is amplified to about 36 dB (int8 vs fp16 projection:
36.1 dB; int4 vs fp16: 35.9 dB).

Not added: the LQ projection's convolutions through TensorRT FP16 (about 10%
faster than PyTorch FP16, but slower than `--lq-proj-dtype int8`), and
`--sliding-local-range 2` (not faster, visibly different). The RMSNorm mean
already runs in Triton with `--fast-norm`.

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
without prefetch, `cudnn.benchmark`, fusing each DiT LayerNorm with the
residual add before it and the modulation after it in Triton (about 0.5%
faster, output changed by about 50 dB PSNR), moving the Tiny Decoder's
temporal memory (0.5 GiB per 2048x768 sub-tile, each way every chunk) on a
side CUDA stream (the copies then compete with the DiT's KV transfers and the
DiT slowed down by more than the decoder gained) and tuning the float64 RoPE
kernel.

Also tried without benefit: TensorRT builder optimization level 5 and full
tiling optimization for the decoder engine (same speed); the INT8 LQ
projection convolutions as an implicit GEMM in Triton without the im2col copy
(slower: the copy saves 1-3 ms per call, but the GEMM is 2-4 ms slower than
cuBLAS); NVIDIA flashdreams' Triton block-sparse attention instead of
`block_sparse_attn` (about 1.9 times slower on an RTX 4070 Ti Super); and a
rank-32 low-rank branch for W4A4 (about 1 dB better per layer, but an extra
pass over every activation).

And without benefit (2026-12): a hand-written CUDA version of the
`sage_block_sparse` kernel (bit-identical, 305 to 315 ms per sparse 4K layer
against Triton's 313; the Triton kernel reaches about 65% of the tensor cores'
peak, the rest goes to the softmax between the multiplications); moving the
decoder's temporal memories out and in at the same time (the PCIe copies of
both directions share one engine: 59 ms together, 59 ms one after the other).
