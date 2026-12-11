# Speed and memory

[← README](../README.md) · [Installation](installation.md) · [Usage](usage.md) · [Batch GUI](gui.md) · [Speed and memory](performance.md) · [Original README](README_ORIGINAL.md)

Measurements below are from an RTX 4070 Ti SUPER 16 GB, 64 GB RAM, 16-core
CPU, upscaling 1080p sources to 3840x2160. Run-to-run variation is about
±5%, so compare settings back to back.

## Pipeline and host memory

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

## Precision options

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


## DiT quantization and attention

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

## Other notes

With the power limit set below the card's default (228 of 285 W on the test
machine), the GPU runs at that limit for most of the 4K inference (86 of 107 s
for 180 frames). Shorter kernels then often do not raise the fps, while less
memory traffic does.

The stream DiT keeps its residual tensor row-major (`patchify` returns a
channels-first view; copying it once lets the fused element-wise kernels
apply and saves a hidden copy before every Linear). The output is
bit-identical and the DiT time drops by about 10% (4K: Performance settings,
1.016-1.019 → 1.052 fps).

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
