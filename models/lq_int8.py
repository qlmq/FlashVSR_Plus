"""INT8 convolutions of the LQ projection (--lq-proj-dtype int8).

Each CausalConv3d of the projection (time kernel 4, stride 2, 3x3 replicate
padding) followed by its ChannelRMSNorm and SiLU runs as:

1. Triton: per-tensor amax of the (optionally smoothed) activations.
2. Triton: quantize to INT8 and write the replicate-padded copy.
3. im2col (a strided copy) and one INT8 GEMM per block of rows (cuBLASLt,
   ``torch._int_mm``, INT32 accumulation): about 3x the FP16 convolution's
   throughput on Ada (230-250 vs 80 TFLOPS).
4. Triton: dequantize, add the bias, RMS-normalize over channels, scale by
   the norm weight, SiLU, store FP16.

Activations are quantized per tensor on every call (no calibration file),
weights per output channel. Tensors are channels-last ``[T, H, W, C]``; the
im2col columns are ordered (time tap, kernel row, kernel column, channel).

With ``smooth`` the weights are quantized on the first call, after folding in
per-input-channel scales sqrt(activation amax / weight amax) taken from that
call's input (SmoothQuant, alpha 0.5); later activations are divided by the
same scales. conv2's input has a few channels up to 30x above the rest; this
halves the projection's error (relative L2 0.029 -> 0.015), and scales taken
from different footage give the same result.

With ``bits=4`` (--lq-proj-dtype int4) both operands are INT4 for the
W4A4 GEMM of --dit-quant w4a4 (models/int4_gemm.py): every padded pixel's
channels are rotated in groups of 256 (the H256 of the DiT layers) and
quantized with one scale per pixel and group, so after im2col each GEMM row
has one scale per group of its columns, as that GEMM expects. The weights are
rotated and quantized the same way. The GEMM reads the im2col rows straight
from the padded input (models/int4_gemm.py: w4a4_conv_gemm), without a copy.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CUDA builds ship Triton
    triton = None

# Output rows (positions) per INT8 GEMM: bounds the im2col buffer of conv2
# (73728 bytes per row) to about 1 GiB.
GEMM_ROWS = 14336

# The padded input, im2col and INT32 accumulator buffers (up to about 1.2 GiB)
# are kept and reused across calls. Allocating them fresh every time split
# large cached blocks that other long-lived tensors then pinned: at FHD the
# TensorRT decoder's 3.9 GiB workspace no longer fit (4.8 GiB unreleasable).
# The runners release them once per chunk, before the decoder, where VRAM use
# peaks: 4K Performance then peaks at 9.1 instead of 10.1 GiB, same speed.
_SCRATCH: dict = {}


def _scratch(name: str, shape, dtype: torch.dtype, device) -> torch.Tensor:
    count = 1
    for size in shape:
        count *= size
    nbytes = count * torch.empty((), dtype=dtype).element_size()
    key = (name, torch.device(device))
    buffer = _SCRATCH.get(key)
    if buffer is None or buffer.numel() < nbytes:
        _SCRATCH.pop(key, None)
        buffer = _SCRATCH[key] = torch.empty(nbytes, device=device, dtype=torch.uint8)
    return buffer[:nbytes].view(dtype).view(shape)


def release_scratch() -> None:
    """Give the buffers back to PyTorch's cache (the next call makes new ones)."""
    _SCRATCH.clear()

if triton is not None:
    from .int8_norm import _rotate256, _store_int4

    @triton.jit
    def _amax_kernel(x_ptr, inv_ptr, out_ptr, n, C: tl.constexpr, SMOOTH: tl.constexpr,
                     BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        x = tl.abs(tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32))
        if SMOOTH:
            x = x * tl.load(inv_ptr + offsets % C, mask=mask, other=0.0)
        tl.atomic_max(out_ptr, tl.max(x, axis=0))

    @triton.jit
    def _quantize_pad_kernel(x_ptr, inv_ptr, amax_ptr, out_ptr, n, H, W,
                             C: tl.constexpr, SMOOTH: tl.constexpr, BLOCK: tl.constexpr):
        # out: [T, H + 2, W + 2, C] int8, replicate padding of x: [T, H, W, C].
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        c = offsets % C
        pixel = offsets // C
        pw = pixel % (W + 2)
        rest = pixel // (W + 2)
        ph = rest % (H + 2)
        t = rest // (H + 2)
        h = tl.minimum(tl.maximum(ph - 1, 0), H - 1)
        w = tl.minimum(tl.maximum(pw - 1, 0), W - 1)
        x = tl.load(x_ptr + ((t * H + h) * W + w) * C + c, mask=mask, other=0.0).to(tl.float32)
        if SMOOTH:
            x = x * tl.load(inv_ptr + c, mask=mask, other=0.0)
        scale = 127.0 / tl.maximum(tl.load(amax_ptr), 1e-12)
        q = tl.clamp(tl.extra.cuda.libdevice.rint(x * scale), -127.0, 127.0)
        tl.store(out_ptr + offsets, q.to(tl.int8), mask=mask)

    @triton.jit
    def _quantize_pad_int4_kernel(x_ptr, inv_ptr, h_ptr, q_ptr, s_ptr, pixels, H, W,
                                  C: tl.constexpr, SMOOTH: tl.constexpr, BM: tl.constexpr):
        # Padded pixel rows [T * (H + 2) * (W + 2)] of x: [T, H, W, C] with
        # replicate padding -> INT4 [rows, C / 2] + scales [rows, C / 256].
        row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        rmask = row < pixels
        pw = row % (W + 2)
        rest = row // (W + 2)
        ph = rest % (H + 2)
        t = rest // (H + 2)
        h_src = tl.minimum(tl.maximum(ph - 1, 0), H - 1)
        w_src = tl.minimum(tl.maximum(pw - 1, 0), W - 1)
        source = ((t * H + h_src) * W + w_src) * C
        col = tl.arange(0, 256)
        hi = tl.arange(0, 16)
        h = tl.load(h_ptr + hi[:, None] * 16 + hi[None, :])
        for g in tl.static_range(C // 256):
            x = tl.load(x_ptr + source[:, None] + g * 256 + col[None, :],
                        mask=rmask[:, None], other=0.0).to(tl.float32)
            if SMOOTH:
                x = x * tl.load(inv_ptr + g * 256 + col)[None, :]
            _store_int4(_rotate256(x, h, BM), q_ptr, s_ptr, row, rmask, g, C, BM)

    @triton.jit
    def _norm_act_kernel(x_ptr, norm_ptr, out_ptr, N: tl.constexpr, norm_scale,
                         BLOCK: tl.constexpr):
        # The INT4 path's epilogue: the GEMM already scaled and added the bias.
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        value = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        norm = tl.maximum(tl.sqrt(tl.sum(value * value, axis=0)), 1e-12)
        value = value / norm * norm_scale * tl.load(norm_ptr + cols, mask=mask, other=0.0)
        value = value / (1.0 + tl.exp(-value))
        tl.store(out_ptr + row * N + cols, value.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _epilogue_kernel(acc_ptr, wscale_ptr, amax_ptr, bias_ptr, norm_ptr, out_ptr,
                         N: tl.constexpr, norm_scale, BLOCK: tl.constexpr):
        # One output row: dequantize + bias, F.normalize over channels,
        # * sqrt(C) * norm weight, SiLU.
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        acc = tl.load(acc_ptr + row * N + cols, mask=mask, other=0).to(tl.float32)
        act_scale = tl.maximum(tl.load(amax_ptr), 1e-12) / 127.0
        value = acc * (tl.load(wscale_ptr + cols, mask=mask, other=0.0) * act_scale)
        value = value + tl.load(bias_ptr + cols, mask=mask, other=0.0)
        value = tl.where(mask, value, 0.0)
        norm = tl.maximum(tl.sqrt(tl.sum(value * value, axis=0)), 1e-12)
        value = value / norm * norm_scale * tl.load(norm_ptr + cols, mask=mask, other=0.0)
        value = value / (1.0 + tl.exp(-value))
        tl.store(out_ptr + row * N + cols, value.to(out_ptr.dtype.element_ty), mask=mask)


class Int8ConvNormAct:
    """SiLU(ChannelRMSNorm(CausalConv3d(x))) with an INT8 convolution."""

    def __init__(self, conv, norm, smooth: bool = False, bits: int = 8):
        if triton is None:
            raise RuntimeError(f"--lq-proj-dtype int{bits} needs Triton")
        self.bits = bits
        weight = conv.weight
        if conv.stride != (2, 1, 1) or tuple(weight.shape[2:]) != (4, 3, 3):
            raise ValueError("unsupported LQ projection convolution")
        self.conv = conv
        self.bias = conv.bias.detach().float().contiguous()
        self.norm_weight = norm.weight.detach().view(-1).float().contiguous()
        self.norm_scale = float(norm.scale)
        self.smooth = smooth
        self.inverse_scale: torch.Tensor | None = None
        self.weight_t: torch.Tensor | None = None
        if not smooth:
            self._quantize_weights(None)

    def _quantize_weights(self, x: torch.Tensor | None) -> None:
        weight = self.conv.weight.detach().float()
        out_channels = weight.shape[0]
        if x is not None:
            activation = x.abs().flatten(0, 2).amax(dim=0).float().clamp_min(1e-3)
            weight_amax = weight.abs().transpose(0, 1).flatten(1).amax(dim=1).clamp_min(1e-6)
            channel_scale = (activation / weight_amax).sqrt()
            self.inverse_scale = (1.0 / channel_scale).contiguous()
            weight = weight * channel_scale.view(1, -1, 1, 1, 1)
        weight = weight.permute(0, 2, 3, 4, 1).reshape(out_channels, -1)
        if self.bits == 4:
            from .int4_gemm import quantize_weight
            from .int8_norm import _hadamard16

            h16 = _hadamard16(weight.device)
            self.weight_int4, self.weight_scale = quantize_weight(weight, torch.kron(h16, h16))
            self.bias_bf16 = self.bias.to(torch.bfloat16)
            self.weight_t = self.weight_int4  # marks the weights as quantized
            self._drop_conv()
            return
        scale = weight.abs().amax(dim=1).clamp_min(1e-12) / 127
        self.weight_t = torch.round(weight / scale[:, None]).to(torch.int8).t()
        self.weight_scale = scale.contiguous()
        self._drop_conv()

    def _drop_conv(self) -> None:
        # The fp16 convolution is not used once its weights are quantized:
        # release its parameters (LQProjection.conv1 / conv2 keep the module;
        # runners.stream._park_module skips None parameters).
        self.conv.weight = None
        self.conv.bias = None
        self.conv = None

    def __call__(self, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        """x: [T, H, W, C]. Returns [(T - 4) // 2 + 1, H, W, Cout] in out_dtype."""
        x = x.contiguous()
        if self.weight_t is None:
            self._quantize_weights(x)
        if self.bits == 4:
            return self._call_int4(x, out_dtype)
        frames, height, width, channels = x.shape
        outputs = (frames - 4) // 2 + 1
        smooth = self.inverse_scale is not None
        inverse = self.inverse_scale if smooth else self.bias  # unused when not smooth
        block = 4096
        amax = torch.zeros(1, device=x.device, dtype=torch.float32)
        n = x.numel()
        _amax_kernel[(triton.cdiv(n, block),)](
            x, inverse, amax, n, C=channels, SMOOTH=smooth, BLOCK=block,
            enable_fp_fusion=False)
        padded = _scratch("padded", (frames, height + 2, width + 2, channels), torch.int8,
                          x.device)
        n_padded = padded.numel()
        _quantize_pad_kernel[(triton.cdiv(n_padded, block),)](
            x, inverse, amax, padded, n_padded, height, width,
            C=channels, SMOOTH=smooth, BLOCK=block, enable_fp_fusion=False)
        # The im2col copy moves 8 channels as one INT64 element: a byte at a
        # time it reaches half the memory bandwidth.
        unit = torch.int64 if channels % 8 == 0 else torch.int8
        wide = padded.view(unit)
        st = wide.stride()
        # [output frame, row, column, time tap, kernel row, kernel column, channel]
        patches = wide.as_strided(
            (outputs, height, width, 4, 3, 3, wide.shape[-1]),
            (2 * st[0], st[1], st[2], st[0], st[1], st[2], st[3]),
        ).flatten(0, 1)
        out_channels = self.weight_t.shape[1]
        result = torch.empty(outputs, height, width, out_channels, device=x.device,
                             dtype=out_dtype)
        rows = result.view(-1, out_channels)
        lines_per_gemm = max(1, GEMM_ROWS // width)
        block_n = triton.next_power_of_2(out_channels)
        for start in range(0, patches.shape[0], lines_per_gemm):
            lines = patches[start:start + lines_per_gemm]
            count = lines.shape[0] * width
            columns = _scratch("im2col", lines.shape, unit, x.device)
            columns.copy_(lines)
            columns = columns.view(torch.int8)
            accum = _scratch("accum", (count, out_channels), torch.int32, x.device)
            torch._int_mm(columns.view(count, -1), self.weight_t, out=accum)
            _epilogue_kernel[(count,)](
                accum, self.weight_scale, amax, self.bias, self.norm_weight,
                rows[start * width:start * width + count], N=out_channels,
                norm_scale=self.norm_scale, BLOCK=block_n, num_warps=8,
                enable_fp_fusion=False)
        return result

    def _call_int4(self, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        from .int4_gemm import w4a4_conv_gemm
        from .int8_norm import _hadamard16

        frames, height, width, channels = x.shape
        outputs = (frames - 4) // 2 + 1
        smooth = self.inverse_scale is not None
        pixels = frames * (height + 2) * (width + 2)
        padded = _scratch("padded4", (frames, height + 2, width + 2, channels // 2),
                          torch.uint8, x.device)
        scales = _scratch("padded4_scale", (frames, height + 2, width + 2, channels // 256),
                          torch.float32, x.device)
        rows_per_program = 8
        _quantize_pad_int4_kernel[(triton.cdiv(pixels, rows_per_program),)](
            x, self.inverse_scale if smooth else self.bias, _hadamard16(x.device),
            padded, scales, pixels, height, width,
            C=channels, SMOOTH=smooth, BM=rows_per_program, num_warps=4,
            enable_fp_fusion=False,
        )
        out_channels = self.weight_int4.shape[0]
        result = torch.empty(outputs, height, width, out_channels, device=x.device,
                             dtype=out_dtype)
        rows = result.view(-1, out_channels)
        # The GEMM reads the im2col rows straight from ``padded`` (no copy);
        # its BF16 output is bounded to about 256 MiB per call.
        frame_rows = height * width
        per_call = max(1, (1 << 27) // (frame_rows * out_channels))
        block_n = triton.next_power_of_2(out_channels)
        for first in range(0, outputs, per_call):
            count = min(per_call, outputs - first)
            product = _scratch("product4", (count, height, width, out_channels),
                               torch.bfloat16, x.device)
            w4a4_conv_gemm(padded, scales, self.weight_int4, self.weight_scale,
                           self.bias_bf16, product, first_output=first)
            start = first * frame_rows
            _norm_act_kernel[(count * frame_rows,)](
                product, self.norm_weight, rows[start:start + count * frame_rows],
                N=out_channels, norm_scale=self.norm_scale, BLOCK=block_n, num_warps=8,
                enable_fp_fusion=False)
        return result
