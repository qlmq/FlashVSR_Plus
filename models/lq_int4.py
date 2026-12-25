"""W4A4 convolutions of the LQ projection (--lq-proj-dtype int4).

Each CausalConv3d of the projection (time kernel 4, stride 2, 3x3 replicate
padding) followed by its ChannelRMSNorm and SiLU runs as:

1. Triton: write the replicate-padded activations in INT4. Every pixel's
   channels are rotated in groups of 256 (the H256 of the DiT layers) and get
   one scale per pixel and group.
2. The W4A4 GEMM of --dit-quant w4a4, reading the im2col rows straight from
   the padded input, without a copy (models/int4_gemm.py: w4a4_conv_gemm). A
   GEMM row then has one scale per group of its columns, as that GEMM expects.
3. Triton: RMS-normalize over channels, scale by the norm weight, SiLU, store
   FP16.

The weights are rotated and quantized the same way. With ``smooth`` this
happens on the first call, after folding in per-input-channel scales
sqrt(activation amax / weight amax) taken from that call's input (SmoothQuant,
alpha 0.5); later activations are divided by the same scales. conv2's input has
a few channels up to 30x above the rest, and scales taken from different
footage give the same result.

Tensors are channels-last ``[T, H, W, C]``; the im2col columns are ordered
(time tap, kernel row, kernel column, channel).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CUDA builds ship Triton
    triton = None

# The padded input and the product are kept and reused across calls: allocated
# fresh every time they split large cached blocks that other long-lived tensors
# then pinned. The runners release them once per chunk, before the decoder,
# where VRAM use peaks.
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
    from .int4_rows import rotate256, store_int4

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
            store_int4(rotate256(x, h, BM), q_ptr, s_ptr, row, rmask, g, C, BM)

    @triton.jit
    def _norm_act_kernel(x_ptr, norm_ptr, out_ptr, N: tl.constexpr, norm_scale,
                         BLOCK: tl.constexpr):
        # One output row, which the GEMM already scaled and added the bias to:
        # F.normalize over channels, * sqrt(C) * norm weight, SiLU.
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        value = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        norm = tl.maximum(tl.sqrt(tl.sum(value * value, axis=0)), 1e-12)
        value = value / norm * norm_scale * tl.load(norm_ptr + cols, mask=mask, other=0.0)
        value = value / (1.0 + tl.exp(-value))
        tl.store(out_ptr + row * N + cols, value.to(out_ptr.dtype.element_ty), mask=mask)


class Int4ConvNormAct:
    """SiLU(ChannelRMSNorm(CausalConv3d(x))) with a W4A4 convolution."""

    def __init__(self, conv, norm, smooth: bool = False):
        if triton is None:
            raise RuntimeError("--lq-proj-dtype int4 needs Triton")
        if conv.stride != (2, 1, 1) or tuple(conv.weight.shape[2:]) != (4, 3, 3):
            raise ValueError("unsupported LQ projection convolution")
        self.conv = conv
        self.bias = conv.bias.detach().float().contiguous()
        self.bias_bf16 = self.bias.to(torch.bfloat16)
        self.norm_weight = norm.weight.detach().view(-1).float().contiguous()
        self.norm_scale = float(norm.scale)
        self.inverse_scale: torch.Tensor | None = None
        self.weight: torch.Tensor | None = None
        if not smooth:
            self._quantize_weights(None)

    def _quantize_weights(self, x: torch.Tensor | None) -> None:
        from .int4_gemm import quantize_weight
        from .int4_rows import hadamard16

        weight = self.conv.weight.detach().float()
        if x is not None:
            activation = x.abs().flatten(0, 2).amax(dim=0).float().clamp_min(1e-3)
            weight_amax = weight.abs().transpose(0, 1).flatten(1).amax(dim=1).clamp_min(1e-6)
            channel_scale = (activation / weight_amax).sqrt()
            self.inverse_scale = (1.0 / channel_scale).contiguous()
            weight = weight * channel_scale.view(1, -1, 1, 1, 1)
        weight = weight.permute(0, 2, 3, 4, 1).reshape(weight.shape[0], -1)
        h16 = hadamard16(weight.device)
        self.weight, self.weight_scale = quantize_weight(weight, torch.kron(h16, h16))
        # The fp16 convolution is not used once its weights are quantized:
        # release its parameters (LQProjection.conv1 / conv2 keep the module;
        # runners.stream._park_module skips None parameters).
        self.conv.weight = None
        self.conv.bias = None
        self.conv = None

    def __call__(self, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        """x: [T, H, W, C]. Returns [(T - 4) // 2 + 1, H, W, Cout] in out_dtype."""
        from .int4_gemm import w4a4_conv_gemm
        from .int4_rows import hadamard16

        x = x.contiguous()
        if self.weight is None:
            self._quantize_weights(x)
        frames, height, width, channels = x.shape
        outputs = (frames - 4) // 2 + 1
        smooth = self.inverse_scale is not None
        pixels = frames * (height + 2) * (width + 2)
        padded = _scratch("padded", (frames, height + 2, width + 2, channels // 2),
                          torch.uint8, x.device)
        scales = _scratch("scales", (frames, height + 2, width + 2, channels // 256),
                          torch.float32, x.device)
        rows_per_program = 8
        _quantize_pad_int4_kernel[(triton.cdiv(pixels, rows_per_program),)](
            x, self.inverse_scale if smooth else self.bias, hadamard16(x.device),
            padded, scales, pixels, height, width,
            C=channels, SMOOTH=smooth, BM=rows_per_program, num_warps=4,
            enable_fp_fusion=False,
        )
        out_channels = self.weight.shape[0]
        result = torch.empty(outputs, height, width, out_channels, device=x.device,
                             dtype=out_dtype)
        rows = result.view(-1, out_channels)
        # The GEMM's BF16 output is bounded to about 256 MiB per call.
        frame_rows = height * width
        per_call = max(1, (1 << 27) // (frame_rows * out_channels))
        block_n = triton.next_power_of_2(out_channels)
        for first in range(0, outputs, per_call):
            count = min(per_call, outputs - first)
            product = _scratch("product", (count, height, width, out_channels),
                               torch.bfloat16, x.device)
            w4a4_conv_gemm(padded, scales, self.weight, self.weight_scale,
                           self.bias_bf16, product, first_output=first)
            start = first * frame_rows
            _norm_act_kernel[(count * frame_rows,)](
                product, self.norm_weight, rows[start:start + count * frame_rows],
                N=out_channels, norm_scale=self.norm_scale, BLOCK=block_n, num_warps=8,
                enable_fp_fusion=False)
        return result
