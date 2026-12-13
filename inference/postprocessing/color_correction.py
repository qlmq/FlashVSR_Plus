# Modified from the original FlashVSR+ (2026): bit-identical Triton path for the wavelet
#   blurs and the final combine (CUDA).
from __future__ import annotations

import torch
import torch.nn.functional as F

from models.strict import fell_back

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - optional dependency
    triton = None


_GAUSSIAN_3X3 = (
    (0.0625, 0.125, 0.0625),
    (0.125, 0.25, 0.125),
    (0.0625, 0.125, 0.0625),
)


def _wavelet_blur(value: torch.Tensor, radius: int) -> torch.Tensor:
    channels = value.shape[1]
    kernel = value.new_tensor(_GAUSSIAN_3X3).view(1, 1, 3, 3)
    weight = kernel.expand(channels, 1, 3, 3)
    padded = F.pad(value, (radius, radius, radius, radius), mode="replicate")
    return F.conv2d(
        padded,
        weight,
        stride=1,
        padding=0,
        dilation=radius,
        groups=channels,
    )


def _wavelet_low_frequency(value: torch.Tensor, levels: int) -> torch.Tensor:
    low = value
    for level in range(levels):
        low = _wavelet_blur(low, 2**level)
    return low


if triton is not None:

    @triton.jit
    def _blur_tile(base, rows, cols, H, W, S, R):
        # Same taps, replicate border and summation order as the cuDNN
        # depthwise conv of _wavelet_blur (row-major from 0). The weights are
        # powers of two, so every product is exact and the sum rounds the
        # same with or without FMA: the result is bit-identical.
        # Clamped on both sides: rows / cols past the edge of the last tile
        # (masked on store) must still read inside the plane.
        r0 = tl.minimum(tl.maximum(rows - R, 0), H - 1) * S
        r1 = tl.minimum(rows, H - 1) * S
        r2 = tl.minimum(rows + R, H - 1) * S
        c0 = tl.minimum(tl.maximum(cols - R, 0), W - 1)
        c1 = tl.minimum(cols, W - 1)
        c2 = tl.minimum(cols + R, W - 1)
        acc = tl.zeros(rows.shape, tl.float32) + tl.zeros(cols.shape, tl.float32)
        acc += tl.load(base + r0 + c0).to(tl.float32) * 0.0625
        acc += tl.load(base + r0 + c1).to(tl.float32) * 0.125
        acc += tl.load(base + r0 + c2).to(tl.float32) * 0.0625
        acc += tl.load(base + r1 + c0).to(tl.float32) * 0.125
        acc += tl.load(base + r1 + c1).to(tl.float32) * 0.25
        acc += tl.load(base + r1 + c2).to(tl.float32) * 0.125
        acc += tl.load(base + r2 + c0).to(tl.float32) * 0.0625
        acc += tl.load(base + r2 + c1).to(tl.float32) * 0.125
        acc += tl.load(base + r2 + c2).to(tl.float32) * 0.0625
        return acc

    @triton.jit
    def _wavelet_level_kernel(
        content_in, style_in, content_out, style_out, original, result,
        frames, H, W,
        in_s0, in_s1, in_s2, in_s3, sty_s0, sty_s1, sty_s2, sty_s3,
        org_s0, org_s1, org_s2, org_s3, res_s0, res_s1, res_s2, res_s3,
        R, FINAL: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr, LEVELS: tl.constexpr,
    ):
        """One blur level of content and style planes; FINAL also combines.
        With LEVELS (255 or 65535) FINAL writes integer ``[F,H,W,3]`` frames,
        rounded like inference.output.quantize_frames.

        Planes are indexed like ``[B,3,F,H,W]`` (only H and W need to be
        contiguous): the inputs of the first level are the caller's tensors,
        later levels use contiguous buffers of that shape.
        """
        plane = tl.program_id(2)
        b = plane // (3 * frames)
        c = (plane // frames) % 3
        f = plane % frames
        rows = tl.program_id(1) * BH + tl.arange(0, BH)[:, None]
        cols = tl.program_id(0) * BW + tl.arange(0, BW)[None, :]
        mask = (rows < H) & (cols < W)
        own = plane.to(tl.int64) * H * W + rows * W + cols
        low_c = _blur_tile(content_in + b.to(tl.int64) * in_s0 + c * in_s1 + f * in_s2, rows, cols, H, W, in_s3, R)
        low_s = _blur_tile(style_in + b.to(tl.int64) * sty_s0 + c * sty_s1 + f * sty_s2, rows, cols, H, W, sty_s3, R)
        if FINAL:
            org = original + b.to(tl.int64) * org_s0 + c * org_s1 + f * org_s2
            value = tl.load(org + rows * org_s3 + cols, mask=mask).to(tl.float32)
            value = (value - low_c) + low_s
            value = tl.clamp(value, -1.0, 1.0, propagate_nan=tl.PropagateNan.ALL)
            if LEVELS:
                value = tl.clamp((value + 1.0) * 0.5, 0.0, 1.0)
                value = tl.extra.cuda.libdevice.rint(value * LEVELS)
                pixel = (f.to(tl.int64) * H + rows) * W + cols
                tl.store(result + pixel * 3 + c, value.to(tl.int32).to(result.dtype.element_ty),
                         mask=mask)
            else:
                res = result + b.to(tl.int64) * res_s0 + c * res_s1 + f * res_s2
                tl.store(res + rows * res_s3 + cols, value.to(result.dtype.element_ty), mask=mask)
        else:
            tl.store(content_out + own, low_c, mask=mask)
            tl.store(style_out + own, low_s, mask=mask)


def _planes_ok(value: torch.Tensor) -> bool:
    return value.is_cuda and value.stride(-1) == 1


def _wavelet_correct_triton(
    content: torch.Tensor, style: torch.Tensor, levels: int, out: torch.Tensor,
    quantize_levels: int = 0,
) -> None:
    """``out = clamp(content - low(content) + low(style), -1, 1)`` per plane.

    ``content`` / ``style``: ``[B,3,F,H,W]`` with contiguous planes (any
    float dtype; computed in float32 like the eager path). ``out``: same
    shape, contiguous planes; or integer frames ``[F,H,W,3]`` (batch 1) with
    ``quantize_levels`` 255 / 65535.
    """
    batch, channels, frames, height, width = content.shape
    BH, BW = 8, 128
    grid = (triton.cdiv(width, BW), triton.cdiv(height, BH), batch * channels * frames)
    buffers = None
    content_in, style_in = content, style
    for level in range(levels):
        final = level == levels - 1
        if final:
            content_out = style_out = out  # unused
        else:
            if buffers is None:
                shape = (batch, channels, frames, height, width)
                buffers = [
                    torch.empty(shape, device=content.device, dtype=torch.float32)
                    for _ in range(4 if levels > 2 else 2)
                ]
            pair = (level % 2) * 2 if len(buffers) == 4 else 0
            content_out, style_out = buffers[pair], buffers[pair + 1]
        _wavelet_level_kernel[grid](
            content_in, style_in, content_out, style_out, content, out,
            frames, height, width,
            content_in.stride(0), content_in.stride(1), content_in.stride(2), content_in.stride(3),
            style_in.stride(0), style_in.stride(1), style_in.stride(2), style_in.stride(3),
            content.stride(0), content.stride(1), content.stride(2), content.stride(3),
            *(out.stride(dim) for dim in range(4)),
            R=2**level, FINAL=final, BH=BH, BW=BW, LEVELS=quantize_levels if final else 0,
            num_warps=4, enable_fp_fusion=False,
        )
        content_in, style_in = content_out, style_out


class WaveletColorCorrector:
    """Match generated low-frequency color to LQ while retaining output detail."""

    def __init__(self, *, levels: int = 5, chunk_size: int = 16):
        if levels <= 0:
            raise ValueError("levels must be positive")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.levels = levels
        self.chunk_size = chunk_size

    @staticmethod
    def _fused_inputs(generated: torch.Tensor, reference: torch.Tensor) -> bool:
        return (
            triton is not None and _planes_ok(generated) and _planes_ok(reference)
            and reference.device == generated.device
            and generated.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and reference.dtype in (torch.float32, torch.float16, torch.bfloat16)
        )

    @torch.no_grad()
    def to_frames(
        self, generated: torch.Tensor, reference: torch.Tensor, depth: int
    ) -> torch.Tensor | None:
        """``quantize_frames(self(generated, reference), depth=depth)`` for a
        float32 ``[1,3,F,H,W]`` video without the corrected float video in
        between (bit-identical); None when the fused kernel cannot run."""
        if (
            generated.shape != reference.shape or generated.shape[:2] != (1, 3)
            or generated.dtype != torch.float32 or depth not in (8, 16)
            or not self._fused_inputs(generated, reference)
        ):
            fell_back("wavelet color correction + quantization", generated)
            return None
        _, _, count, height, width = generated.shape
        frames = torch.empty(
            (count, height, width, 3), device=generated.device,
            dtype=torch.uint8 if depth == 8 else torch.uint16,
        )
        for start in range(0, count, self.chunk_size):
            stop = min(start + self.chunk_size, count)
            _wavelet_correct_triton(
                generated[:, :, start:stop], reference[:, :, start:stop], self.levels,
                frames[start:stop], quantize_levels=255 if depth == 8 else 65535,
            )
        return frames

    @torch.no_grad()
    def __call__(self, generated: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if generated.ndim != 5 or reference.ndim != 5:
            raise ValueError("generated and reference must be [B,C,F,H,W]")
        if generated.shape != reference.shape:
            raise ValueError(
                "generated and reference must have identical shapes, got "
                f"{tuple(generated.shape)} and {tuple(reference.shape)}"
            )
        if generated.shape[1] != 3:
            raise ValueError("wavelet color correction requires three RGB channels")

        output_dtype = generated.dtype
        corrected_video = torch.empty_like(generated, memory_format=torch.contiguous_format)
        if self._fused_inputs(generated, reference) and _planes_ok(corrected_video):
            # Bit-identical to the loop below, about 3x faster (memory bound).
            for start in range(0, generated.shape[2], self.chunk_size):
                stop = min(start + self.chunk_size, generated.shape[2])
                _wavelet_correct_triton(
                    generated[:, :, start:stop], reference[:, :, start:stop],
                    self.levels, corrected_video[:, :, start:stop],
                )
            return corrected_video
        fell_back("wavelet color correction", generated)
        for start in range(0, generated.shape[2], self.chunk_size):
            stop = min(start + self.chunk_size, generated.shape[2])
            content = generated[:, :, start:stop].permute(0, 2, 1, 3, 4)
            content = content.reshape(-1, 3, *generated.shape[-2:]).float()
            style = reference[:, :, start:stop].to(
                device=generated.device, dtype=torch.float32
            )
            style = style.permute(0, 2, 1, 3, 4).reshape(
                -1, 3, *generated.shape[-2:]
            )

            content_low = _wavelet_low_frequency(content, self.levels)
            style_low = _wavelet_low_frequency(style, self.levels)
            corrected = (content - content_low + style_low).clamp_(-1.0, 1.0)
            corrected = corrected.reshape(
                generated.shape[0], stop - start, 3, *generated.shape[-2:]
            ).permute(0, 2, 1, 3, 4)
            corrected_video[:, :, start:stop] = corrected.to(dtype=output_dtype)

        return corrected_video
