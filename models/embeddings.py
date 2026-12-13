# Modified from the original FlashVSR+ (2026): fused Triton RoPE (optionally with the Q/K
#   RMSNorm), slab-wise RoPE tables.
from __future__ import annotations

import math

import torch

from .strict import fell_back


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    if dim % 2:
        raise ValueError("Sinusoidal embedding dimension must be even")
    # FlashVSR 1.1/Wan computes this in float64 and casts back to the
    # timestep dtype. Keeping that detail matters for BF16 checkpoint parity.
    frequencies = torch.outer(
        position.to(torch.float64).flatten(),
        torch.pow(
            10000.0,
            -torch.arange(dim // 2, device=position.device, dtype=torch.float64)
            / (dim // 2),
        ),
    )
    return torch.cat([frequencies.cos(), frequencies.sin()], dim=-1).to(position.dtype)


def _axis_pair_counts(num_pairs: int) -> tuple[int, int, int]:
    base = num_pairs // 3
    return num_pairs - 2 * base, base, base


def rope_angles_3d(
    shape: tuple[int, int, int],
    head_dim: int,
    device: torch.device,
    theta: float = 10000.0,
    temporal_offset: int = 0,
) -> torch.Tensor:
    if head_dim % 2:
        raise ValueError("RoPE head dimension must be even")
    frames, height, width = shape
    pair_counts = _axis_pair_counts(head_dim // 2)
    axes = (
        torch.arange(
            temporal_offset, temporal_offset + frames, device=device
        ).view(frames, 1, 1).expand(frames, height, width),
        torch.arange(height, device=device).view(1, height, 1).expand(frames, height, width),
        torch.arange(width, device=device).view(1, 1, width).expand(frames, height, width),
    )
    chunks = []
    for positions, pairs in zip(axes, pair_counts):
        inverse = theta ** (-torch.arange(pairs, device=device).float() / max(pairs, 1))
        chunks.append(positions.reshape(-1, 1).float() * inverse)
    return torch.cat(chunks, dim=-1)


# Elements of float64 workspace per RoPE token slab (~128 MiB per temporary).
_ROPE_SLAB_ELEMENTS = 1 << 24


def _rope_rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_float = x.to(torch.float64).reshape(*x.shape[:-1], -1, 2)
    first, second = x_float[..., 0], x_float[..., 1]
    rotated = torch.stack((first * cos - second * sin, second * cos + first * sin), dim=-1)
    return rotated.flatten(-2).to(dtype=x.dtype)


# The tables depend only on (shape, offset, head_dim, device), which every
# DiT layer of a stream chunk shares; keep the most recent pair. The offset
# moves every chunk (4 latent frames). With expandable segments (the tile /
# full-frame runs) tables of the same shape are refilled in place: new ones
# each chunk landed in a different hole of the one segment and, alive until
# the next chunk, split the free space the decoder's multi-GiB buffers need
# (4K full frame, 361 frames: 12.3 GiB reserved, still growing, against
# 11.7 GiB). PyTorch's default allocator is the other way round (FHD without
# tiles: 11.8 GiB reserved with new tables, 12.4 GiB refilling them).
# ``_ROPE_GENERATION`` counts the new values, for the split table below.
_ROPE_TABLE_CACHE: dict = {}
_ROPE_GENERATION = 0


def _refill_in_place(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    getter = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    settings = getter() if getter is not None else ""
    return "expandable_segments:true" in settings.replace(" ", "").lower()


def _rope_tables(shape, head_dim: int, device: torch.device, temporal_offset: int):
    global _ROPE_GENERATION
    key = (tuple(shape), head_dim, device, temporal_offset)
    tables = _ROPE_TABLE_CACHE.get(key)
    if tables is None:
        _ROPE_GENERATION += 1
        angles = rope_angles_3d(
            shape, head_dim, device, temporal_offset=temporal_offset
        ).to(dtype=torch.float64)
        old = next(iter(_ROPE_TABLE_CACHE.values()), None)
        if (old is not None and old[0].shape == angles.shape and old[0].device == angles.device
                and _refill_in_place(angles.device)):
            # Same values as new tables; earlier readers are on the same
            # stream, so they run before the refill.
            torch.cos(angles, out=old[0])
            torch.sin(angles, out=old[1])
            tables = old
        else:
            tables = (angles.cos().contiguous(), angles.sin().contiguous())
        _ROPE_TABLE_CACHE.clear()
        _ROPE_TABLE_CACHE[key] = tables
    return tables


def apply_rope_3d(
    x: torch.Tensor,
    shape: tuple[int, int, int],
    *,
    temporal_offset: int = 0,
) -> torch.Tensor:
    cos_table, sin_table = _rope_tables(shape, x.shape[-1], x.device, temporal_offset)
    if _fused_rope_available(x, cos_table):
        return _fused_rope(x, cos_table, sin_table)
    fell_back("rope", x)
    cos = cos_table.view(1, 1, cos_table.shape[0], -1)
    sin = sin_table.view(1, 1, sin_table.shape[0], -1)
    tokens = x.shape[-2]
    per_token = max(x.numel() // max(tokens, 1), 1)
    slab = max(_ROPE_SLAB_ELEMENTS // per_token, 1)
    if tokens <= slab:
        return _rope_rotate(x, cos, sin)
    # The rotation is element-wise per token, so token slabs give bit-identical
    # results while bounding the float64 temporaries (a 4K stream chunk would
    # otherwise allocate several 1.5 GiB float64 tensors at once).
    output = torch.empty_like(x)
    for start in range(0, tokens, slab):
        stop = min(start + slab, tokens)
        output[..., start:stop, :] = _rope_rotate(
            x[..., start:stop, :], cos[..., start:stop, :], sin[..., start:stop, :]
        )
    return output


# ---------------------------------------------------------------------------
# Fused RoPE (Triton). Same float64 arithmetic as _rope_rotate, in the same
# order and without FMA contraction, then float64 -> float32 -> output dtype
# exactly like PyTorch's cast, so results are bit-identical. It avoids the
# float64 copies of Q/K that dominate the eager version's memory traffic.
#
# For BF16 the kernel skips float64 (slow on GeForce GPUs) and evaluates
# a*c - b*s and b*c + a*s in float32 as double-float sums: cos / sin split
# into hi + lo float32 parts, exact products via FMA (TwoProduct) and an exact
# TwoSum of the leading terms, about 44 significant bits in all. Rounding that
# to float32 and then BF16 gave the float64 kernel's bits on 3.7e9 elements
# (random Q/K at four scales, four token grids and offsets) without a single
# mismatch, and the 4K Performance output is bit-identical (FFV1 MD5); it
# takes 0.83 ms instead of 1.90 ms per call on a 4K tile.
# ---------------------------------------------------------------------------
try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - optional dependency
    triton = None

if triton is not None:

    @triton.jit
    def _rope_kernel(
        x_ptr, out_ptr, cos_ptr, sin_ptr,
        heads, tokens,
        sxb, sxh, sxn, sob, soh, son,
        grid_h, grid_w, win_f, win_h, win_w,
        rs_ptr, w_ptr,
        HALF: tl.constexpr, BLOCK_N: tl.constexpr, WINDOWED: tl.constexpr,
        DOUBLE_FLOAT: tl.constexpr, NORM: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_n = tl.program_id(1)
        b = (pid_bh // heads).to(tl.int64)
        h = (pid_bh % heads).to(tl.int64)
        n = pid_n.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        pair = tl.arange(0, HALF).to(tl.int64)
        mask = (n < tokens)[:, None]
        x_offsets = b * sxb + h * sxh + n[:, None] * sxn + 2 * pair[None, :]
        if WINDOWED:
            # Token (f, y, x) -> 3D window block and position inside it, the
            # layout of attention_backends.sparse.partition_heads.
            plane = grid_h * grid_w
            f = n // plane
            y = (n // grid_w) % grid_h
            xx = n % grid_w
            blocks_h = grid_h // win_h
            blocks_w = grid_w // win_w
            block = ((f // win_f) * blocks_h + y // win_h) * blocks_w + xx // win_w
            inner = ((f % win_f) * win_h + y % win_h) * win_w + xx % win_w
            out_n = block * (win_f * win_h * win_w) + inner
        else:
            out_n = n
        o_offsets = b * sob + h * soh + out_n[:, None] * son + 2 * pair[None, :]
        t_offsets = n[:, None] * HALF + pair[None, :]
        dtype = out_ptr.dtype.element_ty
        a_raw = tl.load(x_ptr + x_offsets, mask=mask, other=0.0)
        b_raw = tl.load(x_ptr + x_offsets + 1, mask=mask, other=0.0)
        if NORM:
            # RMSNorm on the way in, with the rounding steps of the fused
            # --fast-norm kernel: rnd(x * rstd), then rnd(that * weight).
            # rs_ptr: [B * tokens] float32 rstd; w_ptr: the [H * D] weight.
            xdt = x_ptr.dtype.element_ty
            rs = tl.load(rs_ptr + b * tokens + n, mask=n < tokens, other=0.0)[:, None]
            channel = h * (2 * HALF) + 2 * pair[None, :]
            wa = tl.load(w_ptr + channel).to(tl.float32)
            wb = tl.load(w_ptr + channel + 1).to(tl.float32)
            a_raw = ((a_raw.to(tl.float32) * rs).to(xdt).to(tl.float32) * wa).to(xdt)
            b_raw = ((b_raw.to(tl.float32) * rs).to(xdt).to(tl.float32) * wb).to(xdt)
        if DOUBLE_FLOAT:
            # cos_ptr: [tokens, HALF, 4] float32 (cos hi, cos lo, sin hi, sin lo).
            a = a_raw.to(tl.float32)
            b2 = b_raw.to(tl.float32)
            t4 = t_offsets * 4
            c1 = tl.load(cos_ptr + t4, mask=mask, other=0.0)
            c2 = tl.load(cos_ptr + t4 + 1, mask=mask, other=0.0)
            s1 = tl.load(cos_ptr + t4 + 2, mask=mask, other=0.0)
            s2 = tl.load(cos_ptr + t4 + 3, mask=mask, other=0.0)
            # a*c - b*s
            p = a * c1
            pe = tl.fma(a, c1, -p)
            q = b2 * s1
            qe = tl.fma(b2, s1, -q)
            d = p - q
            z = d - p
            de = (p - (d - z)) + (-q - z)
            out_first = d + (de + ((pe - qe) + (a * c2 - b2 * s2)))
            # b*c + a*s
            p = b2 * c1
            pe = tl.fma(b2, c1, -p)
            q = a * s1
            qe = tl.fma(a, s1, -q)
            d = p + q
            z = d - p
            de = (p - (d - z)) + (q - z)
            out_second = d + (de + ((pe + qe) + (b2 * c2 + a * s2)))
            tl.store(out_ptr + o_offsets, out_first.to(dtype), mask=mask)
            tl.store(out_ptr + o_offsets + 1, out_second.to(dtype), mask=mask)
        else:
            first = a_raw.to(tl.float64)
            second = b_raw.to(tl.float64)
            cos = tl.load(cos_ptr + t_offsets, mask=mask, other=0.0)
            sin = tl.load(sin_ptr + t_offsets, mask=mask, other=0.0)
            out_first = first * cos - second * sin
            out_second = second * cos + first * sin
            tl.store(out_ptr + o_offsets, out_first.to(tl.float32).to(dtype), mask=mask)
            tl.store(out_ptr + o_offsets + 1, out_second.to(tl.float32).to(dtype), mask=mask)


# The hi / lo float32 split of the most recent float64 tables (see above):
# [cos, sin, table, generation]. The tables may be refilled in place, so the
# generation, not only their identity, says whether the split is current;
# the split is refilled in place under the same condition.
_ROPE_SPLIT_CACHE: list = []


def _rope_split_table(cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if (
        _ROPE_SPLIT_CACHE
        and _ROPE_SPLIT_CACHE[0] is cos
        and _ROPE_SPLIT_CACHE[1] is sin
        and _ROPE_SPLIT_CACHE[3] == _ROPE_GENERATION
    ):
        return _ROPE_SPLIT_CACHE[2]
    cos_hi = cos.to(torch.float32)
    sin_hi = sin.to(torch.float32)
    parts = (cos_hi, (cos - cos_hi.to(torch.float64)).to(torch.float32),
             sin_hi, (sin - sin_hi.to(torch.float64)).to(torch.float32))
    old = _ROPE_SPLIT_CACHE[2] if _ROPE_SPLIT_CACHE else None
    if (old is not None and old.shape == (*cos.shape, 4) and old.device == cos.device
            and _refill_in_place(cos.device)):
        table = torch.stack(parts, dim=-1, out=old)
    else:
        table = torch.stack(parts, dim=-1).contiguous()
    _ROPE_SPLIT_CACHE[:] = [cos, sin, table, _ROPE_GENERATION]
    return table


def _fused_rope_available(x: torch.Tensor, table: torch.Tensor) -> bool:
    return (
        triton is not None
        and x.is_cuda
        and x.ndim == 4
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and x.stride(-1) == 1
        and x.shape[-1] % 2 == 0
        and (x.shape[-1] // 2) & (x.shape[-1] // 2 - 1) == 0  # power of two pairs
        and table.shape == (x.shape[-2], x.shape[-1] // 2)
    )


def _fused_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    shape: tuple[int, int, int] | None = None,
    window: tuple[int, int, int] | None = None,
    out: torch.Tensor | None = None,
    norm: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    batch, heads, tokens, dim = x.shape
    windowed = window is not None
    if windowed:
        # Written straight into the window-partitioned layout (``out``, a
        # [B,H,tokens,D] view with unit stride in D, or a new tensor).
        output = (
            torch.empty((batch, heads, tokens, dim), dtype=x.dtype, device=x.device)
            if out is None else out
        )
        _, grid_h, grid_w = shape
        win_f, win_h, win_w = window
    else:
        output = torch.empty_like(x)
        grid_h = grid_w = win_f = win_h = win_w = 1
    double_float = x.dtype == torch.bfloat16 and output.dtype == torch.bfloat16
    if double_float:
        cos = sin = _rope_split_table(cos, sin)
    block_n = 32
    grid = (batch * heads, triton.cdiv(tokens, block_n))
    _rope_kernel[grid](
        x, output, cos, sin,
        heads, tokens,
        x.stride(0), x.stride(1), x.stride(2),
        output.stride(0), output.stride(1), output.stride(2),
        grid_h, grid_w, win_f, win_h, win_w,
        norm[0] if norm is not None else x, norm[1] if norm is not None else x,
        HALF=dim // 2, BLOCK_N=block_n, WINDOWED=windowed, DOUBLE_FLOAT=double_float,
        NORM=norm is not None, enable_fp_fusion=False,
    )
    return output


def apply_rope_3d_windows(
    x: torch.Tensor,
    shape: tuple[int, int, int],
    window: tuple[int, int, int],
    *,
    temporal_offset: int = 0,
    out: torch.Tensor | None = None,
    norm: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """RoPE followed by 3D-window partitioning, as one pass when possible.

    ``norm`` = (rstd, weight) applies the fused RMSNorm first (see
    ``fast_paths.rms_row_scale``): ``rstd`` is [B * tokens] float32, ``weight``
    the [H * D] norm weight; same values as normalizing ``x`` beforehand.

    Returns ``[B, H, num_blocks, block_tokens, D]``, identical to
    ``partition_heads(apply_rope_3d(x, ...), shape, window)[0]``. The token
    shape must be divisible by the window (no padding), as in streaming.
    ``out`` (that shape and dtype, unit stride in D and contiguous over
    blocks and tokens, e.g. the tail of a KV cache concatenation) receives
    the result instead of a new tensor.
    """
    if any(size % win for size, win in zip(shape, window)):
        raise ValueError(f"token shape {shape} must be divisible by window {window}")
    batch, heads, tokens, dim = x.shape
    blocks = tokens // (window[0] * window[1] * window[2])
    cos_table, sin_table = _rope_tables(shape, dim, x.device, temporal_offset)
    if _fused_rope_available(x, cos_table) and (out is None or out.dtype == x.dtype):
        target = None if out is None else out.view(batch, heads, tokens, dim)
        output = _fused_rope(x, cos_table, sin_table, shape=shape, window=window, out=target,
                             norm=norm)
        return output.view(batch, heads, blocks, tokens // blocks, dim)
    from .attention_backends.sparse import partition_heads

    fell_back("rope + windows", x)
    if norm is not None:
        rstd, weight = norm
        scale = rstd.view(batch, 1, tokens, 1)
        x = ((x.float() * scale).to(x.dtype).float()
             * weight.view(1, heads, 1, dim).float()).to(x.dtype)

    result = partition_heads(
        apply_rope_3d(x, shape, temporal_offset=temporal_offset), shape, window
    )[0]
    if out is None:
        return result
    return out.copy_(result)
