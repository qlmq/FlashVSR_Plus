"""Stream attention with SageAttention-style quantization (``--attn-kernel sage_block_sparse``).

Same learned 128x128 block mask as block_sparse, but QK^T runs as an INT8 MMA
(per-block scales, K smoothed by subtracting its per-head mean, which softmax
ignores) and P.V as an FP16 MMA with FP16 accumulation; the online softmax
stays in FP32. Only Triton is required.

Measured on an RTX 4070 Ti Super (4K tile, turbo): attention -42% on the
sparse layers and -39% on the sliding layers, DiT about -13%, PSNR about 50 dB
against block_sparse.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

BLOCK_TOKENS = 128
# Key sub-block per inner step; K is quantized with one scale per sub-block.
BLOCK_N = 64
LOG2E = 1.4426950408889634


@triton.jit
def _quantize_k_kernel(k_ptr, mean_ptr, out_ptr, scale_ptr, tokens,
                       HEAD_DIM: tl.constexpr, BLOCK: tl.constexpr):
    """INT8 K minus its per-head mean, one scale per BLOCK tokens."""
    block = tl.program_id(0)
    bh = tl.program_id(1)
    offs_t = block * BLOCK + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, HEAD_DIM)
    offsets = bh * tokens * HEAD_DIM + offs_t[:, None] * HEAD_DIM + offs_d[None, :]
    x = tl.load(k_ptr + offsets).to(tl.float32)
    x = x - tl.load(mean_ptr + bh * HEAD_DIM + offs_d)[None, :]
    scale = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1e-8) / 127.0
    x = x / scale
    tl.store(out_ptr + offsets, tl.where(x >= 0, x + 0.5, x - 0.5).to(tl.int8))
    tl.store(scale_ptr + bh * (tokens // BLOCK) + block, scale)


@triton.jit
def _sage_block_sparse_kernel(q_ptr, k_ptr, k_scale_ptr, v_ptr, row_counts, col_idx, out_ptr,
                              q_tokens, k_tokens, q_blocks, k_blocks, softmax_scale,
                              heads, grid_h, grid_w, mask_bh_scale,
                              HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr,
                              BLOCK_N: tl.constexpr, TOKEN_LAYOUT: tl.constexpr,
                              WIN_F: tl.constexpr, WIN_H: tl.constexpr, WIN_W: tl.constexpr):
    q_block = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = q_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_offsets = bh * q_tokens * HEAD_DIM + offs_m[:, None] * HEAD_DIM + offs_d[None, :]
    # Q is read once per program, so it is quantized here (one scale per
    # 128-token block); the softmax scale and log2(e) fold into that scale.
    q = tl.load(q_ptr + q_offsets).to(tl.float32)
    q_scale = tl.maximum(tl.max(tl.max(tl.abs(q), axis=1), axis=0), 1e-8) / 127.0
    q = q / q_scale
    q = tl.where(q >= 0, q + 0.5, q - 0.5).to(tl.int8)
    q_scale = q_scale * softmax_scale

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    mask_bh = bh * mask_bh_scale
    count = tl.load(row_counts + mask_bh * q_blocks + q_block)
    col_base = col_idx + (mask_bh * q_blocks + q_block) * k_blocks
    k_scale_base = k_scale_ptr + bh * (k_tokens // BLOCK_N)
    kv_base = bh * k_tokens * HEAD_DIM
    for selected in tl.range(0, count):
        k_block = tl.load(col_base + selected)
        for n_start in tl.static_range(0, 128, BLOCK_N):
            first = k_block * 128 + n_start
            offs_n = first + tl.arange(0, BLOCK_N)
            kv_offsets = kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :]
            k = tl.load(k_ptr + kv_offsets)
            scale = q_scale * tl.load(k_scale_base + first // BLOCK_N)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(v_ptr + kv_offsets)
            # FP16-accumulating MMA runs at twice the FP32-accumulating rate
            # on GeForce cards; each partial sum covers only BLOCK_N keys.
            pv = tl.dot(p.to(tl.float16), v, out_dtype=tl.float16)
            acc = acc * alpha[:, None] + pv.to(tl.float32)
            m_i = m_new
    # A query block without any selected key block yields zeros.
    out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    if TOKEN_LAYOUT:
        # Store each row at its token in [B, S, H*D] (the inverse of the
        # 3D-window partition of RoPE / partition_heads) instead of the window
        # layout, so no reverse permute + head transpose copies follow.
        blocks_h = grid_h // WIN_H
        blocks_w = grid_w // WIN_W
        inner = tl.arange(0, BLOCK_M)
        f = (q_block // (blocks_h * blocks_w)) * WIN_F + inner // (WIN_H * WIN_W)
        y = ((q_block // blocks_w) % blocks_h) * WIN_H + (inner // WIN_W) % WIN_H
        x = (q_block % blocks_w) * WIN_W + inner % WIN_W
        token = ((f * grid_h + y) * grid_w + x).to(tl.int64)
        batch = (bh // heads).to(tl.int64)
        head = (bh % heads).to(tl.int64)
        o_offsets = (
            (batch * q_tokens + token[:, None]) * (heads * HEAD_DIM)
            + head * HEAD_DIM + offs_d[None, :]
        )
        tl.store(out_ptr + o_offsets, out.to(out_ptr.dtype.element_ty))
    else:
        tl.store(out_ptr + q_offsets, out.to(out_ptr.dtype.element_ty))


def _packed_mask(block_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[B,H,Qb,Kb] bool -> per-row counts [B*H,Qb] and selected key indices [B*H,Qb,Kb]."""
    batch, heads, query_blocks, key_blocks = block_mask.shape
    flat = block_mask.reshape(batch * heads, query_blocks, key_blocks).bool()
    counts = flat.sum(dim=-1, dtype=torch.int32)
    # Stable sort puts the selected key blocks first, in ascending order,
    # without a host synchronization.
    order = torch.sort((~flat).to(torch.uint8), dim=-1, stable=True).indices
    return counts.contiguous(), order.to(torch.int32).contiguous()


_STATIC_PACKED: dict = {}


def _packed_mask_cached(block_mask: torch.Tensor):
    """``_packed_mask`` plus the kernel's mask (batch, head) step.

    A mask broadcast over heads (and batch) is the static candidate mask of
    ``build_stream_sparse_layout``, the same object on every call for one
    shape: it is packed once, for one head only (full-frame 4K: 12 MB instead
    of 125 MB per shape), and the kernel reads it with a step of 0. Returns
    ``(counts, indices, step)``.
    """
    # A batch of one keeps its own stride after expand(), so only the head
    # stride tells a broadcast mask apart. The entry keeps the mask alive, so
    # its id is not reused while cached.
    if block_mask.stride(1) == 0 and (block_mask.stride(0) == 0 or block_mask.shape[0] == 1):
        entry = _STATIC_PACKED.get(id(block_mask))
        if entry is None or entry[0] is not block_mask:
            counts, order = _packed_mask(block_mask[:1, :1])
            entry = _STATIC_PACKED[id(block_mask)] = (block_mask, counts, order)
        return entry[1], entry[2], 0
    counts, order = _packed_mask(block_mask)
    return counts, order, 1


def stream_sage_attention(
    q_windows: torch.Tensor,
    k_windows: torch.Tensor,
    v_windows: torch.Tensor,
    block_mask: torch.Tensor,
    *,
    token_shape: tuple[int, int, int] | None = None,
    window: tuple[int, int, int] | None = None,
) -> torch.Tensor:
    """Window layout [B,H,blocks,128,D] in; keys may carry a cache prefix.

    Returns the window layout, or with ``token_shape`` (F, H, W, divisible by
    ``window``) the tokens in order as ``[B, F*H*W, heads*D]``: the same
    values as ``reverse_heads`` + ``transpose(1, 2).reshape``.
    """
    batch, heads, query_blocks, block_tokens, head_dim = q_windows.shape
    key_blocks = k_windows.shape[2]
    if block_tokens != BLOCK_TOKENS or head_dim not in (64, 128):
        raise ValueError(
            "sage_block_sparse requires 128-token blocks and head_dim 64 or 128, "
            f"got {block_tokens} tokens and head_dim {head_dim}"
        )
    if tuple(block_mask.shape) != (batch, heads, query_blocks, key_blocks):
        raise ValueError(
            f"block_mask must have shape {(batch, heads, query_blocks, key_blocks)}, "
            f"got {tuple(block_mask.shape)}"
        )
    q = q_windows.contiguous()
    k = k_windows.contiguous()
    # FP16 V for the FP16 P.V MMA (converting inside the loop is slower).
    v = v_windows.to(torch.float16).contiguous()
    bh = batch * heads
    q_tokens = query_blocks * BLOCK_TOKENS
    k_tokens = key_blocks * BLOCK_TOKENS
    k_mean = k.reshape(bh, k_tokens, head_dim).mean(dim=1, dtype=torch.float32)
    k_int8 = torch.empty(k.shape, dtype=torch.int8, device=k.device)
    k_scale = torch.empty((bh, k_tokens // BLOCK_N), dtype=torch.float32, device=k.device)
    _quantize_k_kernel[(k_tokens // BLOCK_N, bh)](
        k, k_mean, k_int8, k_scale, k_tokens, HEAD_DIM=head_dim, BLOCK=BLOCK_N, num_warps=4,
        enable_fp_fusion=False,
    )
    row_counts, col_idx, mask_bh_scale = _packed_mask_cached(block_mask)
    token_layout = token_shape is not None
    if token_layout:
        frames, grid_h, grid_w = token_shape
        win_f, win_h, win_w = window
        if (
            frames * grid_h * grid_w != q_tokens
            or win_f * win_h * win_w != BLOCK_TOKENS
            or frames % win_f or grid_h % win_h or grid_w % win_w
        ):
            raise ValueError(f"token shape {token_shape} does not match window {window}")
        out = torch.empty((batch, q_tokens, heads * head_dim), dtype=q.dtype, device=q.device)
    else:
        grid_h = grid_w = win_f = win_h = win_w = 1
        out = torch.empty_like(q)
    _sage_block_sparse_kernel[(query_blocks, bh)](
        q, k_int8, k_scale, v, row_counts, col_idx, out,
        q_tokens, k_tokens, query_blocks, key_blocks, LOG2E / math.sqrt(head_dim),
        heads, grid_h, grid_w, mask_bh_scale,
        HEAD_DIM=head_dim, BLOCK_M=BLOCK_TOKENS, BLOCK_N=BLOCK_N,
        TOKEN_LAYOUT=token_layout, WIN_F=win_f, WIN_H=win_h, WIN_W=win_w,
        num_warps=8, num_stages=2, enable_fp_fusion=False,
    )
    return out
