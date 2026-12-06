"""Experimental stream attention: comfy-kitchen Sol-Attn (``--attn-kernel sol_attn``).

Sol-Attn routes key blocks itself, so FlashVSR's learned block mask is ignored
and the output approximates what the model was trained with. Measured on an
RTX 4070 Ti Super (4K tile): no end-to-end speedup, PSNR-Y ~40 dB against
block_sparse. Optional tuning through environment variables:

  FLASHVSR_SOL_TAU     routing threshold in sigmas (default 1.0; higher = sparser)
  FLASHVSR_SOL_TOPK    keep this fraction of key blocks per query block instead of
                       tau; "match" uses the density of FlashVSR's own block mask
  FLASHVSR_SOL_TAIL    1 (default) adds one pooled term per skipped block;
                       0 drops it (hard sparse, like FlashVSR)
"""

from __future__ import annotations

import os

import torch

_module = None


def _ck():
    global _module
    if _module is None:
        try:
            import comfy_kitchen
        except ImportError as error:
            raise ImportError(
                "--attn-kernel sol_attn requires comfy-kitchen: pip install comfy-kitchen"
            ) from error
        if not comfy_kitchen.sol_attn_is_available(torch.device("cuda")):
            raise RuntimeError("comfy_kitchen.sol_attn is unavailable on this GPU")
        _module = comfy_kitchen
    return _module


def _settings(block_mask: torch.Tensor) -> dict:
    tau = float(os.environ.get("FLASHVSR_SOL_TAU", "1.0"))
    topk = os.environ.get("FLASHVSR_SOL_TOPK", "").strip().lower()
    tail = os.environ.get("FLASHVSR_SOL_TAIL", "1").strip() not in ("0", "")
    if topk == "match":
        ratio = float(block_mask.float().mean())
    else:
        ratio = float(topk) if topk else 0.0
    return {"tau": tau, "topk_ratio": ratio, "tail": tail}


def stream_sol_attention(
    q_windows: torch.Tensor,
    k_windows: torch.Tensor,
    v_windows: torch.Tensor,
    block_mask: torch.Tensor,
) -> torch.Tensor:
    """Window layout [B,H,blocks,tokens,D] in and out; keys may carry a cache prefix."""
    batch, heads, query_blocks, block_tokens, head_dim = q_windows.shape
    key_tokens = k_windows.shape[2] * block_tokens
    query_tokens = query_blocks * block_tokens

    def seq(x, tokens):  # [B,H,N,T,D] -> [B,S,H,D]
        return x.reshape(batch, heads, tokens, head_dim).transpose(1, 2).contiguous()

    output = _ck().sol_attn(
        seq(q_windows, query_tokens),
        seq(k_windows, key_tokens),
        seq(v_windows, key_tokens),
        q_offset=key_tokens - query_tokens,
        **_settings(block_mask),
    )
    return output.transpose(1, 2).reshape(batch, heads, query_blocks, block_tokens, head_dim)
