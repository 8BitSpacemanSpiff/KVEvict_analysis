"""The four key spaces for geometry analysis (handoff §9.1) and offline pre-RoPE
reconstruction by inverting stored post-RoPE keys.

RoPE is an orthogonal, position-dependent rotation `k_post = R(pos)·k_pre`, so
`k_pre = R(pos)^{-1}·k_post = apply_rope(k_post, −pos)` (cos even, sin odd). The only
error is bfloat16 quantization of the stored post-RoPE keys (round-trip err ~2e-6;
see docs/RECOVERED_TENSOR_SCHEMA.md). All analysis is float32.
"""
from __future__ import annotations

import numpy as np
import torch

from ..capture.rope import RopeConfig, apply_rope

SPACES = ("pre_raw", "post_raw", "pre_centered", "post_centered")


def invert_rope(post_keys: torch.Tensor, abs_positions: torch.Tensor, rc: RopeConfig) -> torch.Tensor:
    """Reconstruct pre-RoPE keys from post-RoPE keys at absolute positions."""
    return apply_rope(post_keys.float(), -abs_positions.to(torch.float32), rc)


def key_spaces(post_rope, context_token_start: int, rc: RopeConfig) -> dict:
    """Return the four key spaces as float32 numpy [n, d] arrays.

    post_rope: [n, d] (torch or numpy). Absolute RoPE position of token i =
    context_token_start + i (context tokens are contiguous in the prompt).
    """
    post = torch.as_tensor(np.asarray(post_rope), dtype=torch.float32)
    n = post.shape[0]
    abs_pos = torch.arange(context_token_start, context_token_start + n, dtype=torch.float32)
    pre = invert_rope(post, abs_pos, rc)

    def centre(K: torch.Tensor) -> torch.Tensor:
        return K - K.mean(dim=0, keepdim=True)

    return {
        "pre_raw": pre.numpy(),
        "post_raw": post.numpy(),
        "pre_centered": centre(pre).numpy(),
        "post_centered": centre(post).numpy(),
    }


def mean_and_axis(K: np.ndarray):
    """Return (mu, axis) where mu = mean key, axis = mu/||mu|| (handoff §9.1)."""
    mu = np.asarray(K, dtype=np.float64).mean(axis=0)
    nrm = np.linalg.norm(mu)
    axis = mu / nrm if nrm > 0 else np.zeros_like(mu)
    return mu, axis
