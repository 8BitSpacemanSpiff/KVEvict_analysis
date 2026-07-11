"""Independent RoPE reconstruction and position-aware rotation.

This module reimplements RoPE from the *resolved model configuration* (not by
calling the model's own rotary module), so that it can serve two roles:

1. **Self-test (E0-T3):** recompute the real post-RoPE key from captured
   pre-RoPE keys and compare against the model's genuine post-RoPE output.
2. **Interventions (G0 §2.4):** apply RoPE at *synthetic* positions
   `k~(p') = R_{p'} . k_pre` for permutation / scaling / global-offset.

It mirrors the transformers 4.53.0 Llama math exactly:
  - inv_freq from `default` or `llama3` rope init,
  - cos/sin = cat(freqs, freqs) with attention_scaling,
  - rotate_half convention,
  - q_embed/k_embed = x*cos + rotate_half(x)*sin.

Per handoff §8.5/§9.1 the RoPE base and scaling are NEVER hard-coded here; they
are read from the config dict passed in. All reconstruction arithmetic is FP32.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class RopeConfig:
    """Minimal resolved RoPE configuration, read from the model config."""

    head_dim: int
    rope_theta: float
    partial_rotary_factor: float = 1.0
    rope_scaling: Optional[dict] = None  # None == default rope

    @classmethod
    def from_model_config(cls, cfg) -> "RopeConfig":
        head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        scaling = getattr(cfg, "rope_scaling", None)
        # normalise empty dict to None (protocol treats {} as "no scaling")
        if not scaling:
            scaling = None
        return cls(
            head_dim=int(head_dim),
            rope_theta=float(cfg.rope_theta),
            partial_rotary_factor=float(getattr(cfg, "partial_rotary_factor", 1.0)),
            rope_scaling=scaling,
        )


def compute_inv_freq(rc: RopeConfig, device=None) -> torch.Tensor:
    """Inverse frequencies in FP32, matching transformers default/llama3 init."""
    dim = int(rc.head_dim * rc.partial_rotary_factor)
    base = rc.rope_theta
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float32) / dim)
    )
    if rc.rope_scaling is None:
        return inv_freq

    rope_type = rc.rope_scaling.get("rope_type", rc.rope_scaling.get("type"))
    if rope_type in (None, "default"):
        return inv_freq
    if rope_type != "llama3":
        raise NotImplementedError(
            f"RoPE reconstruction implemented for default/llama3 only; got rope_type={rope_type!r}. "
            "Add and validate the branch before using it in a frozen run (handoff §9)."
        )

    s = rc.rope_scaling
    factor = s["factor"]
    low_freq_factor = s["low_freq_factor"]
    high_freq_factor = s["high_freq_factor"]
    old_context_len = s["original_max_position_embeddings"]

    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor
    wavelen = 2 * math.pi / inv_freq
    inv_freq_llama = torch.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
    smooth_factor = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smoothed = (1 - smooth_factor) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
    is_medium = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
    inv_freq_llama = torch.where(is_medium, smoothed, inv_freq_llama)
    return inv_freq_llama


def cos_sin(positions: torch.Tensor, rc: RopeConfig, attention_scaling: float = 1.0):
    """Return (cos, sin) of shape [seq, head_dim] in FP32 for given positions.

    `attention_scaling` is 1.0 for default and llama3 rope (their init returns
    attention_factor == 1.0); pass through for completeness / other rope types.
    """
    positions = positions.to(torch.float32)
    inv_freq = compute_inv_freq(rc, device=positions.device)  # [dim/2]
    freqs = torch.outer(positions, inv_freq)  # [seq, dim/2]
    emb = torch.cat((freqs, freqs), dim=-1)  # [seq, dim]
    return emb.cos() * attention_scaling, emb.sin() * attention_scaling


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    keys: torch.Tensor,
    positions: torch.Tensor,
    rc: RopeConfig,
    attention_scaling: float = 1.0,
) -> torch.Tensor:
    """Apply RoPE to pre-RoPE `keys` at `positions`.

    keys: [..., seq, head_dim] (FP32 recommended). positions: [seq] (integer-valued).
    Returns post-RoPE keys, same shape/dtype as `keys`.
    """
    c, s = cos_sin(positions, rc, attention_scaling)  # [seq, head_dim]
    c = c.to(keys.dtype)
    s = s.to(keys.dtype)
    # broadcast over any leading (head) dims: keys[..., seq, hd] * c[seq, hd]
    return keys * c + rotate_half(keys) * s
