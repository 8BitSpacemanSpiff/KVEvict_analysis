"""Validate the RoPE reconstruction against transformers' own init functions,
including the llama3 scaling branch that the SmolLM2 dev proxy does NOT exercise
but the scientific target (Llama-3.1-8B-Instruct) does.

This lets us gain confidence in the llama3 code path before gated weights are
available (handoff §9 open item).
"""
import torch
from types import SimpleNamespace

from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from poscluster.capture.rope import RopeConfig, compute_inv_freq, cos_sin, apply_rope, rotate_half


def _llama31_like_config():
    # Mirrors meta-llama/Llama-3.1-8B-Instruct RoPE-relevant fields.
    return SimpleNamespace(
        hidden_size=4096,
        num_attention_heads=32,
        head_dim=128,
        rope_theta=500000.0,
        partial_rotary_factor=1.0,
        rope_scaling={
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
    )


def test_llama3_inv_freq_matches_transformers():
    cfg = _llama31_like_config()
    rc = RopeConfig.from_model_config(cfg)
    ours = compute_inv_freq(rc)
    ref, factor = ROPE_INIT_FUNCTIONS["llama3"](cfg, device=torch.device("cpu"))
    assert torch.allclose(ours, ref, atol=1e-9, rtol=0), (ours - ref).abs().max()
    assert factor == 1.0


def test_default_inv_freq_matches_transformers():
    cfg = SimpleNamespace(
        hidden_size=576, num_attention_heads=9, head_dim=64,
        rope_theta=100000.0, partial_rotary_factor=1.0, rope_scaling=None,
    )
    rc = RopeConfig.from_model_config(cfg)
    ours = compute_inv_freq(rc)
    ref, _ = ROPE_INIT_FUNCTIONS["default"](cfg, device=torch.device("cpu"))
    assert torch.allclose(ours, ref, atol=1e-9, rtol=0)


def test_apply_rope_matches_transformers_llama3():
    """End-to-end: our apply_rope on random keys equals transformers'
    apply_rotary_pos_emb under the llama3 schedule."""
    import transformers.models.llama.modeling_llama as llama
    cfg = _llama31_like_config()
    rc = RopeConfig.from_model_config(cfg)
    seq, hd = 40, 128
    torch.manual_seed(0)
    k = torch.randn(1, 1, seq, hd, dtype=torch.float32)  # [b, heads, seq, hd]
    positions = torch.arange(seq)

    ours = apply_rope(k, positions.to(torch.float32), rc)

    inv_freq, scaling = ROPE_INIT_FUNCTIONS["llama3"](cfg, device=torch.device("cpu"))
    freqs = torch.outer(positions.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = (emb.cos() * scaling)[None, :, :]  # [b, seq, hd]
    sin = (emb.sin() * scaling)[None, :, :]
    _, k_ref = llama.apply_rotary_pos_emb(k, k, cos, sin)  # q ignored
    assert torch.allclose(ours, k_ref, atol=1e-5), (ours - k_ref).abs().max()


def test_rotate_half_involution_sign():
    x = torch.arange(8, dtype=torch.float32).reshape(1, 8)
    r = rotate_half(x)
    # rotate_half(x) = [-x2, x1]; applying twice negates
    assert torch.allclose(rotate_half(r), -x)
