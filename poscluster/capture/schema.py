"""Capture metadata schema (handoff §8.5)."""
from __future__ import annotations

CAPTURE_SCHEMA_VERSION = "1.0"


def build_metadata(
    *,
    document_id: str,
    domain: str,
    requested_length_bucket: str,
    actual_token_count: int,
    model_id: str,
    model_revision: str,
    transformers_version: str,
    dtype: str,
    attn_implementation: str,
    analysis_dtype: str,
    layers: list[int],
    kv_heads: list[int],
    rope_theta: float,
    rope_scaling: dict,
    num_attention_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    text_sha256: str,
    token_ids_sha256: str,
    tensor_sha256: str,
    git_commit: str,
    config_hash: str,
) -> dict:
    return {
        "schema_version": CAPTURE_SCHEMA_VERSION,
        "document_id": document_id,
        "domain": domain,
        "requested_length_bucket": requested_length_bucket,
        "actual_token_count": actual_token_count,
        "model_id": model_id,
        "model_revision": model_revision,
        "transformers_version": transformers_version,
        "dtype": dtype,
        "attn_implementation": attn_implementation,
        "analysis_dtype": analysis_dtype,
        "layers": layers,
        "kv_heads": kv_heads,
        "rope_theta": rope_theta,
        "rope_scaling": rope_scaling or {},
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "text_sha256": text_sha256,
        "token_ids_sha256": token_ids_sha256,
        "tensor_sha256": tensor_sha256,
        "git_commit": git_commit,
        "config_hash": config_hash,
    }


def tensor_name(layer: int, head: int, stage: str) -> str:
    """e.g. layer_02/head_00/pre_rope (handoff §8.4)."""
    assert stage in ("pre_rope", "post_rope")
    return f"layer_{layer:02d}/head_{head:02d}/{stage}"
