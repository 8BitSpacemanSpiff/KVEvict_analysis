"""Drive a single-forward capture of pre-/post-RoPE keys for a Llama model.

Runs one prefill forward pass (no generation, no cache) over a prompt with the
`capture_keys` context active, extracts the requested native KV heads, and
serializes them. Capture uses the eager attention backend (config example §7);
scientific tensors are equivalent to the intended inference path for the key
states, which are produced before the attention interface is selected.
"""
from __future__ import annotations

import functools
from typing import Optional

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import contextlib

from ..utils.hashing import sha256_json, sha256_tensor, sha256_text
from .eager_chunked import chunked_eager
from .hooks import capture_keys
from .rope import RopeConfig
from .schema import build_metadata
from .writer import write_capture


def load_model_and_tokenizer(model_id: str, dtype=torch.bfloat16, device="cuda", revision=None,
                             attn_implementation="eager"):
    """Load model+tokenizer for capture.

    NOTE on attn_implementation: captured keys are NOT backend-invariant beyond
    layer 0 — deeper-layer keys depend on hidden_states, which accumulate small
    eager-vs-sdpa numerical differences (amplified by bf16). eager OOMs on long
    (16k) prompts. The backend for the frozen G0 capture is a researcher decision
    (see docs/ESCALATION_attention_backend.md); this parameter carries it.
    """
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        revision=revision,
        attn_implementation=attn_implementation,
    ).to(device)
    model.eval()
    return model, tok


def resolved_revision(model) -> str:
    return getattr(model.config, "_commit_hash", None) or "unknown"


@torch.no_grad()
def capture_document(
    model,
    tokenizer,
    text: str,
    *,
    document_id: str,
    domain: str,
    length_bucket: str,
    layers: list[int],
    kv_heads: list[int],
    out_dir: str,
    git_commit: str,
    config_hash: str,
    device: str = "cuda",
    max_tokens: Optional[int] = None,
    attn_chunk_size: int = 2048,
) -> tuple[dict, dict]:
    """Capture and serialize one document. Returns (metadata, raw_captures).

    raw_captures[layer] = {'pre': T[1,Hkv,seq,hd], 'post': T[1,Hkv,seq,hd]} (cpu),
    kept in memory for self-tests; the on-disk file holds only requested heads.
    """
    enc = tokenizer(text, return_tensors="pt", truncation=max_tokens is not None, max_length=max_tokens)
    input_ids = enc["input_ids"].to(device)
    seq_len = input_ids.shape[1]
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)

    # For eager, use the query-chunked (bit-identical) implementation so long
    # prompts (16k) fit in memory; other backends run as-is.
    is_eager = getattr(model.config, "_attn_implementation", "eager") == "eager"
    attn_ctx = chunked_eager(attn_chunk_size) if is_eager else contextlib.nullcontext()
    with attn_ctx, capture_keys(model, layers) as caps:
        model(input_ids=input_ids, position_ids=position_ids, use_cache=False)

    # extract requested native KV heads: [seq, head_dim] per (layer, head, stage)
    tensors_by_lh: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
    for l in layers:
        pre = caps[l]["pre"][0]  # [Hkv, seq, hd]
        post = caps[l]["post"][0]
        for h in kv_heads:
            tensors_by_lh[(l, h)] = {
                "pre_rope": pre[h].contiguous(),
                "post_rope": post[h].contiguous(),
            }

    token_ids_cpu = input_ids[0].detach().to("cpu").to(torch.int64)
    positions_cpu = position_ids[0].detach().to("cpu").to(torch.int64)
    aux = {"token_ids": token_ids_cpu, "position_ids": positions_cpu}

    cfg = model.config
    rc = RopeConfig.from_model_config(cfg)
    text_sha = sha256_text(text)
    token_ids_sha = sha256_tensor(token_ids_cpu)

    def _meta(tensor_sha: str) -> dict:
        return build_metadata(
            document_id=document_id,
            domain=domain,
            requested_length_bucket=length_bucket,
            actual_token_count=seq_len,
            model_id=cfg.name_or_path,
            model_revision=resolved_revision(model),
            transformers_version=transformers.__version__,
            dtype=str(next(model.parameters()).dtype).replace("torch.", ""),
            attn_implementation=getattr(cfg, "_attn_implementation", "eager"),
            analysis_dtype="float32",
            layers=list(layers),
            kv_heads=list(kv_heads),
            rope_theta=rc.rope_theta,
            rope_scaling=rc.rope_scaling or {},
            num_attention_heads=cfg.num_attention_heads,
            num_key_value_heads=cfg.num_key_value_heads,
            head_dim=rc.head_dim,
            text_sha256=text_sha,
            token_ids_sha256=token_ids_sha,
            tensor_sha256=tensor_sha,
            git_commit=git_commit,
            config_hash=config_hash,
        )

    metadata = write_capture(out_dir, tensors_by_lh, aux, _meta)
    return metadata, caps
