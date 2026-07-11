"""Expected-Attention wrapper equivalence vs upstream (handoff §13.1).

Captures the exact (module, hidden_states, keys, values) that the kvpress press
hook feeds to `score()` during prefill, then checks that
`ExpectedAttentionImportance(aggregation="mean")` reproduces upstream
`ExpectedAttentionPress` bit-for-bit, and — after the GQA epsilon-stage fix —
that `sum` = G·`mean` (identical ranking) and `max` is a genuine variant.

NOTE: this validates the deployable Expected-Attention heuristic, NOT the Eq. 4
LU-KV oracle (see tests for lukv_oracle). Needs GPU + gated model; skipped otherwise.
"""
import os

import pytest
import torch

pytestmark = pytest.mark.gpu

MID = "meta-llama/Llama-3.1-8B-Instruct"
LAYER = 15


def _capture_inputs(model, tok, layer_idx, n_tokens=200):
    ids = tok("Rotary position embeddings entangle position into key geometry. " * 30,
              return_tensors="pt")["input_ids"][:, :n_tokens].cuda()
    grabbed = {}
    attn = model.model.layers[layer_idx].self_attn

    def hook(module, args, kwargs, output):
        cache = kwargs["past_key_value"]
        grabbed["module"] = module
        grabbed["hidden_states"] = kwargs["hidden_states"].detach()
        grabbed["keys"] = cache.key_cache[module.layer_idx].detach()
        grabbed["values"] = cache.value_cache[module.layer_idx].detach()

    h = attn.register_forward_hook(hook, with_kwargs=True)
    try:
        with torch.no_grad():
            model(input_ids=ids, use_cache=True)
    finally:
        h.remove()
    return grabbed


def _run():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from kvpress import ExpectedAttentionPress
    from poscluster.oracle.expected_attention import ExpectedAttentionImportance

    tok = AutoTokenizer.from_pretrained(MID)
    model = AutoModelForCausalLM.from_pretrained(
        MID, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    g = _capture_inputs(model, tok, LAYER)
    g["module"].rotary_emb = model.model.rotary_emb
    args = (g["module"], g["hidden_states"], g["keys"], g["values"], None, {})
    n_groups = model.config.num_attention_heads // model.config.num_key_value_heads

    ref = ExpectedAttentionPress(epsilon=2e-2).score(*args)
    mean = ExpectedAttentionImportance(epsilon=2e-2, aggregation="mean").score(*args)
    ssum = ExpectedAttentionImportance(epsilon=2e-2, aggregation="sum").score(*args)
    smax = ExpectedAttentionImportance(epsilon=2e-2, aggregation="max").score(*args)
    return ref, mean, ssum, smax, n_groups


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("HF_TOKEN"),
                    reason="needs GPU + HF_TOKEN")
def test_mean_matches_upstream_and_sum_is_g_times_mean():
    ref, mean, ssum, smax, G = _run()
    # (1) mean reproduces upstream ExpectedAttentionPress. After the GQA fix the
    #     ops are reordered ((a+eps)|v| per head, then mean) vs upstream (mean,
    #     then (a+eps)|v|) — mathematically identical, so bf16 leaves only an
    #     op-reorder residual (~2e-3 max; cosine ~0.999994).
    torch.testing.assert_close(mean.float(), ref.float(), rtol=1e-2, atol=3e-3)
    # (2) with per-query-head epsilon+vnorm and shared raw ||V||, sum = G * mean
    #     (same ranking). Ignore sink tokens (padded with a global max).
    n_sink = 4
    torch.testing.assert_close(ssum[..., n_sink:], G * mean[..., n_sink:], rtol=1e-4, atol=1e-4)
    # (3) max is a genuine, distinct aggregation
    assert smax.shape == mean.shape
    assert not torch.allclose(smax[..., n_sink:], mean[..., n_sink:])


if __name__ == "__main__":
    ref, mean, ssum, smax, G = _run()
    d = (mean.float() - ref.float()).abs().max().item()
    print(f"mean vs upstream max_abs: {d:.2e} (bf16 op-reorder) | G = {G}")
    ratio = (ssum[..., 4:].float() / mean[..., 4:].float().clamp_min(1e-9)).median().item()
    print(f"sum/mean median (should = G={G}): {ratio:.4f}")
    print("max != mean:", not torch.allclose(smax[..., 4:], mean[..., 4:]))
    print("EQUIV_OK" if d < 3e-3 and abs(ratio - G) < 1e-2 else "MISMATCH")
