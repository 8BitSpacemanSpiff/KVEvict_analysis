"""Oracle wrapper equivalence vs upstream LU-KV (handoff §13.1).

Captures the exact (module, hidden_states, keys, values) that the kvpress press
hook feeds to `score()` during prefill, then checks that
`OracleImportance(aggregation="mean")` reproduces upstream
`ExpectedAttentionPress` bit-for-bit, and that sum/max behave as specified.
Needs GPU + gated model; skipped otherwise.
"""
import os

import pytest
import torch

pytestmark = pytest.mark.gpu

MID = "meta-llama/Llama-3.1-8B-Instruct"
LAYER = 15


def _capture_oracle_inputs(model, tok, layer_idx, n_tokens=200):
    """Return (module, hidden_states, keys, values) as the press hook sees them."""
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
    from poscluster.oracle.lukv_adapter import OracleImportance

    tok = AutoTokenizer.from_pretrained(MID)
    model = AutoModelForCausalLM.from_pretrained(
        MID, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    g = _capture_oracle_inputs(model, tok, LAYER)
    # kvpress base_press attaches the model-level rotary to each attn module
    # (transformers 4.53 LlamaAttention has no rotary_emb of its own).
    g["module"].rotary_emb = model.model.rotary_emb
    args = (g["module"], g["hidden_states"], g["keys"], g["values"], None, {})

    ref = ExpectedAttentionPress(epsilon=2e-2).score(*args)
    mine_mean = OracleImportance(epsilon=2e-2, aggregation="mean").score(*args)
    mine_sum = OracleImportance(epsilon=2e-2, aggregation="sum").score(*args)
    mine_max = OracleImportance(epsilon=2e-2, aggregation="max").score(*args)
    return ref, mine_mean, mine_sum, mine_max, g


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("HF_TOKEN"),
                    reason="needs GPU + HF_TOKEN")
def test_oracle_mean_matches_upstream():
    ref, mine_mean, mine_sum, mine_max, g = _run()
    # (1) mean aggregation reproduces upstream ExpectedAttentionPress EXACTLY —
    #     this is the equivalence requirement (handoff §13.1).
    torch.testing.assert_close(mine_mean, ref, rtol=0, atol=0)
    # (2) sum/max are the protocol's aggregations (§3.4): finite, correct shape,
    #     and genuinely distinct from mean (epsilon is added post-aggregation, so
    #     sum is NOT a pure rescale of mean).
    assert mine_sum.shape == mine_mean.shape == mine_max.shape
    assert torch.isfinite(mine_sum).all() and torch.isfinite(mine_max).all()
    assert not torch.allclose(mine_sum, mine_mean)
    assert not torch.allclose(mine_max, mine_mean)


if __name__ == "__main__":
    ref, mm, ms, mx, g = _run()
    print("keys shape:", tuple(g["keys"].shape), "| module has rotary_emb:", hasattr(g["module"], "rotary_emb"))
    exact = torch.equal(mm, ref)
    print("mean == upstream (exact):", exact,
          "| max_abs_diff:", (mm.float() - ref.float()).abs().max().item())
    print("sum != mean:", not torch.allclose(ms, mm),
          "| max != mean:", not torch.allclose(mx, mm),
          "(epsilon added post-aggregation -> sum is not a rescale of mean)")
    print("ORACLE_EQUIVALENCE_OK" if exact else "MISMATCH")
