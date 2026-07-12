"""Early-anchor capture-module tests: context-prefix vs true prompt-sink exclusion,
shapes, finiteness. CPU-only (no model)."""
import numpy as np
import pytest

from poscluster.capture.early_anchor_capture import _head_scalars, PER_HEAD, rankpct


def test_context_prefix4_differs_from_prompt_sink4_when_cs_gt_4():
    """With context starting at cs=6 and the TRUE sinks at absolute positions 0-3,
    context-prefix exclusion (first 4 context tokens) must differ from prompt-sink
    exclusion (absolute 0-3)."""
    rng = np.random.default_rng(0)
    N, d, cs, ce = 20, 8, 6, 15                       # context = abs positions 6..15 (n_ctx=10)
    kfull = rng.standard_normal((N, d)) + np.array([2.0] + [0] * (d - 1))
    kfull[:4] = np.array([0.0, 300.0] + [0] * (d - 2))  # TRUE sinks at abs 0-3 (orthogonal outliers)
    scal, diag = _head_scalars(kfull, cs, ce)
    # the prompt-anchor (all) is corrupted by the abs sinks; excluding abs 0-3 recovers it
    assert diag["prompt_anchor_cos_all_vs_no_sink4"] < 0.9
    # context-prefix exclusion (first 4 CONTEXT tokens) does NOT touch the abs sinks
    # -> its percentile arm differs from the prompt-sink arm
    cp = scal["euclidean_percentile_no_context_prefix4"]
    ps = scal["euclidean_percentile_prompt_anchor_no_sink4"]
    assert cp.shape == ps.shape == (ce - cs + 1,)
    assert not np.allclose(cp, ps)                    # the two exclusions are genuinely different


def test_head_scalars_keys_and_shapes():
    rng = np.random.default_rng(1)
    N, d, cs, ce = 30, 16, 5, 24
    kfull = rng.standard_normal((N, d))
    scal, diag = _head_scalars(kfull, cs, ce)
    n_ctx = ce - cs + 1
    for k in ["euclidean_percentile_all", "angular_percentile_no_context_prefix4",
              "euclidean_percentile_prompt_anchor_all", "angular_percentile_prompt_anchor_no_sink4",
              "pre_rope_key_norm"]:
        assert scal[k].shape == (n_ctx,) and np.isfinite(scal[k]).all()
    for m in PER_HEAD:
        if m.startswith("received_mass"):
            continue                                  # filled from the recorder, not _head_scalars
        assert m in scal
    assert set(diag) >= {"cone", "prompt_anchor_cos_all_vs_no_sink4", "anchor_cos_all_vs_no_context_prefix4"}


def test_percentiles_in_unit_interval():
    rng = np.random.default_rng(2)
    scal, _ = _head_scalars(rng.standard_normal((40, 12)), 2, 39)
    for k, v in scal.items():
        if "percentile" in k:
            assert v.min() > 0 and v.max() <= 1.0 + 1e-6
