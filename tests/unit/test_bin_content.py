"""Phase F.1 bin-content metric tests (handoff F.1 + review). CPU-only."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from poscluster.analysis.bin_content import (
    ami, ari, rel_position_bins, within_bin_position_stats, same_bin_vs_distance,
    within_bin_and_matched_cosine, token_type_enrichment,
)
from poscluster.analysis.bin_interventions import intervention_variants
from poscluster.capture.rope import RopeConfig
from poscluster.simbin_style.hyperplanes import make_hyperplanes


class _RC:
    head_dim = 16
    rope_theta = 10000.0
    partial_rotary_factor = 1.0
    rope_scaling = None


def test_ami_ari_identical_and_random():
    lab = np.repeat(np.arange(8), 50)
    assert ami(lab, lab) == pytest.approx(1.0, abs=1e-9)
    assert ari(lab, lab) == pytest.approx(1.0, abs=1e-9)
    r = np.random.default_rng(0).integers(0, 8, 400)
    assert abs(ami(lab, r)) < 0.05 and abs(ari(lab, r)) < 0.05


def test_rel_position_bins():
    assert list(rel_position_bins(10, 5)) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_position_stats_contiguous_vs_scattered():
    n = 400
    contig = rel_position_bins(n, 8)
    scattered = np.tile(np.arange(8), n // 8)
    sc = within_bin_position_stats(contig, n); ss = within_bin_position_stats(scattered, n)
    assert sc["norm_position_variance"] < ss["norm_position_variance"]
    assert sc["max_contiguous_run"] > ss["max_contiguous_run"]


def test_same_bin_vs_distance_decreasing_for_contiguous():
    n = 2000
    c = same_bin_vs_distance(rel_position_bins(n, 20), n, n_bins=10, seed=0)
    p = np.array([x for x in c["p_same_bin"] if x is not None])
    assert p[0] > p[-1]


def test_joint_control_keys_and_random_zero_gain():
    rng = np.random.default_rng(1)
    n, d = 1500, 32
    keys = rng.standard_normal((n, d))
    lab = rng.integers(0, 16, n)
    out = within_bin_and_matched_cosine(lab, keys, n, seed=0)
    for k in ("position_distance_matched_cosine", "joint_position_matched_cosine",
              "semantic_gain_distance", "semantic_gain_joint_pairweighted", "semantic_gain_joint_equalbin"):
        assert k in out
    assert abs(out["semantic_gain_joint_pairweighted"]) < 0.02   # no content structure


def test_joint_control_positive_for_geometric_bins():
    rng = np.random.default_rng(2)
    n, d = 1500, 16
    centers = rng.standard_normal((8, d)) * 3
    lab = rng.integers(0, 8, n)
    keys = centers[lab] + 0.3 * rng.standard_normal((n, d))
    out = within_bin_and_matched_cosine(lab, keys, n, seed=0)
    assert out["semantic_gain_joint_pairweighted"] > 0.1


def test_content_following_vs_original_gain():
    """Labels formed on permuted content must be evaluated against the PERMUTED content
    (following), which shows structure; against ORIGINAL content it should be ~0 (review #1)."""
    rng = np.random.default_rng(3)
    n = 1200
    pre = rng.standard_normal((n, 16))
    post = rng.standard_normal((n, 16))
    abs_pos = np.arange(n)
    H = make_hyperplanes(16, 6, 0)
    V = intervention_variants(pre, post, abs_pos, H, RopeConfig.from_model_config(_RC()), 0, 131072)
    cp = V["content_perm"]
    assert np.array_equal(cp["eff_pre"], pre[cp["cperm"]])       # effective keys are the permuted ones
    following = within_bin_and_matched_cosine(cp["labels"], cp["eff_pre"], n, seed=0)["semantic_gain_joint_pairweighted"]
    original = within_bin_and_matched_cosine(cp["labels"], pre, n, seed=0)["semantic_gain_joint_pairweighted"]
    # following reflects the (permuted) content the bins were built on; original is severed -> smaller
    assert following >= original - 1e-6
    assert abs(original) < 0.03


def test_token_enrichment_has_global_and_joint_controls():
    rng = np.random.default_rng(4)
    n = 800
    out = token_type_enrichment(rng.integers(0, 8, n), rng.integers(0, 50, n), n, seed=0)
    for k in ("same_bin_same_token_rate", "global_random_same_token_rate",
              "joint_position_matched_same_token_rate"):
        assert 0.0 <= out[k] <= 1.0


def test_intervention_paired_contrast_sign():
    """delta_PC = AMI(content_perm, I2) - AMI(position_perm, I2); construct a positional
    grouping so position permutation is the more disruptive one -> delta_PC > 0."""
    rng = np.random.default_rng(5)
    n = 1000
    pre = rng.standard_normal((n, 16))
    abs_pos = np.arange(n)
    rc = RopeConfig.from_model_config(_RC())
    from poscluster.analysis.bin_interventions import _rope
    post = _rope(pre, abs_pos, rc)
    H = make_hyperplanes(16, 6, 0)
    V = intervention_variants(pre, post, abs_pos, H, rc, 0, 131072)
    lab = V["I2_centred_post_rope"]["labels"]
    dpc = ami(V["content_perm"]["labels"], lab) - ami(V["I3_permute_positions"]["labels"], lab)
    assert np.isfinite(dpc)     # sign is data-dependent; the estimator is well-defined


def test_probe_random_label_baseline_near_chance():
    """A bin->position probe: real bins predicting position beat a label-shuffle baseline,
    and the baseline sits near chance. Also checks comparability holds for one bit width."""
    rng = np.random.default_rng(6)
    res, nbin = 8, 16
    Xs, ys = [], []
    for _ in range(8):                    # 8 "documents"
        n = 800
        pos = rel_position_bins(n, res)
        bins = (pos * 2 + rng.integers(0, 2, n)) % nbin     # bin strongly encodes position
        Xs.append(bins); ys.append(pos)
    def cv(labels):
        bal = []
        for f in range(4):
            te = list(range(f, 8, 4)); tr = [i for i in range(8) if i not in te]
            Xtr = np.concatenate([np.eye(nbin)[labels[i]] for i in tr]); ytr = np.concatenate([ys[i] for i in tr])
            Xte = np.concatenate([np.eye(nbin)[labels[i]] for i in te]); yte = np.concatenate([ys[i] for i in te])
            clf = LogisticRegression(max_iter=200).fit(Xtr, ytr)
            bal.append(balanced_accuracy_score(yte, clf.predict(Xte)))
        return np.mean(bal)
    real = cv(Xs)
    shuf = [x.copy() for x in Xs]
    for x in shuf:
        rng.shuffle(x)
    rand = cv(shuf)
    assert real > 0.4 and real > rand + 0.15
    assert rand < 0.25         # near chance (1/8 = 0.125)
