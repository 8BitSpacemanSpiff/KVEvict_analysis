"""Phase I blockwise-eviction invariant tests (spec §6). CPU-only, synthetic."""
import numpy as np
import torch
import pytest

from poscluster.simbin_style.eviction_cache import (
    RecentEvictor, KeyDiffEvictor, SimBinEvictor, SimBinRunningMeanEvictor)


def _keys(H, cur, d, seed=0):
    return torch.tensor(np.random.default_rng(seed).standard_normal((H, cur, d)), dtype=torch.float32)


@pytest.mark.parametrize("Ev", [RecentEvictor, KeyDiffEvictor, SimBinEvictor])
def test_budget_and_protection_invariants(Ev):
    H, cur, d, budget = 8, 500, 16, 200
    ev = Ev(1, n_sink=4, n_recent=128)
    keys = _keys(H, cur, d)
    positions = np.arange(cur)
    keep = ev._keep_indices(0, keys, positions, budget)
    assert len(keep) == budget                                  # exact budget conservation
    keep_set = set(keep.tolist())
    assert all(p in keep_set for p in range(4))                 # sinks never evicted
    assert all(p in keep_set for p in range(cur - 128, cur))    # recent 128 never evicted


def test_recent_keeps_most_recent():
    ev = RecentEvictor(1, n_sink=4, n_recent=8)
    keep = ev._keep_indices(0, _keys(2, 60, 8), np.arange(60), budget=20)
    ks = set(keep.tolist())
    assert all(p in ks for p in range(4)) and all(p in ks for p in range(52, 60))
    # remaining budget filled from the most-recent non-protected tokens
    assert max(set(range(60)) - ks) < 52


def test_keydiff_keeps_high_score():
    H, cur, d = 4, 40, 8
    keys = _keys(H, cur, d, 1)
    ev = KeyDiffEvictor(1, n_sink=0, n_recent=0)
    keep = ev._keep_indices(0, keys, np.arange(cur), budget=20)
    U = keys / keys.norm(dim=-1, keepdim=True)
    a = U.mean(1); a = a / a.norm(dim=-1, keepdim=True)
    score = (-(U * a.unsqueeze(1)).sum(-1)).mean(0).numpy()
    assert set(keep.tolist()) == set(np.argsort(score)[::-1][:20].tolist())   # top-score kept


def test_simbin_oldest_within_bin_and_determinism():
    H, cur, d, budget = 4, 300, 16, 120
    ev = SimBinEvictor(1, n_sink=0, n_recent=0, seed=0)
    keys = _keys(H, cur, d, 2); pos = np.arange(cur)
    k1 = ev._keep_indices(0, keys, pos, budget)
    k2 = SimBinEvictor(1, n_sink=0, n_recent=0, seed=0)._keep_indices(0, keys, pos, budget)
    assert np.array_equal(np.sort(k1), np.sort(k2))             # deterministic
    assert len(k1) == budget
    # within any bin, an evicted token is older than the youngest kept token of that bin
    from poscluster.simbin_style.hyperplanes import num_bits_for_length
    Kc = (keys - keys.mean(1, keepdim=True)).permute(1, 0, 2).reshape(cur, H * d)
    bits = num_bits_for_length(cur, "primary")
    Hpl = ev._hyperplanes(H * d, bits, keys.device)
    b = (Kc @ Hpl >= 0).to(torch.int64)
    labels = (b * (1 << torch.arange(bits))).sum(1).numpy()
    kept = set(k1.tolist()); evicted = set(range(cur)) - kept
    for b in np.unique(labels):
        members = np.nonzero(labels == b)[0]
        ev_m = [m for m in members if m in evicted]; kp_m = [m for m in members if m in kept]
        if ev_m and kp_m:
            assert max(ev_m) <= max(kp_m)                       # evicted are the oldest (smallest pos)


class _FC:
    def __init__(self, k, v):
        self.key_cache = [k.clone()]
        self.value_cache = [v.clone()]


@pytest.mark.parametrize("l_mode", ["candidate", "retained", "processed"])
def test_running_mean_evictor_invariants_and_determinism(l_mode):
    H, n, d, budget = 8, 700, 16, 400
    K = torch.tensor(np.random.default_rng(3).standard_normal((1, H, n, d)), dtype=torch.float32)
    a = SimBinRunningMeanEvictor(1, n_sink=4, n_recent=128, seed=0, l_mode=l_mode); a.reset(1)
    ca = _FC(K, K); a.apply(ca, budget)
    assert ca.key_cache[0].shape[2] == budget                   # exact budget
    pos = set(a.pos[0].tolist())
    assert set(range(4)).issubset(pos) and set(range(n - 128, n)).issubset(pos)  # sink+recent
    b = SimBinRunningMeanEvictor(1, n_sink=4, n_recent=128, seed=0, l_mode=l_mode); b.reset(1)
    cb = _FC(K, K); b.apply(cb, budget)
    assert np.array_equal(np.sort(a.pos[0]), np.sort(b.pos[0]))  # deterministic


def test_running_mean_first_event_matches_prev_then_diverges():
    """Blockwise: event 0 identical to the candidate-mean evictor; a later event differs."""
    from poscluster.experiments.simbin_meanfix_check import _simulate_trace, _first_divergence
    H, n, d, budget = 8, 700, 16, 400
    K = torch.tensor(np.random.default_rng(4).standard_normal((H, n, d)), dtype=torch.float32)
    tp = _simulate_trace(SimBinEvictor(1, 4, 128, seed=0), K, K, budget)
    tf = _simulate_trace(SimBinRunningMeanEvictor(1, 4, 128, seed=0, l_mode="candidate"), K, K, budget)
    assert np.array_equal(tp[0]["labels"], tf[0]["labels"])     # event 0 identical (candidate bootstrap)
    div = _first_divergence(tp, tf)
    assert div["event"] is not None and div["event"] >= 1       # diverges once the carried mean kicks in
