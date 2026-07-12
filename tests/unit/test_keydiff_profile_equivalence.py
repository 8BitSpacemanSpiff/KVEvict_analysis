"""A4 KeyDiff scoring must equal the pinned upstream KeyDiffPress (amendment G1A
§15 A4, §20). No new approximation. CPU-only."""
import numpy as np
import torch
import pytest

from poscluster.groupings.allocators import keydiff_scores

kvpress = pytest.importorskip("kvpress")
from kvpress.presses.keydiff_press import KeyDiffPress  # noqa: E402


def _upstream_scores(keys_bhsd: torch.Tensor) -> torch.Tensor:
    """Call the upstream score() exactly (it only uses `keys`)."""
    press = KeyDiffPress()
    return press.score(module=None, hidden_states=None, keys=keys_bhsd,
                       values=None, attentions=None, kwargs={})


def test_single_head_matches_upstream():
    torch.manual_seed(0)
    for _ in range(20):
        seq = int(np.random.randint(4, 64))
        d = int(np.random.choice([8, 16, 32, 128]))
        keys = torch.randn(1, 1, seq, d)
        up = _upstream_scores(keys)[0, 0].numpy()           # [seq]
        mine = keydiff_scores(keys[0, 0].numpy())           # [seq]
        assert np.allclose(mine, up, atol=1e-5, rtol=1e-4), (seq, d)


def test_multi_head_each_slice_matches_upstream():
    torch.manual_seed(1)
    b, h, seq, d = 2, 4, 30, 16
    keys = torch.randn(b, h, seq, d)
    up = _upstream_scores(keys).numpy()                     # [b,h,seq]
    for bi in range(b):
        for hi in range(h):
            mine = keydiff_scores(keys[bi, hi].numpy())
            assert np.allclose(mine, up[bi, hi], atol=1e-5, rtol=1e-4)


def test_scores_in_valid_cosine_range():
    torch.manual_seed(2)
    keys = torch.randn(50, 32).numpy()
    s = keydiff_scores(keys)
    assert np.all(s <= 1.0 + 1e-6) and np.all(s >= -1.0 - 1e-6)
