"""Phase E residual-stability scalar-formula tests (handoff §11). CPU-only, synthetic."""
import numpy as np
import torch
import pytest

from poscluster.capture.stability_capture import ResidualStabilityCapturer, EPS


def _feed(states):
    """states: list of [seq, hidden] tensors (embedding output first, then each layer
    output). Returns the finalized scalar dict."""
    cap = ResidualStabilityCapturer(0, states[0].shape[0] - 1)
    for s in states:
        cap(None, None, s.unsqueeze(0))          # mimic a [1, seq, hidden] block output
    return cap.finalize()


def test_identical_states_zero_update():
    h = torch.randn(6, 16)
    out = _feed([h, h.clone(), h.clone()])       # embedding + 2 layers, all identical
    assert torch.allclose(out["absolute_update"], torch.zeros(2, 6), atol=1e-6)
    assert torch.allclose(out["relative_update"], torch.zeros(2, 6), atol=1e-6)
    assert torch.allclose(out["direction_change"], torch.zeros(2, 6), atol=1e-5)
    assert torch.allclose(out["net_displacement"], torch.zeros(6), atol=1e-6)


def test_pure_rescaling_zero_direction_nonzero_magnitude():
    h = torch.randn(5, 32).abs() + 0.5
    out = _feed([h, 2.0 * h])                     # 1 layer: output = 2*input
    assert torch.allclose(out["direction_change"][0], torch.zeros(5), atol=1e-5)   # same direction
    assert (out["absolute_update"][0] > 1e-3).all()                                # magnitude changed
    assert torch.allclose(out["relative_update"][0], torch.ones(5), atol=1e-4)     # ||h||/||h|| = 1


def test_pure_rotation_gives_direction_change():
    n, d = 5, 2                                    # 2-D so a 90° rotation is fully orthogonal
    h = torch.randn(n, d)
    r = torch.stack([-h[:, 1], h[:, 0]], dim=1)    # 90° rotation -> cos == 0
    out = _feed([h, r])
    assert torch.allclose(out["direction_change"][0], torch.ones(n), atol=1e-4)    # cos ~ 0
    assert torch.allclose(out["output_norm"][0], out["input_norm"][0], atol=1e-4)  # norm preserved


def test_zero_norm_handling_no_nan():
    h0 = torch.zeros(4, 8)
    h1 = torch.randn(4, 8)
    out = _feed([h0, h1, torch.zeros(4, 8)])
    for k, v in out.items():
        assert torch.isfinite(v).all(), k


def test_online_path_equals_offline_and_inequality():
    torch.manual_seed(0)
    states = [torch.randn(7, 16) for _ in range(6)]      # embedding + 5 layers
    out = _feed(states)
    offline_cum = sum((states[i + 1] - states[i]).norm(dim=-1) for i in range(5))
    assert torch.allclose(out["cumulative_path_length"], offline_cum, atol=1e-4)
    net = (states[-1] - states[0]).norm(dim=-1)
    assert torch.allclose(out["net_displacement"], net, atol=1e-4)
    assert (out["net_displacement"] <= out["cumulative_path_length"] + 1e-4).all()   # triangle ineq


def test_path_efficiency_in_unit_interval():
    torch.manual_seed(1)
    states = [torch.randn(10, 24) for _ in range(8)]
    out = _feed(states)
    assert (out["path_efficiency"] >= -1e-6).all() and (out["path_efficiency"] <= 1.0 + 1e-4).all()


def test_deterministic_rerun():
    torch.manual_seed(2)
    states = [torch.randn(6, 16) for _ in range(4)]
    a = _feed([s.clone() for s in states]); b = _feed([s.clone() for s in states])
    for k in a:
        assert torch.equal(a[k], b[k])


def test_scalar_shapes_layers_by_tokens():
    states = [torch.randn(9, 16) for _ in range(6)]      # embedding + 5 layers, 9 tokens
    out = _feed(states)
    assert out["relative_update"].shape == (5, 9)        # [n_layers, n_ctx]
    assert out["net_displacement"].shape == (9,)
