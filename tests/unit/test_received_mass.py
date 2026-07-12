"""Received-attention-mass recorder tests (Early-Established Anchor §4, §6). CPU-only."""
import numpy as np
import torch
import pytest

from poscluster.capture.received_mass import ReceivedMassRecorder


def _feed(rec, layer, aw, chunk):
    """Feed a full [1,Hq,N,N] weight matrix to the recorder in query chunks."""
    N = aw.shape[2]
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        rec.record(layer, aw[:, :, start:end, :], start, end)


def test_inclusive_equals_column_sum():
    Hq, Hkv, N = 8, 4, 40
    aw = torch.rand(1, Hq, N, N)
    rec = ReceivedMassRecorder([0], Hq, Hkv, N, "cpu")
    _feed(rec, 0, aw, chunk=7)                         # chunking must not change the result
    assert torch.allclose(rec.inclusive[0], aw[0].sum(dim=1), atol=1e-5)


def test_diag_and_odd_even():
    Hq, Hkv, N = 4, 2, 30
    aw = torch.rand(1, Hq, N, N)
    rec = ReceivedMassRecorder([0], Hq, Hkv, N, "cpu")
    _feed(rec, 0, aw, chunk=8)
    assert torch.allclose(rec.diag[0], torch.diagonal(aw[0], dim1=1, dim2=2), atol=1e-5)
    assert torch.allclose(rec.odd[0] + rec.even[0], rec.inclusive[0], atol=1e-5)
    # odd = sum over odd query indices
    odd_ref = aw[0, :, 1::2, :].sum(dim=1)
    assert torch.allclose(rec.odd[0], odd_ref, atol=1e-5)


def test_gqa_aggregation_sums_groups():
    Hq, Hkv, N = 8, 2, 20                              # group = 4
    rec = ReceivedMassRecorder([0], Hq, Hkv, N, "cpu")
    rec.inclusive[0] = torch.arange(Hq * N, dtype=torch.float32).view(Hq, N)
    kv = rec.to_kv_heads(rec.inclusive)[0]
    assert kv.shape == (Hkv, N)
    # kv head 0 = sum of query heads 0..3
    assert torch.allclose(kv[0], rec.inclusive[0][:4].sum(dim=0))
    assert torch.allclose(kv[1], rec.inclusive[0][4:].sum(dim=0))


def test_chunk_invariance():
    Hq, Hkv, N = 4, 2, 50
    aw = torch.rand(1, Hq, N, N)
    outs = []
    for chunk in (1, 7, 50):
        rec = ReceivedMassRecorder([0], Hq, Hkv, N, "cpu")
        _feed(rec, 0, aw, chunk)
        outs.append(rec.inclusive[0].clone())
    assert torch.allclose(outs[0], outs[1], atol=1e-5) and torch.allclose(outs[1], outs[2], atol=1e-5)


def test_non_target_layer_ignored():
    rec = ReceivedMassRecorder([2], 4, 2, 10, "cpu")
    rec.record(5, torch.rand(1, 4, 10, 10), 0, 10)     # layer 5 not a target -> no error, no buffer
    assert 5 not in rec.inclusive
