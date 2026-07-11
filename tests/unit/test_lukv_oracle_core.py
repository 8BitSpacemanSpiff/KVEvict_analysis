"""Unit tests for the true LU-KV oracle core (Eq. 4 components), CPU-only.

Validate the query-chunked max-future-attention and the W_O-projected value norm
against brute-force references on tiny tensors, including chunk-invariance.
"""
import math

import torch

from poscluster.oracle.lukv_oracle import max_future_attention, projected_value_norm


def _brute_max_future_attention(q, k, future_window=None):
    b, h, seq, d = q.shape
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(d)
    j = torch.arange(seq)
    causal = j.unsqueeze(0) > j.unsqueeze(1)              # [query, key]; key>query -> mask
    scores = scores.masked_fill(causal.view(1, 1, seq, seq), float("-inf"))
    A = torch.softmax(scores, dim=-1)                     # [b,h,query,key]
    diag = (j.unsqueeze(0) == j.unsqueeze(1)).view(1, 1, seq, seq)
    A = A.masked_fill(diag, 0.0)
    if future_window is not None:
        too_far = (j.unsqueeze(1) - j.unsqueeze(0)) > future_window   # query - key
        A = A.masked_fill(too_far.view(1, 1, seq, seq), 0.0)
    return A.max(dim=2).values                            # max over query -> [b,h,key]


def test_max_future_attention_matches_bruteforce_and_is_chunk_invariant():
    torch.manual_seed(0)
    q = torch.randn(1, 3, 40, 8)
    k = torch.randn(1, 3, 40, 8)
    ref = _brute_max_future_attention(q, k)
    for chunk in (40, 16, 7, 1):
        got = max_future_attention(q, k, query_chunk=chunk)
        assert torch.allclose(got, ref, atol=1e-5), (chunk, (got - ref).abs().max())


def test_max_future_attention_future_window():
    torch.manual_seed(1)
    q = torch.randn(1, 2, 24, 8)
    k = torch.randn(1, 2, 24, 8)
    ref = _brute_max_future_attention(q, k, future_window=5)
    got = max_future_attention(q, k, query_chunk=7, future_window=5)
    assert torch.allclose(got, ref, atol=1e-5)


def test_last_token_has_zero_future_attention():
    torch.manual_seed(2)
    q = torch.randn(1, 1, 10, 4)
    k = torch.randn(1, 1, 10, 4)
    got = max_future_attention(q, k, query_chunk=4)
    assert got[0, 0, -1].item() == 0.0  # no future query attends to the last token


def test_projected_value_norm_matches_manual():
    torch.manual_seed(3)
    b, n_kv, seq, d = 1, 1, 3, 2
    n_heads, n_groups = 2, 2                # 2 query heads share the 1 KV head
    hidden = 4
    values = torch.randn(b, n_kv, seq, d)
    W = torch.randn(hidden, n_heads * d)    # o_proj weight
    got = projected_value_norm(values, W, n_heads, n_groups)  # [b, n_heads, seq]
    # manual
    for hh in range(n_heads):
        Wblk = W[:, hh * d:(hh + 1) * d]     # [hidden, d]
        for j in range(seq):
            v = values[0, 0, j]              # KV head 0
            expect = (Wblk @ v).norm().item()
            assert abs(got[0, hh, j].item() - expect) < 1e-5
