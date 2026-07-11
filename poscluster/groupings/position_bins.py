"""Equal-width relative position-bin grouping (protocol §3.1 row 2): bin count = C,
matched to the learned-cluster count per configuration. Bin of token i (ordinal)
is floor(C * i / seq), clamped to [0, C-1]."""
from __future__ import annotations

import numpy as np


def position_bins(seq_len: int, C: int):
    i = np.arange(seq_len)
    labels = np.minimum((C * i // seq_len).astype(np.int64), C - 1)
    occ = np.bincount(labels, minlength=C)
    return labels, occ
