"""Bin occupancy statistics (handoff §11.5). Distinguishes POSSIBLE bins (2^bits)
from NON-EMPTY bins; reports balance (CV, entropy), singletons, and extremes."""
from __future__ import annotations

import numpy as np


def occupancy_stats(labels: np.ndarray, possible_bins: int) -> dict:
    labels = np.asarray(labels)
    n = len(labels)
    counts = np.bincount(labels)
    nonempty = counts[counts > 0]
    G = len(nonempty)
    mean = float(nonempty.mean()) if G else 0.0
    std = float(nonempty.std()) if G else 0.0
    p = nonempty / nonempty.sum() if G else np.array([])
    entropy = float(-(p * np.log(p)).sum()) if G else 0.0
    return {
        "possible_bins": int(possible_bins),
        "nonempty_bins": int(G),
        "empty_fraction": float(1.0 - G / possible_bins) if possible_bins else 0.0,
        "mean_occupancy": mean,
        "std_occupancy": std,
        "cv_occupancy": float(std / mean) if mean > 0 else 0.0,
        "occupancy_entropy": entropy,
        "normalized_entropy": float(entropy / np.log(G)) if G > 1 else 0.0,
        "min_occupancy": int(nonempty.min()) if G else 0,
        "max_occupancy": int(nonempty.max()) if G else 0,
        "singleton_bins": int((nonempty == 1).sum()),
    }
