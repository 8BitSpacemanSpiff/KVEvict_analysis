"""Position scaling intervention (protocol §2.4.3, handoff §9.3).

p'_i = factor * p_i (factor=2 by default), which systematically changes the
relative rotary phase separation while preserving position order. Confirm the
resulting indices are supported by the model's rotary domain; if a modulo-safe
substitution is required, STOP and document it before running G0 (do not silently
approximate — handoff §9.3, §20).
"""
from __future__ import annotations

import numpy as np


class PositionScalingUnsupported(RuntimeError):
    """Raised when scaled positions exceed the model's supported rotary domain."""


def scale_positions(positions: np.ndarray, factor: int, max_position_embeddings: int) -> dict:
    positions = np.asarray(positions)
    new_positions = positions * int(factor)
    max_scaled = int(new_positions.max()) if new_positions.size else 0
    if max_scaled >= max_position_embeddings:
        raise PositionScalingUnsupported(
            f"scaled max position {max_scaled} >= model max_position_embeddings "
            f"{max_position_embeddings}; a modulo-safe substitution must be defined and "
            f"documented before G0 (handoff §9.3)."
        )
    return {
        "scheme": "scaling",
        "factor": int(factor),
        "new_positions": new_positions,
        "max_scaled_position": max_scaled,
        "within_domain": True,
    }
