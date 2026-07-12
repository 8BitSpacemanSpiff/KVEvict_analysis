"""Phase F.1 §3-§4 — causal RoPE / content interventions on the primary SimBin space.

All interventions reuse the reconstructed pre-RoPE keys and the SAME frozen
hyperplanes. Position manipulations re-apply RoPE at modified positions; the mean is
RECOMPUTED after each intervention (matching the SimBin algorithm), with an
original-mean-frozen sensitivity variant for the two decisive interventions.

  I0 pre-RoPE (uncentred)         I1 post-RoPE (uncentred)      I2 centred post-RoPE (PRIMARY)
  I3 permute position IDs         I4 scale position IDs         I5 global position offset (self-test)
  content_perm: permute pre-RoPE key vectors across slots, keep positions
"""
from __future__ import annotations

import numpy as np
import torch

from ..capture.rope import RopeConfig, apply_rope
from ..interventions.permutation import permute_positions
from ..interventions.scaling import scale_positions
from ..interventions.global_offset import offset_positions
from ..simbin_style.hyperplanes import hash_codes


def _centre(K):
    K = np.asarray(K, dtype=np.float64)
    return K - K.mean(axis=0, keepdims=True)


def _rope(pre: np.ndarray, positions: np.ndarray, rc: RopeConfig) -> np.ndarray:
    t = torch.as_tensor(np.asarray(pre), dtype=torch.float32)
    p = torch.as_tensor(np.asarray(positions), dtype=torch.float32)
    return apply_rope(t, p, rc).numpy()


def intervention_labels(pre: np.ndarray, post: np.ndarray, abs_pos: np.ndarray,
                        H: np.ndarray, rc: RopeConfig, seed: int, max_pos: int) -> dict:
    """Return {intervention: labels} for I0-I5 + content_perm (+ frozen-mean sensitivity
    for the two decisive interventions). All hashed with the same hyperplanes H."""
    frozen_mu = post.mean(axis=0, keepdims=True)          # original (I2) mean, for sensitivity
    out = {
        "I0_pre_rope": hash_codes(np.asarray(pre, dtype=np.float64), H),         # uncentred
        "I1_post_rope": hash_codes(np.asarray(post, dtype=np.float64), H),       # uncentred
        "I2_centred_post_rope": hash_codes(_centre(post), H),                    # PRIMARY
    }
    # I3 permute position ids (keys fixed)
    perm = permute_positions(abs_pos, seed)
    post_i3 = _rope(pre, perm["new_positions"], rc)
    out["I3_permute_positions"] = hash_codes(_centre(post_i3), H)
    out["I3_permute_positions_frozenmean"] = hash_codes(post_i3 - frozen_mu, H)
    # I4 scale position ids
    try:
        sc = scale_positions(abs_pos, 2, max_pos)
        post_i4 = _rope(pre, sc["new_positions"], rc)
        out["I4_scale_positions"] = hash_codes(_centre(post_i4), H)
    except Exception:
        out["I4_scale_positions"] = None
    # I5 global offset (self-test)
    post_i5 = _rope(pre, offset_positions(torch.as_tensor(abs_pos), 1000).numpy(), rc)
    out["I5_global_offset"] = hash_codes(_centre(post_i5), H)
    # content permutation: permute pre-RoPE keys across slots, keep positions
    rng = np.random.default_rng(seed ^ 0x5EED)
    cperm = rng.permutation(len(abs_pos))
    post_cp = _rope(np.asarray(pre)[cperm], abs_pos, rc)
    out["content_perm"] = hash_codes(_centre(post_cp), H)
    out["content_perm_frozenmean"] = hash_codes(post_cp - frozen_mu, H)
    return out, {"permutation_sha256": perm["permutation_sha256"]}
