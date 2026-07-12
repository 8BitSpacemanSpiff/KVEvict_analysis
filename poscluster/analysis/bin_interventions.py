"""Phase F.1 §3-§4 — causal RoPE / content interventions on the primary SimBin space.

Each intervention returns its bin labels together with the EFFECTIVE pre-RoPE key
array and EFFECTIVE positions it was built from, so downstream semantic/position
measures are evaluated against the correct arrays (F.1 review #1). The mean is
RECOMPUTED after each intervention (matching the SimBin algorithm).

  I0 pre-RoPE (uncentred)      I1 post-RoPE (uncentred)     I2 centred post-RoPE (PRIMARY)
  I3 permute position IDs      I4 scale position IDs        I5 global position offset (self-test)
  content_perm: permute pre-RoPE key vectors across slots, keep positions
"""
from __future__ import annotations

import numpy as np
import torch

from ..capture.rope import RopeConfig, apply_rope
from ..interventions.permutation import permute_positions
from ..interventions.scaling import scale_positions
from ..simbin_style.hyperplanes import hash_codes


def _centre(K):
    K = np.asarray(K, dtype=np.float64)
    return K - K.mean(axis=0, keepdims=True)


def _rope(pre, positions, rc):
    t = torch.as_tensor(np.asarray(pre), dtype=torch.float32)
    p = torch.as_tensor(np.asarray(positions), dtype=torch.float32)
    return apply_rope(t, p, rc).numpy()


def intervention_variants(pre, post, abs_pos, H, rc, seed, max_pos):
    """Return {name: {labels, eff_pre, eff_pos, [cperm]}}. `eff_pre` is the pre-RoPE
    key content actually present at each slot; `eff_pos` the position ID applied."""
    pre = np.asarray(pre, dtype=np.float64)
    post = np.asarray(post, dtype=np.float64)
    abs_pos = np.asarray(abs_pos)

    def ch(K):
        return hash_codes(_centre(K), H)

    V = {
        "I0_pre_rope": {"labels": hash_codes(pre, H), "eff_pre": pre, "eff_pos": abs_pos},
        "I1_post_rope": {"labels": hash_codes(post, H), "eff_pre": pre, "eff_pos": abs_pos},
        "I2_centred_post_rope": {"labels": ch(post), "eff_pre": pre, "eff_pos": abs_pos},
    }
    perm = permute_positions(abs_pos, seed)["new_positions"]
    V["I3_permute_positions"] = {"labels": ch(_rope(pre, perm, rc)), "eff_pre": pre, "eff_pos": perm}
    try:
        sc = scale_positions(abs_pos, 2, max_pos)["new_positions"]
        V["I4_scale_positions"] = {"labels": ch(_rope(pre, sc, rc)), "eff_pre": pre, "eff_pos": sc}
    except Exception:
        V["I4_scale_positions"] = None
    off = abs_pos + 1000
    V["I5_global_offset"] = {"labels": ch(_rope(pre, off, rc)), "eff_pre": pre, "eff_pos": off}
    cperm = np.random.default_rng(seed ^ 0x5EED).permutation(len(abs_pos))
    V["content_perm"] = {"labels": ch(_rope(pre[cperm], abs_pos, rc)),
                         "eff_pre": pre[cperm], "eff_pos": abs_pos, "cperm": cperm}
    return V
