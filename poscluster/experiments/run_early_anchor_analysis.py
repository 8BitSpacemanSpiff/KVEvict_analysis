"""Early-Established Anchor Status — frozen analysis (§8-§14). Validation-only, CPU-only.
Joins the early-anchor capture to the G1 decode oracle. No eval, no generation."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import yaml
from joblib import Parallel, delayed
from safetensors.torch import load_file

from ..analysis.early_anchor import (
    spearman, movement_toward_anchor, absorption_controlled, partial_corr_controls, rank_percentile)
from ..analysis.early_anchor import position_basis, _residual_on
from scipy.stats import rankdata
from ..utils.hashing import sha256_json
from ..gates.g1 import _clustered_bootstrap_ci

ORACLE_LAYERS = [2, 8, 15, 22, 29]
DEEP = [15, 22, 29]
E_PRIMARY = "euclidean_percentile_all"
A_PRIMARY = "angular_percentile_all"


def _median_head(t):
    return np.median(t.numpy(), axis=2)                 # [n, L, H] -> [n, L]


def _capture_frequency(caps):
    freq = defaultdict(int)
    for c in caps:
        ids = load_file(os.path.join(c["dir"], "early_anchor.safetensors"))["context_token_ids"].numpy()
        for v in ids:
            freq[int(v)] += 1
    return freq


def _partial_pos(y, x, positions, N):
    Z = position_basis(positions, N)
    ry = _residual_on(rankdata(y, method="average").astype(float), Z)
    rx = _residual_on(rankdata(x, method="average").astype(float), Z)
    d = np.linalg.norm(ry) * np.linalg.norm(rx)
    return float(ry @ rx / d) if d > 0 else float("nan")


def _unit(doc_id, dir_, oracle_dir, freq_log):
    st = load_file(os.path.join(dir_, "early_anchor.safetensors"))
    og = load_file(os.path.join(oracle_dir, "g1.safetensors"))
    if not int((st["context_token_ids"] == og["context_token_ids"]).all()):
        raise RuntimeError(f"context token ids differ {doc_id}")
    n = st["R_euclidean"].shape[0]; L = st["R_euclidean"].shape[1]
    positions = np.arange(n); N = n
    RE = st["R_euclidean"].numpy(); RA = st["R_angular"].numpy()                 # [n, L] context-anchor
    RE_ns = _median_head(st["euclidean_percentile_no_context_prefix4"])
    RE_ps = _median_head(st["euclidean_percentile_prompt_anchor_no_sink4"])
    Mbar = _median_head(st["received_mass_opportunity_normalized"])              # [n, L]
    Modd = _median_head(st["received_mass_odd_opportunity_normalized"])
    Meven = _median_head(st["received_mass_even_opportunity_normalized"])
    cone = st["doc__cone"].numpy().mean(axis=1)                                  # [L] mean over heads
    tok = st["context_token_ids"].numpy()
    xfreq = np.array([freq_log[int(v)] for v in tok])
    oracle = {l: np.max(np.stack([og[f"layer_{l:02d}/head_{h:02d}/oracle_max"].numpy()
                                  for h in [0, 2, 4, 6]]), axis=0) for l in ORACLE_LAYERS}

    recs = []
    # §8 adjacent-layer rank stability (E & A, all & no-sink & prompt-anchor)
    for l in range(L - 1):
        recs.append({"doc": doc_id, "kind": "adj", "pair": l,
                     "rho_E_all": spearman(RE[:, l], RE[:, l + 1]),
                     "rho_A_all": spearman(RA[:, l], RA[:, l + 1]),
                     "rho_E_no_context_prefix4": spearman(RE_ns[:, l], RE_ns[:, l + 1]),
                     "rho_E_prompt_no_sink4": spearman(RE_ps[:, l], RE_ps[:, l + 1]),
                     # §12 one-block absorption (controlled) — Euclidean status
                     "absorption_E": absorption_controlled(Mbar[:, l], movement_toward_anchor(RE[:, l], RE[:, l + 1]),
                                                           RE[:, l], positions, N),
                     "absorption_A": absorption_controlled(Mbar[:, l], movement_toward_anchor(RA[:, l], RA[:, l + 1]),
                                                           RA[:, l], positions, N),
                     # §10 odd/even prefill received-mass split stability
                     "oddeven_stability": spearman(Modd[:, l], Meven[:, l])})
    # §9 early-layer sufficiency (importance labels: received mass @m, and decode oracle @m)
    for m in DEEP:
        Im_mass = Mbar[:, m]
        rec = {"doc": doc_id, "kind": "suff", "m": m,
               "rhoE_0_m_mass": spearman(RE[:, 0], Im_mass), "rhoE_m_m_mass": spearman(RE[:, m], Im_mass),
               "rhoE_2_m_mass": spearman(RE[:, 2], Im_mass),
               "rhoA_0_m_mass": spearman(RA[:, 0], Im_mass), "rhoA_m_m_mass": spearman(RA[:, m], Im_mass)}
        Im_or = oracle[m]
        rec["rhoE_0_m_oracle"] = spearman(RE[:, 0], Im_or); rec["rhoE_m_m_oracle"] = spearman(RE[:, m], Im_or)
        rec["rhoE_2_m_oracle"] = spearman(RE[:, 2], Im_or)
        rec["dsuffE_mass"] = rec["rhoE_0_m_mass"] - rec["rhoE_m_m_mass"]
        rec["dsuffE_oracle"] = rec["rhoE_0_m_oracle"] - rec["rhoE_m_m_oracle"]
        recs.append(rec)
    # §11 frequency association + §13 cone, per layer
    for l in range(L):
        rEI = spearman(RE[:, l], oracle[l]) if l in ORACLE_LAYERS else float("nan")
        rec = {"doc": doc_id, "kind": "layer", "layer": l,
               "freq_vs_RE": spearman(xfreq, RE[:, l]), "freq_vs_RA": spearman(xfreq, RA[:, l]),
               "cone": float(cone[l])}
        if l in ORACLE_LAYERS:
            rec["rho_R_I"] = rEI
            rec["rho_R_I_given_freq"] = partial_corr_controls(RE[:, l], oracle[l], [xfreq])
            rec["rho_R_I_given_freq_pos"] = partial_corr_controls(RE[:, l], oracle[l],
                                                                  [xfreq, positions, positions ** 2, positions ** 3])
        recs.append(rec)
    return recs, {"doc": doc_id, "tok": tok, "RE": RE}      # extra for held-out probe


def _agg(recs, key, **filt):
    sub = [r for r in recs if all(r.get(k) == v for k, v in filt.items())]
    docs = sorted({r["doc"] for r in sub})
    by = defaultdict(list)
    for r in sub:
        v = r.get(key)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            by[r["doc"]].append(v)
    d = [x for x in docs if by[x]]
    return _clustered_bootstrap_ci(by, d, 10000, 0) if d else {"point": None}


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    from ..utils.provenance import require_clean_tree, git_stamp
    allow_dirty = cfg.get("allow_dirty", False)
    require_clean_tree(allow_dirty); stamp = git_stamp(allow_dirty)
    cap_run, oracle_run = cfg["capture_run"], cfg["oracle_run"]
    caps = json.load(open(os.path.join(cap_run, "summary.json")))["captured"]
    orc = {c["document_id"]: c for c in json.load(open(os.path.join(oracle_run, "summary.json")))["captured"]}
    assert set(c["document_id"] for c in caps) == set(orc), "capture/oracle doc mismatch"
    freq = _capture_frequency(caps)
    freq_log = {v: float(np.log(1 + c)) for v, c in freq.items()}

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(cfg["output_dir"], run_id); os.makedirs(out_dir, exist_ok=True)
    results = Parallel(n_jobs=cfg.get("n_jobs", 20), backend="loky")(
        delayed(_unit)(c["document_id"], c["dir"], orc[c["document_id"]]["dir"], freq_log) for c in caps)
    recs = [r for chunk, _ in results for r in chunk]
    extra = {e["doc"]: e for _, e in results}
    docs = sorted({r["doc"] for r in recs})

    n_layers = 1 + max(r["pair"] for r in recs if r["kind"] == "adj")
    # ---- §8 rank stability (E all, primary) ----
    adj_E = {l: _agg(recs, "rho_E_all", kind="adj", pair=l) for l in range(n_layers)}
    adj_A = {l: _agg(recs, "rho_A_all", kind="adj", pair=l) for l in range(n_layers)}
    med_adj_E = float(np.median([adj_E[l]["point"] for l in adj_E]))
    min_adj_E = float(np.min([adj_E[l]["point"] for l in adj_E]))
    if med_adj_E >= 0.70 and min_adj_E >= 0.50:
        verdict_E = "SUPPORTED"
    elif med_adj_E < 0.40:
        verdict_E = "NOT_SUPPORTED"
    else:
        verdict_E = "MIXED"
    med_adj_A = float(np.median([adj_A[l]["point"] for l in adj_A]))
    min_adj_A = float(np.min([adj_A[l]["point"] for l in adj_A]))
    verdict_A = ("SUPPORTED" if med_adj_A >= 0.70 and min_adj_A >= 0.50
                 else "NOT_SUPPORTED" if med_adj_A < 0.40 else "MIXED")

    # ---- §9 sufficiency ----
    suff = {}
    for m in DEEP:
        suff[str(m)] = {
            "rhoE_0_m_mass": _agg(recs, "rhoE_0_m_mass", kind="suff", m=m),
            "rhoE_m_m_mass": _agg(recs, "rhoE_m_m_mass", kind="suff", m=m),
            "dsuffE_mass": _agg(recs, "dsuffE_mass", kind="suff", m=m),
            "rhoE_0_m_oracle": _agg(recs, "rhoE_0_m_oracle", kind="suff", m=m),
            "rhoE_m_m_oracle": _agg(recs, "rhoE_m_m_oracle", kind="suff", m=m),
            "dsuffE_oracle": _agg(recs, "dsuffE_oracle", kind="suff", m=m)}
    # ---- §12 absorption, §10 odd/even gate, §11 freq, §13 cone (per layer / pooled) ----
    absorption = {"E_pooled": _agg(recs, "absorption_E", kind="adj"),
                  "A_pooled": _agg(recs, "absorption_A", kind="adj")}
    oddeven = _agg(recs, "oddeven_stability", kind="adj")
    freq_assoc = {"E_pooled": _agg(recs, "freq_vs_RE", kind="layer"),
                  "A_pooled": _agg(recs, "freq_vs_RA", kind="layer")}
    rho_RI = {"raw": _agg(recs, "rho_R_I", kind="layer"),
              "given_freq": _agg(recs, "rho_R_I_given_freq", kind="layer"),
              "given_freq_pos": _agg(recs, "rho_R_I_given_freq_pos", kind="layer")}
    cone_by_layer = {str(l): _agg(recs, "cone", kind="layer", layer=l) for l in range(n_layers)}

    # ---- §14 middle-vs-edge contrast on adjacent-stability (S_l = adj_E point) ----
    Sl = np.array([adj_E[l]["point"] for l in range(n_layers)])
    # map pair l (l->l+1) to layer ~ l; use layers 8,15,22 (middle) vs 2,29 (edge) via nearest pairs
    def near(x): return Sl[min(x, len(Sl) - 1)]
    C_middle = (near(8) + near(15) + near(22)) / 3 - (near(2) + near(29)) / 2

    # ---- §11 held-out token-identity repeatability (split docs) ----
    held = _heldout_repeatability(extra, docs)

    out = {"phase": "early-established-anchor", "split": "validation", "eval_scored": False,
           "generation": False, "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "capture_run": cap_run, "oracle_run": oracle_run, "n_docs": len(docs), "n_layers": n_layers,
           "rank_stability": {"adjacent_E": adj_E, "adjacent_A": adj_A,
                              "median_adjacent_E": med_adj_E, "min_adjacent_E": min_adj_E,
                              "median_adjacent_A": med_adj_A, "min_adjacent_A": min_adj_A,
                              "verdict_euclidean": verdict_E, "verdict_angular": verdict_A},
           "early_sufficiency": suff, "absorption": absorption, "oddeven_received_mass_stability": oddeven,
           "frequency_association": freq_assoc, "rho_R_importance": rho_RI, "cone_by_layer": cone_by_layer,
           "middle_vs_edge_stability_E": C_middle, "heldout_token_repeatability": held,
           "oracle_split_gate": "UNAVAILABLE: G1 stored aggregated oracle only; needs a generation "
                                "extension (per spec §10). Prefill odd/even mass stability used instead; "
                                "oracle-based sufficiency reported PROVISIONALLY.",
           "config_hash": sha256_json(cfg), "provenance": stamp}
    with open(os.path.join(out_dir, "early_anchor_raw.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump(out, open(os.path.join(out_dir, "early_anchor_summary.json"), "w"), indent=2)
    json.dump({"run_id": run_id, "capture_run": cap_run, "oracle_run": oracle_run, **stamp,
               "config_hash": out["config_hash"]}, open(os.path.join(out_dir, "provenance.json"), "w"), indent=2)
    print(f"Early-anchor analysis -> {out_dir}")
    print(f"  rank stability E: median adj={med_adj_E:.3f} min adj={min_adj_E:.3f} -> {verdict_E}")
    print(f"  rank stability A: median adj={med_adj_A:.3f} min adj={min_adj_A:.3f} -> {verdict_A}")
    print(f"  absorption E pooled={absorption['E_pooled']['point']:+.4f}  oddeven stab={oddeven['point']:+.3f}")
    print(f"  freq assoc E pooled={freq_assoc['E_pooled']['point']:+.3f}  middle-vs-edge S_E={C_middle:+.4f}")
    return {"out_dir": out_dir, "summary": out}


def _heldout_repeatability(extra, docs, res_layers=(0, 8, 15, 29), min_occ=5):
    """Predict a token id's context-anchor percentile in held-out docs from its mean in
    training docs (split by document). Euclidean status R (median-head all-anchor)."""
    out = {}
    docs = list(docs)
    half = len(docs) // 2
    train, test = docs[:half], docs[half:]
    for l in res_layers:
        tr_by_tok = defaultdict(list)
        for d in train:
            e = extra[d]
            for tid, r in zip(e["tok"], e["RE"][:, l]):
                tr_by_tok[int(tid)].append(float(r))
        mean_map = {t: float(np.mean(v)) for t, v in tr_by_tok.items() if len(v) >= min_occ}
        pred, actual = [], []
        for d in test:
            e = extra[d]
            for tid, r in zip(e["tok"], e["RE"][:, l]):
                if int(tid) in mean_map:
                    pred.append(mean_map[int(tid)]); actual.append(float(r))
        cov = len(pred) / max(1, sum(len(extra[d]["tok"]) for d in test))
        out[f"layer{l}"] = {"heldout_spearman": spearman(pred, actual) if len(pred) > 3 else None,
                            "coverage": float(cov), "n_pred": len(pred), "min_occ": min_occ}
    return out


def main():
    ap = argparse.ArgumentParser(description="Early-Established Anchor analysis (validation-only).")
    ap.add_argument("--config", required=True)
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
