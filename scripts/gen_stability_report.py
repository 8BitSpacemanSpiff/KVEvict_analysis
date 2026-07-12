"""Generate docs/CROSS_LAYER_STABILITY_RESULT.md from the Phase E analysis output."""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

REPO = "/home/persistent/kvevict/KVEvict_analysis"


def ci(v, nd=4):
    if not v or v.get("point") is None:
        return "NA"
    return f"{v['point']:+.{nd}f} [{v['ci_low']:+.{nd}f}, {v['ci_high']:+.{nd}f}]"


def _f1_layer_semgain():
    """Layer-level mean semantic residual from the latest corrected F.1 run (for §9)."""
    runs = sorted(glob.glob(f"{REPO}/results/simbin_bin_content_validation/*/bin_content_summary.json"))
    if not runs:
        return {}
    s = json.load(open(runs[-1]))
    by_layer = defaultdict(list)
    for lh, d in s["decision_labels"].items():
        layer = lh.split("H")[0][1:]
        if d["semantic_residual"].get("point") is not None:
            by_layer[layer].append(d["semantic_residual"]["point"])
    return {l: float(np.mean(v)) for l, v in by_layer.items()}


def main(run_dir):
    s = json.load(open(os.path.join(run_dir, "stability_summary.json")))
    L = []
    L.append("# Phase E — Cross-Layer Stability Result\n")
    L.append("Date: 2026-07-12 · Validation-only · Branch: feature/geometry-simbin-study\n")
    L.append(f"- Stability capture: `{s['stability_run']}` · oracle: `{s['oracle_run']}` · "
             f"{s['n_docs']} docs · eval: **{s['eval_scored']}** · generation: **{s['generation']}**.")
    L.append(f"- **Question:** do low-importance tokens undergo less representational change across depth? "
             f"Primary metric **{s['primary_metric']}**, primary importance **{s['primary_importance']}** "
             "(max over sampled KV heads of the projected-value-aware decode oracle), layers {2,8,15,22,29}.\n")

    L.append(f"## Verdict: **{s['verdict']}**\n")
    dc = s["decision_checks"]
    L.append(f"- pooled E1 Spearman(importance, relative_update) = {ci(s['E1_pooled'])} "
             f"(CI {'excludes' if dc['pooled_ci_positive'] else 'INCLUDES'} zero)")
    L.append(f"- layers with predicted (+) direction: **{dc['layers_positive']}/5**; survives position-"
             f"match: {dc['survives_position_match']}; sink/recent: {dc['survives_sink_recent']}; "
             f"key-norm control: {dc['survives_keynorm_control']}.\n")

    L.append("## E1 / E2 by layer — the association SIGN-FLIPS across depth\n")
    L.append("| layer | E1 Spearman(imp, relative_update) | E2 Spearman(imp, direction_change) | E1 partial \\| key-norm | position-matched (low−high) |")
    L.append("|---|---|---|---|---|")
    for l, d in s["E1_by_layer"].items():
        L.append(f"| {l} | {ci(d['E1_rel__all'])} | {ci(d['E2_dir__all'])} | "
                 f"{ci(d['E1_partial_rel_given_keynorm'])} | {ci(d['E1_posmatched'])} |")
    L.append("")
    L.append("The layer values alternate sign (e.g. L8 +0.11, L15 −0.10, L29 +0.19), so the pooled "
             "estimate is ~0. This is inconsistency across depth, not a stable effect in either direction.\n")

    L.append("## E1 pooled under sink/recent exclusions and strata\n")
    L.append("| condition | E1 pooled | | stratum | E1 pooled |")
    L.append("|---|---|---|---|---|")
    conds = list(s["E1_conditions"].items()); strat = list(s["E1_by_stratum"].items())
    for i in range(max(len(conds), len(strat))):
        c = f"{conds[i][0]} | {ci(conds[i][1])}" if i < len(conds) else " | "
        st = f"{strat[i][0]} | {ci(strat[i][1])}" if i < len(strat) else " | "
        L.append(f"| {c} | {st} |")
    L.append("")

    L.append("## E3 / E4 — path-level metrics are a residual-NORM confound\n")
    p = s["path_E3_E4"]
    L.append("| metric | Spearman vs aggregated importance |")
    L.append("|---|---|")
    L.append(f"| E3 cumulative_path_length (raw) | {ci(p['E3_cumpath'])} |")
    L.append(f"| E3 normalized_path_length | {ci(p['E3_normpath'])} |")
    L.append(f"| E4 net_displacement (raw) | {ci(p['E4_netdisp'])} |")
    L.append(f"| E4 −path_efficiency | {ci(p['E4_patheff'])} |")
    L.append("")
    L.append("Raw cumulative path and net displacement correlate NEGATIVELY with importance (important "
             "tokens travel *less* in absolute terms — opposite of E3/E4 as written), but the effect "
             "**disappears once path length is normalized by input residual norm** "
             f"(normalized_path {ci(p['E3_normpath'])}, CI ~0). So the raw path association is a "
             "residual-norm artifact, not a genuine stability signal.\n")

    L.append("## E1 partial correlations (controlling for norm / position)\n")
    for k, v in s["E1_partials"].items():
        L.append(f"- {k}: {ci(v)}")
    L.append("")

    # §9 exploratory link to corrected F.1 (layer-level, 5 points, descriptive only)
    L.append("## Exploratory link to corrected F.1 (frozen AFTER the primary result; §9)\n")
    semg = _f1_layer_semgain()
    if semg:
        layers = [l for l in s["E1_by_layer"] if l in semg]
        e1 = [s["E1_by_layer"][l]["E1_rel__all"]["point"] for l in layers]
        sg = [semg[l] for l in layers]
        L.append("| layer | E1 (imp vs relative_update) | F.1 semantic residual (mean over heads) |")
        L.append("|---|---|---|")
        for l, a, b in zip(layers, e1, sg):
            L.append(f"| {l} | {a:+.4f} | {b:+.4f} |")
        rho = spearmanr(e1, sg).correlation if len(layers) >= 3 else float("nan")
        L.append(f"\nSpearman over the {len(layers)} sampled layers = {rho:+.3f} — **only "
                 f"{len(layers)} points; purely descriptive, no causal or depth-law claim** (residual "
                 "update is shared across heads, so this is layer-level, not 20 independent units).\n")

    L.append("## Conclusions (per handoff §8, §13)\n")
    L.append(f"- **'Unimportant tokens change less' is NOT SUPPORTED.** The pooled importance↔relative-"
             "update association is ~0 with a CI spanning zero, the sign flips across depth (2/5 layers "
             "positive), and it fails position-matching, sink/recent exclusion, and the key-norm control.")
    L.append("- **The one sizeable path-level effect is a norm confound** (raw path ∝ −importance, but "
             "normalized path ~0).")
    L.append("- Per §13: **retain D / D.1 / F.1 as the geometry result; do NOT force a 'stable "
             "unimportant tokens' narrative.** The strongest standalone paper direction remains the "
             "geometry/mechanism analysis, not cross-layer stability.")
    L.append("\n### Eval status\n- No generation, no eval "
             f"(`eval_scored={s['eval_scored']}`, `generation={s['generation']}`). Eval remains locked.")

    out = os.path.join(REPO, "docs", "CROSS_LAYER_STABILITY_RESULT.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
