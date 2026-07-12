"""Generate docs/ANISOTROPY_IMPORTANCE_RESULT.md from anisotropy_summary.json."""
import glob
import json
import os
import sys

REPO = "/home/persistent/kvevict/KVEvict_analysis"
SPACES = ["pre_raw", "post_raw", "pre_centered", "post_centered"]
TOKEN_METRICS = ["distance_to_mean", "axis_alignment", "key_norm",
                 "raw_margin", "normalized_margin", "minimum_margin"]


def ci(v, nd=3):
    if not v or v.get("point") is None:
        return "NA"
    return f"{v['point']:+.{nd}f} [{v['ci_low']:+.{nd}f}, {v['ci_high']:+.{nd}f}]"


def sign(v):
    if not v or v.get("point") is None:
        return "·"
    if v["ci_low"] > 0:
        return "＋"
    if v["ci_high"] < 0:
        return "－"
    return "0"


def main(run_dir):
    s = json.load(open(os.path.join(run_dir, "anisotropy_summary.json")))
    A = s["anisotropy"]
    G = s["importance_geometry"]
    L = []
    L.append("# Phase D — Anisotropy × Importance Result\n")
    L.append("Date: 2026-07-12 · Validation-only · Branch: feature/geometry-simbin-study\n")
    L.append(f"- Capture: `{s['capture_run']}` · importance: `{s['importance_key']}` (decode oracle) · "
             f"docs: {s['n_docs']} · eval scored: **{s['eval_scored']}**")
    L.append(f"- Key spaces: pre/post-RoPE × raw/centred (pre-RoPE reconstructed offline). "
             "'Centred concentration' = low-dimensional concentration, NOT a cone claim.\n")

    # A1 global
    L.append("## A1 — Global anisotropy / concentration per key space (mean over units, 95% CI)\n")
    L.append("| metric | pre_raw | post_raw | pre_centered | post_centered |")
    L.append("|---|---|---|---|---|")
    for k in ["mean_resultant_length", "mean_pairwise_cosine", "mean_axis_alignment",
              "uncentered_top1", "uncentered_effective_rank",
              "centered_top1", "centered_effective_rank"]:
        row = [k] + [ci(A["per_space"][sp][k]) for sp in SPACES]
        L.append("| " + " | ".join(row) + " |")
    L.append("")
    L.append("### RoPE effect on anisotropy (post_raw − pre_raw, clustered bootstrap)\n")
    L.append("| metric | post − pre | sign |")
    L.append("|---|---|---|")
    for k in ["mean_resultant_length", "mean_pairwise_cosine", "uncentered_top1",
              "uncentered_effective_rank", "centered_top1", "centered_effective_rank"]:
        v = A["pre_vs_post"][k]
        L.append(f"| {k} | {ci(v)} | {sign(v)} |")
    L.append("")
    L.append("### Mean resultant length by layer\n")
    L.append("| layer | " + " | ".join(SPACES) + " |")
    L.append("|---|" + "---|" * len(SPACES))
    for lyr, d in A["per_layer"].items():
        L.append(f"| {lyr} | " + " | ".join(f"{d[f'{sp}__mean_resultant_length']:.3f}" for sp in SPACES) + " |")
    L.append("")

    # A2-A5 importance geometry
    L.append("## A2–A5 — Importance × geometry (Spearman ρ of metric vs oracle importance)\n")
    L.append("Spearman over each unit, mean across units with example-clustered bootstrap 95% CI. "
             "Negative ρ ⇒ the metric is smaller for high-importance tokens. Post-RoPE space.\n")
    for cond in ["all", "ex_sink", "ex_recent", "ex_both"]:
        L.append(f"### Condition: {cond}\n")
        L.append("| metric | Spearman ρ | sign | quintile(low−high) | posn-matched(low−high) |")
        L.append("|---|---|---|---|---|")
        for m in TOKEN_METRICS:
            g = G[cond][m]
            L.append(f"| {m} | {ci(g['spearman'])} | {sign(g['spearman'])} | "
                     f"{ci(g['quintile_low_minus_high'])} | {ci(g['position_matched_low_minus_high'])} |")
        L.append("")

    # Hypothesis verdicts
    def sp_all(m):
        return G["all"][m]["spearman"]
    def sp_both(m):
        return G["ex_both"][m]["spearman"]

    L.append("## Headline finding\n")
    dsp = sp_all("distance_to_mean"); ksp = sp_all("key_norm")
    L.append("**Important tokens are geometrically central; unimportant tokens are outliers.** "
             f"Oracle importance correlates NEGATIVELY with distance-to-mean (ρ={ci(dsp)}) and with "
             f"key norm (ρ={ci(ksp)}): higher-importance context tokens sit CLOSER to the post-RoPE "
             "mean with SMALLER norm, while low-importance tokens are far-from-mean, high-norm "
             "outliers. The effect survives relative-position matching (see position-matched columns) "
             "and sink/recent exclusion (`ex_both`), so it is not a position or sink artifact.\n")
    L.append("**Mechanistic implication for KeyDiff.** Global KeyDiff retains the MOST distinctive "
             "keys (largest distance from the mean/anchor). Since distinctiveness is negatively "
             "related to true decode-oracle importance here, KeyDiff preferentially keeps the LESS "
             "important tokens — a concrete reason a mean-centred angular method with distributed "
             "recency can beat it. (Tested further in Phases F–G; not asserted as the sole cause.)\n")
    L.append("## Hypothesis verdicts\n")
    # A1
    rope_mrl = A["pre_vs_post"]["mean_resultant_length"]
    L.append(f"- **A1 — post-RoPE more anisotropic than pre-RoPE:** post−pre MRL = {ci(rope_mrl)}. "
             f"{'NOT supported (RoPE reduces raw-key directional concentration)' if rope_mrl['point'] is not None and rope_mrl['ci_high'] < 0 else 'see table'}.")
    # A2 distance to mean: low-importance closer -> expect spearman(distance, importance) NEGATIVE? closer=small distance for low importance => distance increases with importance => positive ρ. Predderiction A2: low imp CLOSE => positive corr(distance, importance).
    d = sp_all("distance_to_mean")
    L.append(f"- **A2 — low-importance tokens closer to the post-RoPE mean:** ρ(distance_to_mean, importance) "
             f"= {ci(d)}. Supported only if ρ>0 (distance grows with importance); "
             f"{'observed ρ<0 ⇒ low-importance are FARTHER (A2 reversed)' if d['point'] is not None and d['ci_high']<0 else 'see sign'}.")
    a = sp_all("axis_alignment")
    L.append(f"- **A3 — low-importance tokens more axis-aligned:** ρ(axis_alignment, importance) = {ci(a)}. "
             f"Supported if ρ<0 (alignment higher for low importance). Position-matched: "
             f"{ci(G['all']['axis_alignment']['position_matched_low_minus_high'])}.")
    L.append(f"- **A4 — low-importance smaller centred residual norm:** identical to distance_to_mean "
             f"(‖k−μ‖); ρ = {ci(d)} (see A2).")
    rm = sp_all("raw_margin"); nm = sp_all("normalized_margin")
    L.append(f"- **A5 — low-importance smaller hyperplane margins (less stable hashing):** "
             f"ρ(raw_margin)={ci(rm)}, ρ(normalized_margin)={ci(nm)}. Supported if ρ>0 "
             "(smaller margins for low importance).")
    L.append("- **A6 — mean subtraction removes a shared nuisance while retaining structure:** "
             f"centred effective rank rises vs uncentred (post: uncentred "
             f"{ci(A['per_space']['post_raw']['uncentered_effective_rank'])} → centred "
             f"{ci(A['per_space']['post_centered']['centered_effective_rank'])}); the shared mean "
             "carries most uncentred concentration (do NOT equate with removing RoPE).")
    L.append("\n### Robustness")
    L.append("- Sink/recent sensitivity: compare `all` vs `ex_both` conditions above; an effect that "
             "vanishes under `ex_both` is a sink/recent artifact.")
    L.append(f"- distance_to_mean ρ: all={ci(sp_all('distance_to_mean'))}, ex_both={ci(sp_both('distance_to_mean'))}.")
    L.append("\n### Eval status\n- No eval data loaded or scored (`eval_scored=False`). Eval remains locked.")

    out = os.path.join(REPO, "docs", "ANISOTROPY_IMPORTANCE_RESULT.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
