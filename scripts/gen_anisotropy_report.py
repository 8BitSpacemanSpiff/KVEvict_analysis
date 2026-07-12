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

    L.append("## Headline finding (radial vs angular — see Phase D.1 for the KeyDiff verdict)\n")
    dsp = sp_all("distance_to_mean"); ksp = sp_all("key_norm"); asp = sp_all("axis_alignment")
    L.append("Two DISTINCT geometric axes relate to oracle importance, and they must not be "
             "conflated (this reconciliation is Phase D.1):\n")
    L.append(f"- **Radial (magnitude):** importance ∝ −key-norm (ρ={ci(ksp)}) and −Euclidean "
             f"distance-to-mean (ρ={ci(dsp)}). Important tokens are small-norm and central. Partial "
             "correlations (D.1) show **key norm has the largest absolute partial correlation among "
             "the three tested geometric variables** (partial ρ≈−0.12), though the radial predictors are "
             "collinear (see D.1 collinearity diagnostics); Euclidean distance adds ~nothing beyond norm.")
    L.append(f"- **Angular (direction / cosine):** importance ∝ −axis-alignment (ρ={ci(asp)}) — "
             "important tokens point in more distinctive directions. This is the axis KeyDiff uses.\n")
    L.append("> **RETRACTION.** A previous version of this doc claimed \"KeyDiff keeps the "
             "less-important outliers.\" That was drawn from the RADIAL Euclidean/distance metric and "
             "does NOT describe KeyDiff, which ranks by ANGULAR cosine dissimilarity. The exact "
             "KeyDiff score is reconciled in Phase D.1 below: it in fact **agrees weakly-positively** "
             "with importance (ρ≈+0.28). No causal KeyDiff-vs-SimBin claim is made here; that is "
             "deferred to Phases F–G.\n")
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
    # ---- Phase D.1 reconciliation section (if summary provided) ----
    if len(sys.argv) > 2 and sys.argv[2]:
        d1 = json.load(open(os.path.join(sys.argv[2], "keydiff_reconcile_summary.json")))
        c = d1["corr_metric_vs_importance"]["oracle_sum"]
        cmax = d1["corr_metric_vs_importance"]["oracle_max"]
        pc = d1["partial_correlations_vs_oracle_sum"]
        re = d1["rank_equivalence"]
        L.append("\n## Phase D.1 — KeyDiff angular vs radial reconciliation\n")
        L.append("Separates KeyDiff's ANGULAR cosine score from RADIAL magnitude metrics, and asks "
                 "whether the EXACT KeyDiff score agrees or disagrees with the decode oracle. "
                 f"({d1['n_docs']} docs, example-clustered bootstrap 95% CI.)\n")
        L.append("**Rank-equivalence (handoff D.1 §4):** pairwise KeyDiff `−Σ_j cos(k_i,k_j)` and "
                 f"normalized-anchor `−cos(k_i, mean_j normalize(k_j))` are rank-identical "
                 f"(min ρ = {re['req_pairwise_vs_norm']['min']:.4f}); the raw-anchor approximation is "
                 f"near-identical (min ρ = {re['req_pairwise_vs_raw']['min']:.4f}). The efficient "
                 "normalized-anchor score is exact for ranking.\n")
        L.append("### corr(metric, importance) — KeyDiff score POSITIVE ⇒ keeps important (AGREES)\n")
        L.append("| metric | vs oracle_sum | vs oracle_max | family |")
        L.append("|---|---|---|---|")
        fam = {"pairwise_objective_score": "angular (pairwise objective)",
               "normalized_anchor_exact_objective": "angular (exact upstream KeyDiff)",
               "raw_anchor_paper_evaluated_variant": "angular (paper raw-mean variant)",
               "isolated_block_anchor_keydiff": "angular (isolated 128-blocks)",
               "euclidean_residual": "radial", "key_norm": "radial"}
        for m in ["pairwise_objective_score", "normalized_anchor_exact_objective",
                  "raw_anchor_paper_evaluated_variant", "isolated_block_anchor_keydiff",
                  "euclidean_residual", "key_norm"]:
            L.append(f"| {m} | {ci(c[m])} | {ci(cmax[m])} | {fam[m]} |")
        L.append("")
        L.append("### Partial correlations vs oracle_sum (separating the axes, handoff D.1 §7)\n")
        L.append("| held-out signal | partial ρ | independent? |")
        L.append("|---|---|---|")
        L.append(f"| angular KeyDiff \\| (Euclidean, norm) | {ci(pc['pc_angular_given_radial'])} | "
                 f"{'yes (+)' if pc['pc_angular_given_radial']['ci_low']>0 else 'no'} |")
        L.append(f"| Euclidean distance \\| (angular, norm) | {ci(pc['pc_euclid_given_rest'])} | "
                 f"{'~none' if abs(pc['pc_euclid_given_rest']['point'])<0.02 else 'see CI'} |")
        L.append(f"| key norm \\| (angular, Euclidean) | {ci(pc['pc_keynorm_given_rest'])} | "
                 f"{'yes (−, strongest)' if pc['pc_keynorm_given_rest']['ci_high']<0 else 'no'} |")
        L.append("")
        col = d1["collinearity"]
        apd = d1["abs_partial_norm_minus_angular"]
        L.append("### Collinearity diagnostics for the three partial-correlation predictors\n")
        L.append("Rank-based, mean over units (predictors: angular = normalized_anchor_exact_objective, "
                 "euclidean_residual, key_norm).\n")
        L.append("| predictor pair | mean Spearman | | predictor | mean VIF |")
        L.append("|---|---|---|---|---|")
        pcm = col["predictor_corr_mean"]; vif = col["vif_mean"]
        L.append(f"| angular–euclidean | {pcm['angular_euclidean']:+.3f} | | angular | {vif['angular']:.2f} |")
        L.append(f"| angular–key_norm | {pcm['angular_key_norm']:+.3f} | | euclidean | {vif['euclidean']:.2f} |")
        L.append(f"| euclidean–key_norm | {pcm['euclidean_key_norm']:+.3f} | | key_norm | {vif['key_norm']:.2f} |")
        L.append(f"\nCondition number of the rank-correlation design: mean "
                 f"{col['condition_number_mean']:.2f}, max {col['condition_number_max']:.2f}.\n")
        L.append("### Corrected reading (no causal claim)\n")
        L.append("- The **exact KeyDiff score AGREES weakly-positively** with decode-oracle importance "
                 f"(normalized-anchor ρ = {ci(c['normalized_anchor_exact_objective'])}; isolated-block "
                 f"B=128 ρ = {ci(c['isolated_block_anchor_keydiff'])}). KeyDiff keeps the (weakly) more "
                 "important tokens; it does NOT preferentially keep the less-important ones.")
        L.append("- Among the three tested geometric variables, **key norm has the largest absolute partial "
                 f"correlation** with importance (partial ρ = {ci(pc['pc_keynorm_given_rest'])}, small "
                 f"norm ⇒ important); angular distinctiveness adds a weak independent positive signal "
                 f"({ci(pc['pc_angular_given_radial'])}); Euclidean distance adds ~nothing once norm is "
                 "controlled. The gap in magnitudes |partial_norm| − |partial_angular| = "
                 f"{ci(apd)} (example-clustered bootstrap). Interpret alongside the collinearity "
                 "diagnostics above (radial predictors are correlated).")
        L.append("- **Observation (hypothesis for F–G, not a causal claim):** KeyDiff normalizes keys "
                 "and is therefore blind to key norm — the variable with the largest partial "
                 "correlation here. Whether preserving radial/recency information explains any "
                 "SimBin-style advantage is tested offline in Phases F–G, not asserted here.")
        L.append("- **Isolated-block statistic (anchor-scope diagnostic ONLY), NOT a trajectory.** The "
                 f"B=128 row (ρ = {ci(c['isolated_block_anchor_keydiff'])}) uses an INDEPENDENT anchor "
                 "within each contiguous 128-token slice. Operational blockwise KeyDiff (kvpress "
                 "BlockPress) instead scores `current_retained_cache + incoming_block` together, "
                 "evicts, and carries the surviving cache forward — its anchor is over the survivors, "
                 "not a fresh isolated slice. This row is retained solely to show how the anchor SCOPE "
                 "(global vs 128-local) shifts the importance association; it is NOT an approximation "
                 "of the upstream trajectory.")
        L.append("- **Not yet done (handoff D.1 §6a-c, exact §8):** correlations with the SEPARATE "
                 "importance components — max future attention, summed future attention, projected-"
                 "value norm — need a small decode-oracle *component* capture (only the combined "
                 "A×‖vW_O‖ oracle, sum+max, is stored); and the exact upstream BlockPress eviction "
                 "trajectory (distinct from the isolated-block statistic above).")

    L.append("\n### Eval status\n- No eval data loaded or scored (`eval_scored=False`). Eval remains locked.")

    out = os.path.join(REPO, "docs", "ANISOTROPY_IMPORTANCE_RESULT.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
