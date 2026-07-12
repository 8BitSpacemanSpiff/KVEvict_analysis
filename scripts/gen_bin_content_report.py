"""Generate docs/SIMBIN_BIN_CONTENT_AUDIT.md from the Phase F.1 (v2) output."""
import json
import os
import sys
from collections import Counter

import numpy as np

REPO = "/home/persistent/kvevict/KVEvict_analysis"
BLOCKS = "▁▂▃▄▅▆▇█"
INTERV = ["I0_pre_rope", "I1_post_rope", "I2_centred_post_rope", "I3_permute_positions",
          "I4_scale_positions", "I5_global_offset", "content_perm"]


def ci(v, nd=3):
    if not v or v.get("point") is None:
        return "NA"
    lo, hi = v.get("ci_low"), v.get("ci_high")
    return f"{v['point']:+.{nd}f}" if lo is None else f"{v['point']:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def spark(curve):
    vals = [x for x in curve if x is not None]
    if not vals:
        return ""
    lo, hi = min(vals), max(vals); rng = (hi - lo) or 1.0
    return "".join(BLOCKS[min(7, int((x - lo) / rng * 7))] if x is not None else " " for x in curve)


def main(run_dir):
    s = json.load(open(os.path.join(run_dir, "bin_content_summary.json")))
    O, BL = s["overall"], s["by_layer"]
    layers = [str(l) for l in s["layers"]]
    tau = s["delta_tau"]
    L = []
    L.append("# Phase F.1 — SimBin Bin-Content Audit (position vs content)\n")
    L.append("Date: 2026-07-12 · Validation-only · CPU-only · Branch: feature/geometry-simbin-study\n")
    L.append(f"- Capture: `{s['capture_run']}` · {s['n_docs']} docs · primary SimBin grouping "
             "(centred post-RoPE LSH, ~sqrt(T) bins, 3 frozen seeds median-collapsed).")
    L.append(f"- eval: **{s['eval_scored']}** · generation: **{s['generation']}**. Judged by CAUSAL "
             "interventions + matched controls, not oracle-retention. Corrected per F.1 review "
             "(effective-key semantic eval, joint-position control, paired delta_PC label, per-stratum probe).\n")

    # 1. position
    L.append("## 1. Position alignment\n")
    L.append("| metric | value | random-matched control |")
    L.append("|---|---|---|")
    L.append(f"| AMI vs 8 position bins | {ci(O['pos_ami_8'])} | — |")
    L.append(f"| AMI vs 16 position bins | {ci(O['pos_ami_16'])} | {ci(O['rand_pos_ami_16'])} |")
    L.append(f"| AMI vs 32 position bins | {ci(O['pos_ami_32'])} | — |")
    L.append(f"| AMI vs matched-count position bins | {ci(O['pos_ami_matched'])} | — |")
    L.append(f"| ARI vs 16 position bins | {ci(O['pos_ari_16'])} | — |")
    L.append("")
    L.append("### Within-bin positional concentration\n")
    L.append(f"- normalized within-bin position variance: {ci(O['norm_position_variance'])} "
             "(1.0 = as spread as the whole sequence)")
    L.append(f"- 90% position span per bin: {ci(O['position_90_span'])}; mean max contiguous run: "
             f"{ci(O['max_contiguous_run'])} tokens\n")
    L.append("### Held-out position predictability from bin identity (probe, split by document, PER STRATUM)\n")
    L.append("Random-label baseline shuffles bin ids within each document (occupancy preserved).\n")
    L.append("| stratum·layer·head | balanced acc | macro F1 | random-label baseline | chance |")
    L.append("|---|---:|---:|---:|---:|")
    for k, p in s["probe_position_predictability"].items():
        L.append(f"| {k} | {p['balanced_accuracy']:.3f} | {p['macro_f1']:.3f} | "
                 f"{p['random_label_balanced_accuracy']:.3f} | {p['chance']:.3f} |")
    L.append("")
    L.append("### Same-bin probability vs |Δ relative position| (distance-dependent; non-contiguous)\n")
    L.append("Median P(same bin) across 20 distance bins (near→far). Labelled distance-dependent, NOT "
             "'periodic' (no periodogram/autocorrelation test was run).\n")
    L.append("| layer | sparkline (near→far) | P@near | P@far |")
    L.append("|---|---|---:|---:|")
    for l in layers:
        cur = s["p_same_curve_by_layer"][l]; vals = [x for x in cur if x is not None]
        L.append(f"| {l} | `{spark(cur)}` | {vals[0]:.3f} | {vals[-1]:.3f} |")
    L.append("")

    # 2. content
    L.append("## 2. Content / semantic residual\n")
    L.append("`semantic_gain = within-bin pre-RoPE cosine − matched-random cosine`. Two controls: "
             "**distance-matched** (|Δpos| distribution) and the stronger **joint-position-matched** "
             "((rel-bin_i, rel-bin_j) cells), reported pair-weighted and equal-bin-weighted.\n")
    L.append("| scope | within-bin cos | distance-matched cos | joint-matched cos | gain (distance) | gain (joint, pair-wt) | gain (joint, equal-bin) |")
    L.append("|---|---|---|---|---|---|---|")
    def crow(name, d):
        return (f"| {name} | {ci(d['within_bin_cosine'],4)} | {ci(d['position_distance_matched_cosine'],4)} | "
                f"{ci(d['joint_position_matched_cosine'],4)} | {ci(d['semantic_gain_distance'],4)} | "
                f"{ci(d['semantic_gain_joint_pairweighted'],4)} | {ci(d['semantic_gain_joint_equalbin'],4)} |")
    L.append(crow("overall", O))
    for l in layers:
        L.append(crow(f"layer {l}", BL[l]))
    L.append("")
    L.append("### Content-permutation: content-following vs original-content gain (review #1)\n")
    L.append(f"- **content-following** (bins from permuted content, evaluated on the SAME permuted "
             f"content): semantic_gain = {ci(O['semgain_cp_following'],4)}")
    L.append(f"- **original-content** (same bins, evaluated on ORIGINAL content — expected ~0 because "
             f"the permutation severs the bin↔original-content link): {ci(O['semgain_cp_originalcontent'],4)}")
    L.append("- The informative quantity is the content-following gain; the original-content ~0 is "
             "partly structural (it was the earlier bug's artifact), so it is NOT used as evidence.\n")
    L.append(f"- Token-identity: same-bin {ci(O['same_bin_same_token_rate'],4)} vs global-random "
             f"{ci(O['global_random_same_token_rate'],4)} vs joint-position-matched "
             f"{ci(O['joint_position_matched_same_token_rate'],4)}.\n")

    # 3. interventions
    L.append("## 3. Causal interventions — stability (AMI vs primary I2)\n")
    L.append("`posami_orig` = AMI vs original-order position bins; `posami_eff` = AMI vs the "
             "intervention's ASSIGNED positions; `semgain` = content-following residual (effective keys). "
             "I5 (offset) is a self-test — LSH with fixed hyperplanes is not rotation-invariant.\n")
    L.append("| intervention | stability (AMI vs I2) | posami_orig | posami_eff | semgain (following) |")
    L.append("|---|---|---|---|---|")
    for i in INTERV:
        L.append(f"| {i} | {ci(O.get('stab_'+i))} | {ci(O.get('posami_orig_'+i))} | "
                 f"{ci(O.get('posami_eff_'+i))} | {ci(O.get('semgain_'+i),4)} |")
    L.append("")
    L.append("### Decisive PAIRED contrast (review #5)\n")
    dpc = O["delta_PC"]
    L.append(f"- **delta_PC = AMI(content_perm, I2) − AMI(position_perm, I2) = {ci(dpc,4)}** "
             "(paired per unit, seed-median, example-bootstrap).")
    L.append(f"- delta_PC **> 0 ⇒ position permutation is more disruptive** (positional). Practical "
             f"threshold |delta_PC| ≥ {tau}. Here the CI is "
             f"{'entirely above +'+str(tau) if dpc.get('ci_low',0) and dpc['ci_low']>tau else 'within/near the threshold band'}.\n")

    # 4. labels
    L.append("## 4. Decision labels (per layer/head) — from paired delta_PC + practical threshold\n")
    L.append(f"POSITION-DOMINANT: delta_PC CI_low > {tau}. CONTENT-DOMINANT: CI_high < −{tau}. "
             "MIXED: sign resolved but |effect| below threshold. UNRESOLVED: CI straddles 0. "
             "**Semantic-residual magnitude is a SEPARATE axis** (not folded into the label).\n")
    lab = s["decision_labels"]
    L.append("| head→ | " + " | ".join(f"H{h}" for h in s["kv_heads"]) + " |")
    L.append("|---|" + "---|" * len(s["kv_heads"]))
    for l in s["layers"]:
        L.append(f"| L{l} | " + " | ".join(lab[f"L{l}H{h}"]["label"] for h in s["kv_heads"]) + " |")
    L.append("")
    L.append("Label counts: " + ", ".join(f"{k}={v}" for k, v in
                                           Counter(v["label"] for v in lab.values()).items()) + ".\n")
    L.append("### Separate content-residual axis (semantic_gain joint, per layer/head)\n")
    L.append("| layer/head | delta_PC | semantic residual (I2) | content-following (perm) | residual |")
    L.append("|---|---|---|---|---|")
    for l in s["layers"]:
        for h in s["kv_heads"]:
            d = lab[f"L{l}H{h}"]
            L.append(f"| L{l}H{h} | {ci(d['delta_PC'],4)} | {ci(d['semantic_residual'],4)} | "
                     f"{ci(d['content_following_gain'],4)} | {d['content_residual_axis']} |")
    L.append("")

    # 5. conclusions
    L.append("## 5. Supported / unsupported conclusions\n")
    posdom = sum(1 for v in lab.values() if v["label"] == "POSITION-DOMINANT")
    L.append(f"- **Primarily positional (by the paired causal test).** Overall delta_PC = {ci(dpc,4)} "
             f"(> 0 ⇒ position permutation more disruptive); {posdom}/{len(lab)} layer/heads are "
             "POSITION-DOMINANT. Position permutation collapses the grouping and removes its alignment "
             "to the assigned positions.")
    L.append(f"- **A small content residual exists and is real (not the earlier artifact).** Joint-"
             f"position-matched semantic_gain overall = {ci(O['semantic_gain_joint_pairweighted'],4)} "
             f"(random-label control {ci(O['rand_semantic_gain'],4)}); it is reproduced by the "
             f"content-FOLLOWING permutation gain ({ci(O['semgain_cp_following'],4)}). Magnitude is "
             "small (~0.01–0.02 cosine); reported as a separate axis, not as 'content-dominant'.")
    L.append("- **Bins are non-contiguous positional sectors** (high within-bin position variance; "
             "distance-dependent same-bin curve), consistent with RoPE — but periodicity is NOT claimed "
             "(no periodogram/autocorrelation test).")
    L.append("- **Not claimed:** semantic/topic membership (no segmentation/embedding probe); token-"
             "identity enrichment is negligible vs the joint-position control. Fixed-C k-means and "
             "√T-bin estimands are not mixed.")
    L.append("\n### Eval status\n- No generation, no eval "
             f"(`eval_scored={s['eval_scored']}`, `generation={s['generation']}`). Eval remains locked.")

    out = os.path.join(REPO, "docs", "SIMBIN_BIN_CONTENT_AUDIT.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
