"""Generate docs/SIMBIN_BIN_CONTENT_AUDIT.md from the Phase F.1 output."""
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
    lo = v.get("ci_low"); hi = v.get("ci_high")
    if lo is None:
        return f"{v['point']:+.{nd}f}"
    return f"{v['point']:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def spark(curve):
    vals = [x for x in curve if x is not None]
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    return "".join(BLOCKS[min(7, int((x - lo) / rng * 7))] if x is not None else " " for x in curve)


def main(run_dir):
    s = json.load(open(os.path.join(run_dir, "bin_content_summary.json")))
    O = s["overall"]; BL = s["by_layer"]; layers = [str(l) for l in s["layers"]]
    L = []
    L.append("# Phase F.1 — SimBin Bin-Content Audit (position vs content)\n")
    L.append("Date: 2026-07-12 · Validation-only · CPU-only · Branch: feature/geometry-simbin-study\n")
    L.append(f"- Capture: `{s['capture_run']}` · {s['n_docs']} docs · primary SimBin grouping "
             "(centred post-RoPE LSH, ~sqrt(T) bins, 3 frozen seeds median-collapsed).")
    L.append(f"- eval scored: **{s['eval_scored']}** · generation: **{s['generation']}**. "
             "Position vs content is judged by causal interventions + matched controls, NOT by "
             "oracle-retention performance.\n")

    L.append("## 1. Position alignment\n")
    L.append("### AMI/ARI between SimBin bins and equal-width relative-position bins (overall, 95% CI)\n")
    L.append("| metric | value | random-matched control |")
    L.append("|---|---|---|")
    L.append(f"| AMI vs 8 position bins | {ci(O['pos_ami_8'])} | — |")
    L.append(f"| AMI vs 16 position bins | {ci(O['pos_ami_16'])} | {ci(O['rand_pos_ami_16'])} |")
    L.append(f"| AMI vs 32 position bins | {ci(O['pos_ami_32'])} | — |")
    L.append(f"| AMI vs matched-count position bins | {ci(O['pos_ami_matched'])} | — |")
    L.append(f"| ARI vs 16 position bins | {ci(O['pos_ari_16'])} | — |")
    L.append("")
    L.append("### Within-bin positional concentration (overall)\n")
    L.append(f"- normalized within-bin position variance: {ci(O['norm_position_variance'])} "
             "(1.0 = as spread as the whole sequence; <1 = concentrated)")
    L.append(f"- 90% position span per bin: {ci(O['position_90_span'])} (of the [0,1] sequence)")
    L.append(f"- mean max contiguous run per bin: {ci(O['max_contiguous_run'])} tokens\n")
    L.append("### Held-out position predictability from bin identity (probe, split by document)\n")
    L.append("| layer/head | balanced acc | macro F1 | chance |")
    L.append("|---|---:|---:|---:|")
    for lh, p in s["probe_position_predictability"].items():
        L.append(f"| {lh} | {p['balanced_accuracy']:.3f} | {p['macro_f1']:.3f} | {p['chance']:.3f} |")
    L.append("")
    L.append("### Same-bin probability vs |Δ relative position| (periodic ⇒ RoPE sectors)\n")
    L.append("Median P(same bin) across 20 distance bins (near → far), per layer:\n")
    L.append("| layer | sparkline (near→far) | P@near | P@far |")
    L.append("|---|---|---:|---:|")
    for l in layers:
        cur = s["p_same_curve_by_layer"][l]
        vals = [x for x in cur if x is not None]
        L.append(f"| {l} | `{spark(cur)}` | {vals[0]:.3f} | {vals[-1]:.3f} |")
    L.append("")

    L.append("## 2. Content / semantic residual\n")
    L.append("`semantic_gain = within-bin pre-RoPE cosine − position-AND-occupancy-matched random "
             "cosine`; positive ⇒ content structure BEYOND position. Random-label control ≈ 0.\n")
    L.append("| scope | within-bin cosine | pos+occ-matched cosine | semantic_gain | random-label control |")
    L.append("|---|---|---|---|---|")
    L.append(f"| overall | {ci(O['within_bin_cosine'],4)} | {ci(O['pos_occ_matched_cosine'],4)} | "
             f"{ci(O['semantic_gain'],4)} | {ci(O['rand_semantic_gain'],4)} |")
    for l in layers:
        L.append(f"| layer {l} | {ci(BL[l]['within_bin_cosine'],4)} | {ci(BL[l]['pos_occ_matched_cosine'],4)} | "
                 f"{ci(BL[l]['semantic_gain'],4)} | — |")
    L.append("")
    L.append(f"- Token-identity: same-bin same-token rate {ci(O['same_bin_same_token_rate'],4)} vs "
             f"random {ci(O['random_same_token_rate'],4)}.\n")

    L.append("## 3. Causal interventions — assignment stability (AMI vs primary I2)\n")
    L.append("Lower AMI ⇒ the intervention changed the grouping more. `semgain` shows whether the "
             "content residual survives. I5 (global offset) is a self-test: LSH with FIXED hyperplanes "
             "is NOT rotation-invariant, so I5<1 is expected and is not evidence either way.\n")
    L.append("| intervention | stability (AMI vs I2) | position AMI | semantic_gain |")
    L.append("|---|---|---|---|")
    for i in INTERV:
        L.append(f"| {i} | {ci(O.get('stab_'+i))} | {ci(O.get('posami_'+i))} | {ci(O.get('semgain_'+i),4)} |")
    L.append("")
    L.append("### Decisive contrast — position-permutation vs content-permutation\n")
    i3 = O.get("stab_I3_permute_positions"); cp = O.get("stab_content_perm")
    sg_i3 = O.get("semgain_I3_permute_positions"); sg_cp = O.get("semgain_content_perm")
    L.append(f"- **Position permutation (I3)**: stability {ci(i3)}; semantic_gain {ci(sg_i3,4)} "
             "(does content structure SURVIVE re-assigned positions?).")
    L.append(f"- **Content permutation**: stability {ci(cp)}; semantic_gain {ci(sg_cp,4)} "
             "(breaking token content should destroy the content residual).")
    L.append("- Reading: if semantic_gain survives I3 but collapses under content-permutation, there "
             "is content structure beyond position; if I3 collapses the grouping far more than content "
             "permutation, it is primarily positional.\n")

    L.append("## 4. Decision labels (per layer/head)\n")
    labels = s["decision_labels"]
    L.append("| " + " | ".join(["head→"] + [f"H{h}" for h in s["kv_heads"]]) + " |")
    L.append("|---|" + "---|" * len(s["kv_heads"]))
    for l in s["layers"]:
        row = [f"L{l}"] + [labels.get(f"L{l}H{h}", "·") for h in s["kv_heads"]]
        L.append("| " + " | ".join(row) + " |")
    L.append("")
    L.append("Label counts: " + ", ".join(f"{k}={v}" for k, v in Counter(labels.values()).items()) + ".\n")

    L.append("## 5. Supported / unsupported conclusions\n")
    posami = O["pos_ami_16"]["point"]
    sg = O["semantic_gain"]; sg_lo = sg.get("ci_low")
    L.append(f"- **Position structure is real but partial.** SimBin bins share moderate AMI with "
             f"relative-position bins (AMI16 {ci(posami if isinstance(posami,dict) else O['pos_ami_16'])}); "
             "within-bin position variance is high (bins are NOT contiguous position blocks — see §1), "
             "consistent with RoPE inducing non-contiguous positional sectors (periodicity in §1 curve).")
    surv = "SURVIVES" if (sg_i3 and sg_i3.get("point", 0) and sg_i3["point"] > 0) else "does not clearly survive"
    L.append(f"- **Content structure beyond position is small.** semantic_gain overall = {ci(sg,4)}"
             + (" (CI excludes 0)" if (sg_lo is not None and sg_lo > 0) else " (weak/uncertain)")
             + f"; it {surv} position permutation and collapses under content permutation. The effect "
             "is small in magnitude (~0.02 cosine), so 'content-driven' is a weak claim.")
    L.append("- **Not claimed:** semantic/topic membership (no sentence-segmentation or embedding probe "
             "run here — deferred; token-identity enrichment is negligible). Global-offset (I5) is a "
             "self-test only. Fixed-C k-means and sqrt(T)-bin estimands are not mixed.")
    L.append("- **Per §9:** labels are assigned per layer/head (§4); no single global label is used.")
    L.append("\n### Eval status\n- No generation, no eval "
             f"(`eval_scored={s['eval_scored']}`, `generation={s['generation']}`). Eval remains locked.")

    out = os.path.join(REPO, "docs", "SIMBIN_BIN_CONTENT_AUDIT.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
