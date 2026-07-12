"""Generate docs/SIMBIN_STYLE_MECHANISM_RESULT.md from the Phase F/G outputs."""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "/home/persistent/kvevict/KVEvict_analysis")
from poscluster.gates.g1 import _clustered_bootstrap_ci  # noqa: E402

REPO = "/home/persistent/kvevict/KVEvict_analysis"

# the 8 primary comparisons (handoff §17.1): (label, armA, armB); reported as A − B
COMPARISONS = [
    ("1. centred post-RoPE LSH+Webster+oldest vs global exact KeyDiff",
     "lsh_post_centered_webster_oldest", "global_keydiff"),
    ("2. centred vs uncentred post-RoPE LSH",
     "lsh_post_centered_webster_oldest", "lsh_post_uncentered_webster_oldest"),
    ("3. centred post-RoPE vs centred pre-RoPE LSH",
     "lsh_post_centered_webster_oldest", "lsh_pre_centered_webster_oldest"),
    ("4. centred post-RoPE LSH vs matched-count position bins",
     "lsh_post_centered_webster_oldest", "position_matched_webster_oldest"),
    ("5. centred post-RoPE LSH vs exact-occupancy-matched random groups",
     "lsh_post_centered_webster_oldest", "random_matched_webster_oldest"),
    ("6. oldest-within-bin vs random-within-bin",
     "lsh_post_centered_webster_oldest", "lsh_post_centered_webster_random"),
    ("7. oldest-within-bin vs KeyDiff-within-bin",
     "lsh_post_centered_webster_oldest", "lsh_post_centered_webster_keydiff"),
    ("8a. Webster vs Hamilton eviction allocation (oldest)",
     "lsh_post_centered_webster_oldest", "lsh_post_centered_hamilton_oldest"),
    ("8b. Webster vs equal eviction allocation (oldest)",
     "lsh_post_centered_webster_oldest", "lsh_post_centered_equal_oldest"),
]
ARM_ORDER = ["global_oracle", "full_kv", "global_keydiff", "global_oldest", "global_random",
             "lsh_post_centered_webster_oldest", "lsh_post_uncentered_webster_oldest",
             "lsh_pre_centered_webster_oldest", "lsh_post_centered_webster_random",
             "lsh_post_centered_webster_keydiff", "lsh_post_centered_hamilton_oldest",
             "lsh_post_centered_equal_oldest", "position_matched_webster_oldest",
             "random_matched_webster_oldest"]


def ci(v, nd=3):
    if not v or v.get("point") is None:
        return "NA"
    return f"{v['point']:+.{nd}f} [{v['ci_low']:+.{nd}f}, {v['ci_high']:+.{nd}f}]"


def sgn(v):
    if not v or v.get("point") is None:
        return "·"
    return "＋" if v["ci_low"] > 0 else ("－" if v["ci_high"] < 0 else "0")


def paired(raw, budget, armA, armB, scale="primary"):
    sub = [r for r in raw if r["budget_frac"] == budget and r["bin_scale"] == scale]
    docs = sorted({r["doc"] for r in sub})
    by_doc = defaultdict(list)
    for r in sub:
        by_doc[r["doc"]].append(r[f"f_sum__{armA}"] - r[f"f_sum__{armB}"])
    return _clustered_bootstrap_ci(by_doc, docs, 10000, 0)


def main(run_dir):
    s = json.load(open(os.path.join(run_dir, "simbin_offline_summary.json")))
    raw = [json.loads(l) for l in open(os.path.join(run_dir, "simbin_offline_raw.jsonl"))]
    budgets = s["budgets_frac"]
    scales = s["bin_scales"]
    L = []
    L.append("# Phase F/G — SimBin-style Offline Mechanism Result\n")
    L.append("Date: 2026-07-12 · Validation-only · CPU-only · Branch: feature/geometry-simbin-study\n")
    L.append(f"- Capture: `{s['capture_run']}` · {s['n_docs']} docs · eval scored: **{s['eval_scored']}** · "
             f"generation: **{s['generation']}**")
    L.append("- Utility = retained decode-oracle mass; **fraction = retained / global-oracle ceiling** "
             "(top-B by oracle). Higher = better. Hyperplane seeds median-collapsed; examples bootstrapped.")
    L.append(f"- Primary arm: `{s['primary_arm']}` (centred post-RoPE LSH + Webster evictions + "
             "oldest-within-bin).\n")

    L.append("## 1. The eight primary comparisons (oracle_sum fraction, A − B, primary bin scale)\n")
    L.append("Paired per-example difference; example-clustered bootstrap 95% CI. ＋ = A>B (CI>0), "
             "－ = A<B (CI<0).\n")
    for budget in budgets:
        L.append(f"### Budget {budget*100:.1f}%\n")
        L.append("| comparison (A − B) | Δ fraction | sign |")
        L.append("|---|---|---|")
        for label, a, b in COMPARISONS:
            v = paired(raw, budget, a, b)
            L.append(f"| {label} | {ci(v, 4)} | {sgn(v)} |")
        L.append("")

    L.append("## 2. Retained-utility fraction by arm (primary bin scale, mean over units, 95% CI)\n")
    for budget in budgets:
        block = s["per_config"][f"budget{budget}_primary"]
        L.append(f"### Budget {budget*100:.1f}%\n")
        L.append("| arm | oracle_sum fraction | oracle_max fraction | vs global KeyDiff | sign |")
        L.append("|---|---|---|---|---|")
        for arm in ARM_ORDER:
            L.append(f"| {arm} | {ci(block['arms'][arm])} | {ci(block['arms_oracle_max'][arm])} | "
                     f"{ci(block['vs_global_keydiff'][arm], 4)} | {sgn(block['vs_global_keydiff'][arm])} |")
        L.append("")

    L.append("## 3. Primary − global KeyDiff by bin scale\n")
    L.append("| budget | " + " | ".join(scales) + " |")
    L.append("|---|" + "---|" * len(scales))
    for budget in budgets:
        row = [f"{budget*100:.1f}%"]
        for scale in scales:
            row.append(ci(s["per_config"][f"budget{budget}_{scale}"]["vs_global_keydiff"][s["primary_arm"]], 4))
        L.append("| " + " | ".join(row) + " |")
    L.append("")

    L.append("## 4. Bin occupancy statistics (centred post-RoPE LSH, primary scale, mean over units)\n")
    L.append("| budget | possible bins | non-empty | empty frac | occupancy CV | norm. entropy | singletons |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for budget in budgets:
        bs = s["per_config"][f"budget{budget}_primary"]["bin_stats"]
        def pt(k, nd=2):
            v = bs[k]["point"]; return f"{v:.{nd}f}" if v is not None else "NA"
        L.append(f"| {budget*100:.1f}% | {pt('possible_bins',0)} | {pt('nonempty_bins',1)} | "
                 f"{pt('empty_fraction')} | {pt('cv_occupancy')} | {pt('normalized_entropy')} | "
                 f"{pt('singleton_bins',1)} |")
    L.append("")

    L.append("## 5. Sink & recent-token retention (primary arm, mean over units)\n")
    L.append("| budget | sink retention (first 4) | recent retention (last 128) |")
    L.append("|---|---|---|")
    for budget in budgets:
        b = s["per_config"][f"budget{budget}_primary"]
        L.append(f"| {budget*100:.1f}% | {ci(b['sink_retention'])} | {ci(b['recent_retention'])} |")
    L.append("")

    L.append("## 6. Primary − KeyDiff by layer and head (primary scale)\n")
    bd = s["breakdown_primary_vs_keydiff"]
    for budget in budgets:
        L.append(f"### Budget {budget*100:.1f}%\n")
        L.append("| layer | Δ vs KeyDiff | | head | Δ vs KeyDiff |")
        L.append("|---|---|---|---|---|")
        lyr = bd["by_layer"][f"budget{budget}"]; hd = bd["by_head"][f"budget{budget}"]
        keys = list(lyr.keys())
        hkeys = list(hd.keys())
        for i in range(max(len(keys), len(hkeys))):
            lk = keys[i] if i < len(keys) else ""
            lv = ci(lyr[lk], 4) if lk else ""
            hk = hkeys[i] if i < len(hkeys) else ""
            hv = ci(hd[hk], 4) if hk else ""
            L.append(f"| {lk} | {lv} | | {hk} | {hv} |")
        L.append("")

    # conclusion
    p25 = s["per_config"][f"budget0.25_primary"]["vs_global_keydiff"][s["primary_arm"]]
    p125 = s["per_config"][f"budget0.125_primary"]["vs_global_keydiff"][s["primary_arm"]]
    sel_kd = paired(raw, 0.125, "lsh_post_centered_webster_oldest", "lsh_post_centered_webster_keydiff")
    cen = paired(raw, 0.125, "lsh_post_centered_webster_oldest", "lsh_post_uncentered_webster_oldest")
    L.append("## 7. Conclusions (offline oracle-utility; no downstream/eval)\n")
    L.append(f"- **No advantage over global KeyDiff — a large deficit.** Centred post-RoPE LSH + "
             f"Webster + oldest scores BELOW global exact KeyDiff on retained decode-oracle utility at "
             f"both budgets (25%: {ci(p25,4)}; 12.5%: {ci(p125,4)}), CIs firmly negative. The private "
             "SimBin downstream superiority does NOT reproduce on this offline oracle-utility proxy.")
    L.append("- **The weak link is the oldest-within-bin selector, not (mainly) the grouping.** "
             f"oldest-within-bin loses to KeyDiff-within-bin on the SAME centred bins ({ci(sel_kd,4)}); "
             "oldest also evicts the sink tokens (see §5) since sinks are the oldest positions.")
    L.append(f"- **Mean-centring does not help oracle utility** for this selector (centred − uncentred "
             f"= {ci(cen,4)}); see the full comparison table (§1) for the RoPE and matched-control "
             "contrasts.")
    L.append("- **Consistent with Phase D.1:** global KeyDiff's cosine score already agrees "
             "weakly-positively with decode-oracle importance (ρ≈+0.28), so a KeyDiff-shaped selector "
             "is hard to beat on oracle utility; the oracle does not reward the coverage/recency "
             "structure a SimBin-style method distributes.")
    L.append("\n### Decision (per handoff post-F/G rule)\n")
    L.append("- F/G shows **no meaningful offline advantage** for centred post-RoPE LSH over global "
             "KeyDiff or matched controls. Therefore **Phase D.2 is DEFERRED** (do NOT capture the "
             "separate oracle components / exact BlockPress trajectory yet).")
    L.append("- **Documented limitation:** the decode-oracle used here is the COMBINED A×‖vW_O‖ oracle "
             "(sum + max); it measures per-token retention value, not downstream task accuracy. A "
             "SimBin-style advantage, if real, would live in downstream generation — NOT run here "
             "(eval remains locked). This offline null does not by itself refute a downstream effect.")
    L.append("\n### Eval status\n- No generation, no eval, no eval_v2 "
             f"(`eval_scored={s['eval_scored']}`, `generation={s['generation']}`). Eval remains locked.")

    out = os.path.join(REPO, "docs", "SIMBIN_STYLE_MECHANISM_RESULT.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
