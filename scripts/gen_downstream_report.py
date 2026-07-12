"""Generate docs/SIMBIN_STYLE_LONGBENCH_VALIDATION.md from the Phase I output."""
import json
import os
import sys

REPO = "/home/persistent/kvevict/KVEvict_analysis"
ARMS = ["full_kv", "recent", "keydiff", "simbin"]


def ci(v, nd=3):
    if not v or v.get("point") is None:
        return "NA"
    lo, hi = v.get("ci_low"), v.get("ci_high")
    return f"{v['point']:.{nd}f}" if lo is None else f"{v['point']:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def main(run_dir):
    s = json.load(open(os.path.join(run_dir, "downstream_summary.json")))
    pb = s["summary"]["per_budget"]
    L = []
    L.append("# Phase I — SimBin-style Downstream LongBench Validation\n")
    L.append("Date: 2026-07-12 · Validation-only · Branch: feature/geometry-simbin-study\n")
    L.append(f"- {s['n_docs']} frozen validation docs · model @ `{s['model_revision']}` · Transformers "
             f"{s['transformers']} · **greedy** · block {s['block']} · protect sink {s['protection']['n_sink']} + "
             f"recent {s['protection']['n_recent']} (all arms) · SimBin seeds {s['simbin_seeds']} (median).")
    L.append(f"- eval scored: **{s['eval_scored']}** · generation: **{s['generation']}**. Metric: LongBench "
             "qa_f1 (macro over the 6 QA datasets). Per-layer eviction (operational spec §10).\n")

    L.append("## Macro qa_f1 by arm and budget (example-clustered bootstrap 95% CI)\n")
    L.append("| budget | full_kv | recent | keydiff | simbin | **simbin − keydiff (paired)** |")
    L.append("|---|---|---|---|---|---|")
    for frac, b in pb.items():
        m = b["macro"]
        L.append(f"| {float(frac)*100:.1f}% | {ci(m['full_kv'])} | {ci(m['recent'])} | {ci(m['keydiff'])} | "
                 f"{ci(m['simbin'])} | **{ci(b['paired_simbin_minus_keydiff'], 4)}** |")
    L.append("")

    L.append("## Retained combined-oracle utility (fraction of max-head oracle mass in cache)\n")
    L.append("| budget | recent | keydiff | simbin |")
    L.append("|---|---|---|---|")
    for frac, b in pb.items():
        r = b["retained_oracle"]
        L.append(f"| {float(frac)*100:.1f}% | {ci(r['recent'])} | {ci(r['keydiff'])} | {ci(r['simbin'])} |")
    L.append("")

    L.append("## Per-dataset qa_f1 (mean)\n")
    for frac, b in pb.items():
        L.append(f"### Budget {float(frac)*100:.1f}%\n")
        L.append("| dataset | full_kv | keydiff | simbin |")
        L.append("|---|---|---|---|")
        for ds, d in b["by_dataset"].items():
            L.append(f"| {ds} | {d['full_kv']:.3f} | {d['keydiff']:.3f} | {d['simbin']:.3f} |")
        L.append("")

    # trigger evaluation
    L.append("## Trigger for oracle-split extension & Phase D.2\n")
    L.append("Trigger = SimBin beats KeyDiff downstream (paired CI > 0) **AND** retains LESS combined "
             "oracle utility than KeyDiff.\n")
    triggered_any = False
    for frac, b in pb.items():
        paired = b["paired_simbin_minus_keydiff"]
        beats = paired.get("ci_low") is not None and paired["ci_low"] > 0
        ro = b["retained_oracle"]
        less_oracle = (ro["simbin"].get("point") is not None and ro["keydiff"].get("point") is not None
                       and ro["simbin"]["point"] < ro["keydiff"]["point"])
        trig = beats and less_oracle
        triggered_any = triggered_any or trig
        L.append(f"- **{float(frac)*100:.1f}%:** beats KeyDiff = {beats} (paired {ci(paired,4)}); retains less "
                 f"oracle = {less_oracle} (simbin {ci(ro['simbin'],3)} vs keydiff {ci(ro['keydiff'],3)}) → "
                 f"**{'TRIGGERED' if trig else 'not triggered'}**.")
    L.append(f"\n**Decision: {'RUN' if triggered_any else 'DO NOT run'} the oracle-split extension and "
             f"Phase D.2** (triggered at ≥1 budget: {triggered_any}).\n")

    L.append("## Conclusions\n")
    b25 = pb.get("0.25", list(pb.values())[-1])
    p25 = b25["paired_simbin_minus_keydiff"]
    L.append(f"- Primary contrast (25% budget): simbin − keydiff macro qa_f1 = **{ci(p25,4)}**.")
    L.append("- SimBin operational (per-layer concat-head centred LSH + Webster + oldest) vs global exact "
             "KeyDiff, both under identical budget + sink/recent protection, greedy generation.")
    L.append("- This is the DOWNSTREAM test the offline F/G null could not settle: oracle utility is a proxy; "
             "task accuracy is the target. The paired contrast + trigger above decide whether the SimBin "
             "advantage is real on task accuracy and whether it is a *different-tokens* effect (less oracle "
             "utility retained yet higher accuracy).")
    L.append("\n### Eval status\n- Greedy validation generation only; **no final eval / holdout / eval_v2** "
             f"(`eval_scored={s['eval_scored']}`). Eval remains locked.")
    L.append("\n### Next\n- Proceed to **Phase J (paper decision)**; run the oracle-split extension + D.2 "
             "only if triggered above.")

    out = os.path.join(REPO, "docs", "SIMBIN_STYLE_LONGBENCH_VALIDATION.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
