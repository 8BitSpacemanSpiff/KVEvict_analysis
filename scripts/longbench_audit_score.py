"""Full-KV LongBench audit score from the saved generated answers (reviewer).
Reports the official LongBench metric per dataset over the captured examples so we
know the decode oracle came from meaningful task behaviour. Does NOT filter by
correctness. Uses LU-KV's bundled LongBench metrics.
"""
import json, os, sys, glob
sys.path.insert(0, "upstream/LU-KV/evaluation/benchmarks/longbench")
from calculate_metrics import dataset2metric  # official LongBench metrics

def main(run_dir):
    s = json.load(open(os.path.join(run_dir, "summary.json")))
    from collections import defaultdict
    scores = defaultdict(list)
    for c in s["captured"]:
        g = json.load(open(os.path.join(c["dir"], "generated.json")))
        md = json.load(open(os.path.join(c["dir"], "metadata.json")))
        ds = md["dataset"]
        pred = g["generated"]["answer_text"]
        refs = g["reference_answers"]
        metric = dataset2metric[ds]
        scores[ds].append(max(metric(pred, r, all_classes=None) for r in refs))
    out = {ds: sum(v)/len(v) for ds, v in scores.items()}
    overall = sum(x for v in scores.values() for x in v) / sum(len(v) for v in scores.values())
    print("Full-KV LongBench audit score (per dataset):")
    for ds, sc in out.items(): print(f"  {ds}: {sc:.4f} (n={len(scores[ds])})")
    print(f"  overall: {overall:.4f}")
    json.dump({"per_dataset": out, "overall": overall}, open(os.path.join(run_dir, "longbench_audit_score.json"), "w"), indent=2)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("results/g1_longbench_capture/*/"))[-1].rstrip("/"))
