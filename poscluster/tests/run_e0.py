"""E0 self-test runner (handoff §11).

F1 scope: the partial E0 suite that proves the capture / RoPE-reconstruction /
global-offset machinery on an excluded dev prompt. Emits
`results/self_tests/<run_id>/report.{json,md}`; the JSON carries a boolean
`all_passed`. The G0 runner (later) refuses to run without the hash of a passing
E0 report.

Tests implemented here (F1):
  E0-T1 capture shapes / native KV heads
  E0-T2 position IDs
  E0-T3 RoPE reconstruction vs. model output
  E0-T4 serialization round-trip
  E0-T5 determinism (clustering labels + hashes)
  E0-T6 global-offset pairwise-cosine invariance
  E0-T7 global-offset ARI == 1 (rotated-centroid assignment)
  E0-T8 global-offset AMI invariance
  E0-T11 GQA KV-head mapping
Deferred to full E0 (later milestones): T9/T10 permutation & scaling geometry
change (interventions modules), T12 leakage separation (needs oracle/selector).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone

import numpy as np
import torch
import yaml
from safetensors.torch import load_file

from ..capture.hooks import capture_keys as capture_keys_ctx
from ..capture.llama_capture import capture_document, load_model_and_tokenizer, resolved_revision
from ..capture.rope import RopeConfig, apply_rope
from ..capture.schema import tensor_name
from ..clustering.spherical_kmeans import spherical_kmeans
from ..interventions.global_offset import check_global_offset_invariance
from ..interventions.permutation import permute_positions
from ..interventions.scaling import scale_positions
from ..utils.hashing import sha256_json
from ..utils.seeds import seed_everything


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def build_dev_prompt(tokenizer, target_tokens: int) -> str:
    base = (
        "In transformer models the key-value cache grows linearly with sequence "
        "length, which makes long-context inference expensive. Rotary position "
        "embeddings rotate each key vector by an angle that depends on its "
        "position, entangling positional information into the post-rotation key "
        "geometry. This development prompt is deliberately excluded from all gate "
        "data and exists only to exercise the capture and reconstruction pipeline. "
    )
    text = base
    while len(tokenizer(text)["input_ids"]) < target_tokens:
        text += base
    ids = tokenizer(text)["input_ids"]
    # truncate to target by decoding a prefix of tokens
    ids = ids[:target_tokens]
    return tokenizer.decode(ids[1:] if ids and ids[0] == tokenizer.bos_token_id else ids)


def _pass(cond: bool) -> str:
    return "PASS" if cond else "FAIL"


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    seed_everything(cfg["clustering"]["seeds"][0])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = os.path.join(cfg["output_dir"], run_id)
    cap_dir = os.path.join(out_root, "captures", "dev_001")
    os.makedirs(out_root, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if cfg["model"]["dtype"] == "bfloat16" else torch.float32
    model, tok = load_model_and_tokenizer(cfg["model"]["id"], dtype=dtype, device=device)
    cfgm = model.config
    rc = RopeConfig.from_model_config(cfgm)

    layers = cfg["capture"]["layers"]
    heads = cfg["capture"]["kv_heads"]
    text = build_dev_prompt(tok, cfg["dev_prompt"]["target_tokens"])

    config_hash = sha256_json(cfg)
    metadata, caps = capture_document(
        model, tok, text,
        document_id="dev_001", domain="dev", length_bucket="dev",
        layers=layers, kv_heads=heads,
        out_dir=cap_dir, git_commit=git_commit(), config_hash=config_hash, device=device,
    )
    seq = metadata["actual_token_count"]
    positions = np.arange(seq)

    tests: list[dict] = []

    def add(name, passed, detail):
        tests.append({"test": name, "passed": bool(passed), "detail": detail})

    # ---- E0-T1 shapes / native KV heads ----
    n_kv = cfgm.num_key_value_heads
    hd = rc.head_dim
    shape_ok = True
    for l in layers:
        for stage in ("pre", "post"):
            t = caps[l][stage]
            if tuple(t.shape) != (1, n_kv, seq, hd):
                shape_ok = False
    add("E0-T1_shapes", shape_ok,
        {"expected": [1, n_kv, seq, hd], "num_key_value_heads": n_kv, "head_dim": hd})

    # ---- E0-T2 position IDs ----
    saved = load_file(os.path.join(cap_dir, "keys.safetensors"))
    pos_saved = saved["position_ids"].numpy()
    pos_ok = np.array_equal(pos_saved, positions)
    add("E0-T2_position_ids", pos_ok, {"first5": pos_saved[:5].tolist(), "seq": seq})

    # ---- E0-T3 RoPE reconstruction (FROZEN rule: docs/SPEC_T3_rope_reconstruction.md) ----
    tol = cfg["rope_reconstruction_tolerance"]
    pos_t = torch.arange(seq, dtype=torch.float32)
    per_pair: dict[tuple[int, int], dict] = {}

    # Gate B — native BF16 fidelity: reconstruct through the model's BF16 path.
    bf16_min_cos = 1.0
    for l in layers:
        pre_bf16 = caps[l]["pre"][0]     # bf16 native
        post_bf16 = caps[l]["post"][0]   # bf16 native
        for h in heads:
            recon_bf16 = apply_rope(pre_bf16[h], pos_t, rc)  # apply_rope casts cos/sin to bf16
            rf = recon_bf16.to(torch.float32)
            pf = post_bf16[h].to(torch.float32)
            d = (rf - pf).abs()
            cos = float(torch.nn.functional.cosine_similarity(rf, pf, dim=-1).mean())
            bf16_min_cos = min(bf16_min_cos, cos)
            per_pair[(l, h)] = {"layer": l, "head": h, "bf16_max_abs": float(d.max()),
                                "bf16_mean_abs": float(d.mean()), "bf16_cos": cos}
    bf16_ok = bf16_min_cos >= tol["bf16_fidelity"]["min_cosine_similarity"]

    # Gate A — FP32 correctness oracle: reconstruct from an FP32 model copy and
    # torch.testing.assert_close(atol, rtol) per tensor.
    atol = float(tol["fp32_correctness"]["atol"])
    rtol = float(tol["fp32_correctness"]["rtol"])
    fp32_model, _ = load_model_and_tokenizer(cfg["model"]["id"], dtype=torch.float32, device=device)
    with capture_keys_ctx(fp32_model, layers) as fcaps:
        fp32_model(input_ids=torch.tensor([saved["token_ids"].tolist()], device=device),
                   position_ids=torch.arange(seq, device=device).unsqueeze(0), use_cache=False)
    del fp32_model
    torch.cuda.empty_cache()

    fp32_ok = True
    fp32_worst_max_abs, fp32_sum_abs, fp32_min_cos, npairs = 0.0, 0.0, 1.0, 0
    for l in layers:
        pre = fcaps[l]["pre"][0].to(torch.float32)
        post = fcaps[l]["post"][0].to(torch.float32)
        for h in heads:
            recon = apply_rope(pre[h], pos_t, rc)
            ref = post[h]
            try:
                torch.testing.assert_close(recon, ref, atol=atol, rtol=rtol)
                pair_ok = True
            except AssertionError:
                pair_ok = False
                fp32_ok = False
            d = (recon - ref).abs()
            cos = float(torch.nn.functional.cosine_similarity(recon, ref, dim=-1).mean())
            fp32_worst_max_abs = max(fp32_worst_max_abs, float(d.max()))
            fp32_sum_abs += float(d.mean())
            fp32_min_cos = min(fp32_min_cos, cos)
            npairs += 1
            per_pair[(l, h)].update({"fp32_max_abs": float(d.max()), "fp32_mean_abs": float(d.mean()),
                                     "fp32_cos": cos, "fp32_assert_close_pass": pair_ok})

    t3_ok = fp32_ok and bf16_ok
    add("E0-T3_rope_reconstruction", t3_ok, {
        "rule": "FROZEN (docs/SPEC_T3_rope_reconstruction.md)",
        "gate_A_fp32_correctness": {
            "passed": fp32_ok, "atol": atol, "rtol": rtol, "n_pairs": npairs,
            "worst_case_max_abs": fp32_worst_max_abs,
            "worst_case_mean_abs": fp32_sum_abs / npairs,
            "minimum_cosine_similarity": fp32_min_cos},
        "gate_B_bf16_fidelity": {
            "passed": bf16_ok, "minimum_cosine_similarity": bf16_min_cos,
            "min_cosine_required": tol["bf16_fidelity"]["min_cosine_similarity"],
            "max_abs_informational": max(p["bf16_max_abs"] for p in per_pair.values()),
            "mean_abs_informational": sum(p["bf16_mean_abs"] for p in per_pair.values()) / len(per_pair)},
        "per_pair": list(per_pair.values()),
    })

    # ---- E0-T4 serialization round-trip ----
    l0, h0 = layers[0], heads[0]
    reloaded = saved[tensor_name(l0, h0, "pre_rope")]
    orig = caps[l0]["pre"][0][h0]
    t4_ok = torch.equal(reloaded, orig)
    add("E0-T4_serialization", t4_ok, {"tensor": tensor_name(l0, h0, "pre_rope")})

    # ---- E0-T5 determinism ----
    post0 = caps[l0]["post"][0][h0].to(torch.float32).numpy()
    r1 = spherical_kmeans(post0, n_clusters=8, seed=101)
    r2 = spherical_kmeans(post0, n_clusters=8, seed=101)
    labels_equal = np.array_equal(r1.labels, r2.labels)
    hash_equal = sha256_json(r1.labels.tolist()) == sha256_json(r2.labels.tolist())
    add("E0-T5_determinism", labels_equal and hash_equal,
        {"labels_equal": labels_equal, "hash_equal": hash_equal, "converged": r1.converged})

    # ---- E0-T6/7/8 global-offset invariance ----
    delta = cfg["global_offset_control"]["offset"]
    C = cfg["clustering"]["cluster_counts"][0]
    seed = cfg["clustering"]["seeds"][0]
    pre0 = caps[l0]["pre"][0][h0].to(torch.float32).numpy()
    go = check_global_offset_invariance(pre0, positions, rc, delta, n_clusters=C, seed=seed)
    add("E0-T6_global_offset_cosine", go["cosine_invariant"],
        {"max_pairwise_cosine_diff": go["max_pairwise_cosine_diff"]})
    add("E0-T7_global_offset_ari", go["ari_is_one"], {"ari": go["ari"]})
    add("E0-T8_global_offset_ami", go["ami_invariant"],
        {"ami_orig": go["ami_orig"], "ami_offset": go["ami_offset"], "ami_diff": go["ami_diff"]})

    # ---- E0-T9 permutation intervention (relative geometry changes) ----
    pre0_t = caps[l0]["pre"][0][h0].to(torch.float32)
    post0_real = caps[l0]["post"][0][h0].to(torch.float32)
    perm_meta = permute_positions(positions, seed)
    post_perm = apply_rope(pre0_t, torch.as_tensor(perm_meta["new_positions"], dtype=torch.float32), rc)
    perm_changed = not torch.allclose(post_perm, post0_real, atol=1e-2)
    perm_repro = permute_positions(positions, seed)["permutation_sha256"] == perm_meta["permutation_sha256"]
    add("E0-T9_permutation", perm_changed and perm_meta["multiset_preserved"] and perm_repro,
        {"geometry_changed": perm_changed, "multiset_preserved": perm_meta["multiset_preserved"],
         "permutation_sha256": perm_meta["permutation_sha256"][:16], "reproducible": perm_repro})

    # ---- E0-T10 scaling intervention (relative geometry changes; positions correct) ----
    scale_meta = scale_positions(positions, 2, cfgm.max_position_embeddings)
    post_scaled = apply_rope(pre0_t, torch.as_tensor(scale_meta["new_positions"], dtype=torch.float32), rc)
    scale_changed = not torch.allclose(post_scaled, post0_real, atol=1e-2)
    positions_correct = np.array_equal(scale_meta["new_positions"], positions * 2)
    add("E0-T10_scaling", scale_changed and positions_correct and scale_meta["within_domain"],
        {"geometry_changed": scale_changed, "positions_correct": positions_correct,
         "max_scaled_position": scale_meta["max_scaled_position"],
         "max_position_embeddings": cfgm.max_position_embeddings})

    # ---- E0-T11 GQA mapping ----
    n_rep = cfgm.num_attention_heads // cfgm.num_key_value_heads
    heads_valid = all(h < n_kv for h in heads)
    t11_ok = (caps[l0]["pre"].shape[1] == n_kv) and heads_valid and (n_rep * n_kv == cfgm.num_attention_heads)
    add("E0-T11_gqa_mapping", t11_ok,
        {"num_attention_heads": cfgm.num_attention_heads, "num_key_value_heads": n_kv,
         "query_heads_per_kv": n_rep})

    all_passed = all(t["passed"] for t in tests)
    report = {
        "run_id": run_id,
        "e0_partial": True,
        "note": "E0 (T1-T11). Only T12 (leakage separation) deferred to a later "
                "milestone (needs oracle/selector).",
        "protocol_version": cfg["protocol_version"],
        "frozen": cfg.get("frozen", False),
        "model_id": cfg["model"]["id"],
        "model_is_scientific_target": cfg["model"]["id"] == "meta-llama/Llama-3.1-8B-Instruct",
        "model_revision": resolved_revision(model),
        "seq_len": seq,
        "git_commit": git_commit(),
        "config_hash": config_hash,
        "tests": tests,
        "all_passed": all_passed,
    }
    report["report_hash"] = sha256_json(report)

    with open(os.path.join(out_root, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    _write_md(os.path.join(out_root, "report.md"), report)
    print(f"E0 partial report -> {out_root}/report.json  all_passed={all_passed}")
    for t in tests:
        print(f"  [{_pass(t['passed'])}] {t['test']}")
    return report


def _write_md(path: str, report: dict) -> None:
    lines = [
        f"# E0 self-test report (partial, F1) — {report['run_id']}",
        "",
        f"- Model: `{report['model_id']}` (scientific target: {report['model_is_scientific_target']})",
        f"- Protocol: v{report['protocol_version']} (frozen={report['frozen']})",
        f"- git: `{report['git_commit'][:12]}`  seq_len: {report['seq_len']}",
        f"- **all_passed: {report['all_passed']}**",
        "",
        "| Test | Result | Detail |",
        "|------|--------|--------|",
    ]
    for t in report["tests"]:
        res = "✅ PASS" if t["passed"] else "❌ FAIL"
        lines.append(f"| {t['test']} | {res} | `{json.dumps(t['detail'])[:120]}` |")
    lines += ["", f"report_hash: `{report['report_hash']}`", ""]
    open(path, "w").write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="Run the E0 (partial, F1) self-test suite.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    report = run(args.config)
    raise SystemExit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
