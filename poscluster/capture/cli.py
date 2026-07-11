"""G0 capture driver (handoff §8, §12.1, §15, §18).

Config- and manifest-driven capture of pre-/post-RoPE keys for every G0 document
across the frozen layer/head grid. Streams each document to disk immediately,
records full provenance, and refuses to run without the hash of a passing E0
report (handoff §11). This is the executable that performs the *frozen* G0
capture; it must not be run against frozen data until the protocol is FROZEN and
the document manifest is committed.

Usage:
    python -m poscluster.capture.cli --config configs/g0_capture.yaml
    python -m poscluster.capture.cli --config configs/e0_capture_probe.yaml --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
from datetime import datetime, timezone

import torch
import transformers
import yaml

from ..utils.hashing import sha256_file, sha256_json, sha256_text
from ..utils.seeds import seed_everything
from .llama_capture import capture_document, load_model_and_tokenizer, resolved_revision


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _environment(model) -> dict:
    import numpy
    import safetensors
    import scipy
    import sklearn
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "transformers": transformers.__version__,
        "sklearn": sklearn.__version__,
        "safetensors": safetensors.__version__,
        "scipy": scipy.__version__,
        "numpy": numpy.__version__,
        "hostname": platform.node(),
        "model_revision": resolved_revision(model),
    }


def _load_e0_gate(e0_report_path: str) -> str:
    """Return the E0 report hash iff it reports all_passed; else raise."""
    rep = json.load(open(e0_report_path))
    if not rep.get("all_passed"):
        raise SystemExit(f"E0 report {e0_report_path} is not all_passed; refusing to capture (handoff §11).")
    return rep.get("report_hash") or sha256_json(rep)


def run(config_path: str, dry_run: bool = False) -> dict:
    cfg = yaml.safe_load(open(config_path))
    config_hash = sha256_json(cfg)
    frozen_required = cfg.get("require_frozen_protocol", True)

    # protocol freeze guard
    protocol_path = cfg["provenance"]["protocol_file"]
    protocol_text = open(protocol_path).read()
    protocol_frozen = "**Status:** FROZEN" in protocol_text or "Status: FROZEN" in protocol_text
    if frozen_required and not protocol_frozen and not dry_run:
        raise SystemExit(
            f"Protocol {protocol_path} is not FROZEN; refusing frozen G0 capture. "
            "Set require_frozen_protocol: false only for pre-freeze probes."
        )

    e0_hash = _load_e0_gate(cfg["provenance"]["e0_report"])
    manifest = json.load(open(cfg["data"]["manifest"]))
    manifest_hash = sha256_file(cfg["data"]["manifest"])

    seed_everything(cfg.get("seed", 0))
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = os.path.join(cfg["output_dir"], run_id)
    os.makedirs(out_root, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if cfg["model"]["dtype"] == "bfloat16" else torch.float32
    layers = cfg["capture"]["layers"]
    heads = cfg["capture"]["kv_heads"]
    git_commit = _git_commit()

    docs = manifest["documents"]
    if dry_run:
        docs = docs[: cfg.get("dry_run_docs", 1)]

    backend = cfg["model"].get("attention_backend", "eager")
    model, tok = load_model_and_tokenizer(cfg["model"]["id"], dtype=dtype, device=device,
                                          attn_implementation=backend)
    env = _environment(model)
    env["attention_backend"] = backend

    summary = {"run_id": run_id, "captured": [], "failures": []}
    for doc in docs:
        text_path = doc["text_path"]
        text = open(text_path, encoding="utf-8").read()
        actual_text_sha = sha256_text(text)
        if actual_text_sha != doc["text_sha256"]:
            summary["failures"].append({"document_id": doc["document_id"],
                                        "error": "text_sha256 mismatch",
                                        "expected": doc["text_sha256"], "actual": actual_text_sha})
            continue
        cap_dir = os.path.join(out_root, "captures", doc["document_id"])
        metadata, _ = capture_document(
            model, tok, text,
            document_id=doc["document_id"], domain=doc["domain"],
            length_bucket=doc["stratum"], layers=layers, kv_heads=heads,
            out_dir=cap_dir, git_commit=git_commit, config_hash=config_hash,
            device=device, max_tokens=doc["target_tokens"],
            attn_chunk_size=cfg["capture"].get("attn_chunk_size", 2048),
        )
        summary["captured"].append({
            "document_id": doc["document_id"], "domain": doc["domain"],
            "stratum": doc["stratum"], "actual_token_count": metadata["actual_token_count"],
            "tensor_sha256": metadata["tensor_sha256"], "dir": cap_dir,
        })

    provenance = {
        "run_id": run_id, "created_at": _now(),
        "config_hash": config_hash,
        "config_path": config_path,
        "data_manifest_hash": manifest_hash,
        "protocol_file_hash": sha256_file(protocol_path),
        "protocol_frozen": protocol_frozen,
        "e0_report_hash": e0_hash,
        "e0_report_path": cfg["provenance"]["e0_report"],
        "git_commit": git_commit,
        "lukv_commit": _lukv_commit(),
        "model_id": cfg["model"]["id"],
        "model_revision": env["model_revision"],
        "dry_run": dry_run,
        "n_documents": len(summary["captured"]),
        "n_failures": len(summary["failures"]),
    }
    json.dump(provenance, open(os.path.join(out_root, "provenance.json"), "w"), indent=2)
    json.dump(env, open(os.path.join(out_root, "environment.json"), "w"), indent=2)
    json.dump(cfg, open(os.path.join(out_root, "resolved_config.yaml.json"), "w"), indent=2)
    json.dump(summary, open(os.path.join(out_root, "summary.json"), "w"), indent=2)
    with open(os.path.join(out_root, "failures.jsonl"), "w") as f:
        for fail in summary["failures"]:
            f.write(json.dumps(fail) + "\n")

    print(f"G0 capture{' (dry-run)' if dry_run else ''} -> {out_root}")
    print(f"  captured {len(summary['captured'])} docs, {len(summary['failures'])} failures")
    return provenance


def _lukv_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", "upstream/LU-KV", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description="G0 pre/post-RoPE key capture driver.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true",
                    help="capture only a few docs without requiring FROZEN protocol (pre-freeze probe)")
    args = ap.parse_args()
    run(args.config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
