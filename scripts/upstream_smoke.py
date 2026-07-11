"""Untouched-upstream smoke: run kvpress KeyDiffPress end-to-end through the
LU-KV `kv-press-text-generation` pipeline.

This exercises the *unmodified* upstream code path (no poscluster code involved).
By default it uses a small OPEN Llama-architecture model so the smoke needs no
gated weights, while still driving the exact transformers Llama attention / RoPE
path used by the scientific target. Override MODEL to point at the gated
meta-llama/Llama-3.1-8B-Instruct once an HF token is available.

Usage:
    python scripts/upstream_smoke.py            # small open proxy model
    MODEL=meta-llama/Llama-3.1-8B-Instruct python scripts/upstream_smoke.py
"""
import json
import os
import sys

import torch
import transformers
from transformers import pipeline

import kvpress
from kvpress import KeyDiffPress

MODEL = os.environ.get("MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
RATIO = float(os.environ.get("COMPRESSION_RATIO", "0.5"))
OUT = os.environ.get("SMOKE_OUT", "results/upstream_smoke/smoke_result.json")


def main() -> int:
    context = (
        "KVPress implements KV-cache compression for transformers. "
        "KeyDiff is a training-free eviction method that scores tokens by the "
        "cosine distance of each key to the mean key direction and evicts the "
        "least distinctive tokens. LU-KV extends this with head-wise budget "
        "allocation. "
    ) * 6
    question = "What does KeyDiff use to score tokens?"

    pipe = pipeline(
        "kv-press-text-generation",
        model=MODEL,
        device="cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype=torch.bfloat16,
    )
    press = KeyDiffPress(compression_ratio=RATIO)
    out = pipe(context, question=question, press=press)

    result = {
        "model": MODEL,
        "press": f"KeyDiffPress(compression_ratio={RATIO})",
        "transformers": transformers.__version__,
        "kvpress_file": kvpress.__file__,
        "pipeline_class": type(pipe).__name__,
        "question": question,
        "answer": out["answer"],
        "smoke_ok": True,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(result, open(OUT, "w"), indent=2)
    print(json.dumps({k: result[k] for k in ("model", "press", "pipeline_class")}, indent=2))
    print("ANSWER:", result["answer"][:200].replace("\n", " "))
    print("SMOKE_OK ->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
