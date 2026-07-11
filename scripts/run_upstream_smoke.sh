#!/usr/bin/env bash
# Untouched-upstream KeyDiff/LU-KV smoke (handoff §4.1, §18).
# Proves the pinned LU-KV/kvpress install runs end-to-end. Uses a small OPEN
# Llama-arch model by default (no gated weights); set MODEL to the gated
# Llama-3.1-8B-Instruct once an HF token is configured.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

# shellcheck disable=SC1091
source .venv/bin/activate
export HF_HOME="${HF_HOME:-$HERE/.hf_cache}"

echo "== upstream smoke =="
echo "LU-KV commit: $(git -C upstream/LU-KV rev-parse HEAD)"
python scripts/upstream_smoke.py
