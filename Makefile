SHELL := /bin/bash
VENV := .venv
PY := $(VENV)/bin/python
export HF_HOME ?= $(CURDIR)/.hf_cache

.PHONY: setup upstream-smoke test test-gpu e0 g0-capture g0-analysis g1-validation g1-eval tables

setup:
	python3 -m venv --system-site-packages $(VENV)
	$(PY) -m pip install "transformers==4.53.0" "safetensors>=0.4.3" "scikit-learn>=1.4" \
		"scipy>=1.11" "pyyaml>=6.0" "cachetools>=5.5.2,<6" "protobuf>=5.27.2,<6" \
		datasets pandas accelerate requests sentencepiece pytest
	$(PY) -m pip install -e upstream/LU-KV --no-deps

upstream-smoke:
	bash scripts/run_upstream_smoke.sh

test:
	$(PY) -m pytest tests/unit -q

test-gpu:
	$(PY) -m pytest tests -q -m gpu

e0:
	$(PY) -m poscluster.tests.run_e0 --config configs/e0_dev.yaml

# --- deferred to later milestones (not implemented in F1) ---
g0-capture:
	@echo "M2: python -m poscluster.capture.cli --config configs/g0_capture.yaml (blocked: needs frozen protocol + HF token)"
g0-analysis:
	@echo "M2: python -m poscluster.gates.g0 --config configs/g0.yaml (not yet implemented)"
g1-validation:
	@echo "M3: python -m poscluster.gates.g1 --config configs/g1_validation.yaml (not yet implemented)"
g1-eval:
	@echo "M3: python -m poscluster.gates.g1 --config configs/g1_eval.yaml (not yet implemented)"
tables:
	@echo "python -m poscluster.reporting.tables --run-dir <run_dir> (not yet implemented)"
