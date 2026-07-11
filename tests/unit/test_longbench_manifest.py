"""Deterministic LongBench manifest / loader / hash test (reviewer #13).

Verifies that the committed manifest's prompt token spans and hashes recompute
exactly from the cached official example + pinned tokenizer — i.e. the loader is
deterministic and the frozen spans/hashes are correct. CPU (tokenizer only).
"""
import hashlib
import json
import os

import numpy as np
import pytest

MANIFEST = "data_manifests/g1_longbench_v1.json"


@pytest.mark.skipif(not os.path.exists(MANIFEST), reason="LongBench manifest not built")
def test_manifest_spans_and_hashes_recompute():
    from transformers import AutoTokenizer
    from poscluster.longbench.prompts import prompt_token_spans, PROMPT_TEMPLATE_SHA256

    m = json.load(open(MANIFEST))
    assert m["split"] == "validation"
    assert m["prompt_template_sha256"] == PROMPT_TEMPLATE_SHA256
    tok = AutoTokenizer.from_pretrained(m["model_id"], revision=m["model_revision"])

    # balance + strata sanity
    from collections import Counter
    by_stratum = Counter(d["stratum"] for d in m["documents"])
    assert set(by_stratum) == {"4k", "16k"}

    # check a few documents recompute exactly (deterministic)
    for doc in m["documents"][:4]:
        ex = json.load(open(doc["local_example_path"]))
        assert hashlib.sha256(ex["context"].encode()).hexdigest() == doc["context_sha256"]
        assert hashlib.sha256(ex["input"].encode()).hexdigest() == doc["question_sha256"]
        sp = prompt_token_spans(tok, doc["dataset"], ex["context"], ex["input"])
        assert sp["context_token_start"] == doc["context_token_start"]
        assert sp["context_token_end"] == doc["context_token_end"]
        assert sp["question_token_start"] == doc["question_token_start"]
        assert sp["prompt_token_count"] == doc["prompt_token_count"]
        ex_hash = hashlib.sha256(np.array(sp["input_ids"], dtype=np.int64).tobytes()).hexdigest()
        assert ex_hash == doc["example_token_ids_sha256"]
        lo, hi = m["strata"][doc["stratum"]]
        assert lo <= doc["prompt_token_count"] <= hi
