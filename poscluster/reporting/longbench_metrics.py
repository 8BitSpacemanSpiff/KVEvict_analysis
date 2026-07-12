"""LongBench QA F1 metric (official qa_f1_score: SQuAD-style normalize + token F1,
max over ground truths). All six frozen datasets are QA → qa_f1_score."""
from __future__ import annotations

import re
import string
from collections import Counter

MAX_NEW_TOKENS = {"narrativeqa": 128, "qasper": 128, "multifieldqa_en": 64,
                  "hotpotqa": 32, "2wikimqa": 32, "musique": 32}


def normalize_answer(s: str) -> str:
    def remove_articles(t): return re.sub(r"\b(a|an|the)\b", " ", t)
    def white_space_fix(t): return " ".join(t.split())
    def remove_punc(t): return "".join(ch for ch in t if ch not in set(string.punctuation))
    return white_space_fix(remove_articles(remove_punc(s.lower())))


def _f1(prediction: str, ground_truth: str) -> float:
    pred = normalize_answer(prediction).split()
    gt = normalize_answer(ground_truth).split()
    common = Counter(pred) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    p = same / len(pred); r = same / len(gt)
    return 2 * p * r / (p + r)


def qa_f1_score(prediction: str, ground_truths) -> float:
    return max((_f1(prediction, gt) for gt in ground_truths), default=0.0)
