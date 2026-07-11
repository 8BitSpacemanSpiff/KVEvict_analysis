"""Content hashing for provenance (handoff §8.4/§15)."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import torch


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    """Deterministic hash of a tensor's exact bytes (contiguous, cpu)."""
    t = t.detach().to("cpu").contiguous()
    return sha256_bytes(t.numpy().tobytes())


def sha256_json(obj: Any) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":")))
