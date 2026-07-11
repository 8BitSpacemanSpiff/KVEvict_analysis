"""Serialize captures to SafeTensors + JSON (handoff §8.4)."""
from __future__ import annotations

import json
import os

import torch
from safetensors.torch import save_file

from ..utils.hashing import sha256_file
from .schema import tensor_name


def write_capture(
    out_dir: str,
    tensors_by_layer_head: dict[tuple[int, int], dict[str, torch.Tensor]],
    aux: dict[str, torch.Tensor],
    metadata_builder,
) -> dict:
    """Write keys.safetensors + metadata.json for one document.

    tensors_by_layer_head: {(layer, head): {'pre_rope': T[seq,hd], 'post_rope': T[seq,hd]}}
    aux: extra tensors to store (e.g. token_ids, position_ids) under top-level names.
    metadata_builder: callable(tensor_sha256) -> metadata dict (so the hash of the
        written tensor file can be embedded).
    """
    os.makedirs(out_dir, exist_ok=True)
    flat: dict[str, torch.Tensor] = {}
    for (layer, head), stages in tensors_by_layer_head.items():
        for stage, t in stages.items():
            flat[tensor_name(layer, head, stage)] = t.contiguous()
    for name, t in aux.items():
        flat[name] = t.contiguous()

    tensor_path = os.path.join(out_dir, "keys.safetensors")
    save_file(flat, tensor_path)
    tensor_sha = sha256_file(tensor_path)

    metadata = metadata_builder(tensor_sha)
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    return metadata
