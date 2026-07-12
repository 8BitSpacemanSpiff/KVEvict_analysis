"""Phase I — blockwise KV-cache eviction + greedy generation (operational spec).

A custom prefill/generate loop over a transformers DynamicCache. The prompt is prefilled
in blocks; after each block the per-layer eviction trims the cache to the budget (keeping
protected sink+recent tokens). Post-RoPE keys are baked into the cache, so eviction just
drops columns; explicit position_ids keep the new-token RoPE at true absolute positions.
Per-layer eviction with a uniform budget ⇒ uniform cache length across layers (different
token SETS per layer), so the attention mask stays uniform.
"""
from __future__ import annotations

import numpy as np
import torch

from ..capture.eager_chunked import chunked_eager


class Evictor:
    """Base: maintains per-layer retained absolute positions and trims the cache."""

    def __init__(self, n_layers, n_sink=4, n_recent=128, seed=0):
        self.n_sink, self.n_recent, self.seed = n_sink, n_recent, seed
        self.pos = [None] * n_layers            # per-layer list of retained absolute positions

    def reset(self, n_layers):
        self.pos = [None] * n_layers

    def _keep_indices(self, layer, keys, positions, budget):
        """Return indices (into the current cache) to KEEP. Override per method. `keys`:
        [H, cur, d] post-RoPE for this layer; `positions`: [cur] absolute positions."""
        raise NotImplementedError

    def apply(self, cache, budget):
        for l in range(len(cache.key_cache)):
            k = cache.key_cache[l]              # [1, H, cur, d]
            cur = k.shape[2]
            if self.pos[l] is None:
                self.pos[l] = np.arange(cur)
            else:
                # newly appended tokens get the next absolute positions
                grown = cur - len(self.pos[l])
                if grown > 0:
                    start = int(self.pos[l][-1]) + 1 if len(self.pos[l]) else 0
                    self.pos[l] = np.concatenate([self.pos[l], np.arange(start, start + grown)])
            if cur <= budget:
                continue
            keys = k[0].float()                 # [H, cur, d]
            keep = self._keep_indices(l, keys, self.pos[l], budget)
            keep = np.sort(np.asarray(keep))
            idx = torch.as_tensor(keep, device=k.device, dtype=torch.long)
            cache.key_cache[l] = k.index_select(2, idx).contiguous()
            cache.value_cache[l] = cache.value_cache[l].index_select(2, idx).contiguous()
            self.pos[l] = self.pos[l][keep]

    def _protected(self, positions, total_len, budget):
        """Indices always kept: first n_sink (abs pos < n_sink) + most recent n_recent."""
        prot = np.zeros(len(positions), bool)
        prot |= positions < self.n_sink
        prot |= positions >= (positions.max() - self.n_recent + 1)
        return prot


class NoOpEvictor(Evictor):
    def _keep_indices(self, layer, keys, positions, budget):
        return np.arange(len(positions))       # never evict


class RecentEvictor(Evictor):
    """StreamingLLM-style: keep protected sinks + the most-recent tokens up to budget."""
    def _keep_indices(self, layer, keys, positions, budget):
        prot = self._protected(positions, None, budget)
        keep = prot.copy()
        remaining = budget - int(prot.sum())
        if remaining > 0:
            nonprot = np.nonzero(~prot)[0]
            recent = nonprot[np.argsort(positions[nonprot])[::-1][:remaining]]
            keep[recent] = True
        return np.nonzero(keep)[0]


class KeyDiffEvictor(Evictor):
    """Per-layer eviction by mean-over-heads exact normalized-anchor KeyDiff score
    (keep highest = most distinctive)."""
    def _keep_indices(self, layer, keys, positions, budget):
        U = keys / keys.norm(dim=-1, keepdim=True).clamp_min(1e-6)      # [H, cur, d]
        a = U.mean(dim=1); a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        score = (-(U * a.unsqueeze(1)).sum(-1)).mean(0).cpu().numpy()   # mean over heads [cur]
        prot = self._protected(positions, None, budget)
        keep = prot.copy()
        remaining = budget - int(prot.sum())
        if remaining > 0:
            nonprot = np.nonzero(~prot)[0]
            top = nonprot[np.argsort(score[nonprot])[::-1][:remaining]]
            keep[top] = True
        return np.nonzero(keep)[0]


class SimBinEvictor(Evictor):
    """Centred post-RoPE per-layer LSH (concat-head keys) + Webster evictions +
    oldest-within-bin, on the non-protected pool (spec §1)."""
    def __init__(self, n_layers, n_sink=4, n_recent=128, seed=0, max_bits=8):
        super().__init__(n_layers, n_sink, n_recent, seed)
        self.max_bits = max_bits
        self._basis_gpu = {}                # (dim, device) -> [dim, max_bits] on device

    def _hyperplanes(self, dim, bits, device):
        key = (dim, str(device))
        if key not in self._basis_gpu:
            from .hyperplanes import make_hyperplanes
            hp = make_hyperplanes(dim, min(self.max_bits, dim), self.seed)
            self._basis_gpu[key] = torch.tensor(hp, dtype=torch.float32, device=device)
        return self._basis_gpu[key][:, :bits]

    def _keep_indices(self, layer, keys, positions, budget):
        from .hyperplanes import num_bits_for_length
        from .webster import webster_evictions
        H, cur, d = keys.shape
        Kc = keys - keys.mean(dim=1, keepdim=True)                      # centre per head (GPU)
        kcat = Kc.permute(1, 0, 2).reshape(cur, H * d)                  # [cur, H*d] (GPU)
        bits = max(1, min(self.max_bits, num_bits_for_length(cur, "primary")))
        Hpl = self._hyperplanes(H * d, bits, keys.device)              # [H*d, bits] (GPU)
        b = (kcat @ Hpl >= 0).to(torch.int64)                          # [cur, bits] (GPU)
        powers = (1 << torch.arange(bits, device=keys.device, dtype=torch.int64))
        labels = (b * powers).sum(1).cpu().numpy()                      # [cur] -> CPU (small)
        prot = self._protected(positions, None, budget)
        E = cur - budget
        evict = np.zeros(cur, bool)
        nonprot = np.nonzero(~prot)[0]
        if E > 0 and len(nonprot):
            lab_np = labels[nonprot]
            uniq = np.unique(lab_np)
            occ = np.array([(lab_np == u).sum() for u in uniq])
            e = webster_evictions(occ, min(E, int(occ.sum())))
            for g, ug in enumerate(uniq):
                eg = int(e[g])
                if eg <= 0:
                    continue
                members = nonprot[lab_np == ug]
                oldest = members[np.argsort(positions[members])[:eg]]   # smallest position first
                evict[oldest] = True
        return np.nonzero(~evict)[0]


def generate_with_eviction(model, tok, prompt_ids, evictor, budget, max_new_tokens,
                           block=128, chunk=2048, return_prefill_state=False):
    """Greedy generation under blockwise per-layer eviction. Returns generated token ids
    (or (ids, per-layer retained-position snapshot after prefill) if requested)."""
    from transformers import DynamicCache
    device = prompt_ids.device
    n = prompt_ids.shape[1]
    cache = DynamicCache()
    evictor.reset(model.config.num_hidden_layers)
    out = None
    with torch.inference_mode():
        for start in range(0, n, block):
            end = min(start + block, n)
            pos = torch.arange(start, end, device=device).unsqueeze(0)
            with chunked_eager(chunk):
                out = model(input_ids=prompt_ids[:, start:end], position_ids=pos,
                            past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            evictor.apply(cache, budget)
        prefill_pos = [None if p is None else np.asarray(p).copy() for p in evictor.pos]
        logits = out.logits[:, -1, :]
        generated = []
        cur = n
        eos = tok.eos_token_id
        for _ in range(max_new_tokens):
            nxt = int(logits.argmax(-1).item())
            generated.append(nxt)
            if nxt == eos:
                break
            pos = torch.tensor([[cur]], device=device)
            out = model(input_ids=torch.tensor([[nxt]], device=device), position_ids=pos,
                        past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            # blockwise generation eviction: let the cache grow up to one block past budget,
            # then trim (per-token eviction is both wasteful and not the spec's blockwise rule)
            if cache.key_cache[0].shape[2] >= budget + block:
                evictor.apply(cache, budget)
            logits = out.logits[:, -1, :]
            cur += 1
    return (generated, prefill_pos) if return_prefill_state else generated


def realized_cache_len(cache):
    return [c.shape[2] for c in cache.key_cache]
