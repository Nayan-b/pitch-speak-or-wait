"""Causal relevance signal: cosine similarity between the candidate message and the
last K turns, computed with a small local sentence-transformers model.

r[t-1] = cos(embed(message), embed(turns t-K+1..t))   for t = 1..n_turns
Only turns up to t are used, so policies built on r are causal (replay-safe).
Cached to results/relevance_cache.npz.
"""
from __future__ import annotations

import os

import numpy as np

from pitch_metrics import HERE, load_items

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
K = 3
CACHE = os.path.join(HERE, "results", f"relevance_cache_k{K}.npz")


def context_strings(turns, k=K):
    out = []
    for i in range(len(turns)):
        ctx = turns[max(0, i - k + 1): i + 1]
        out.append(" \n".join(f"{t['speaker']}: {t['text']}" for t in ctx))
    return out


def compute(items=None, k=K, cache=CACHE) -> dict:
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["rel"].item()
    from sentence_transformers import SentenceTransformer
    items = items or load_items()
    model = SentenceTransformer(MODEL, device="cpu")
    conv_ctx = {}
    for it in items:
        if it.conv_id not in conv_ctx:
            e = model.encode(context_strings(it.turns, k), batch_size=64,
                             normalize_embeddings=True, show_progress_bar=False)
            conv_ctx[it.conv_id] = e
    msgs = model.encode([it.message for it in items], batch_size=64,
                        normalize_embeddings=True, show_progress_bar=False)
    rel = {it.item_id: conv_ctx[it.conv_id] @ m for it, m in zip(items, msgs)}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, rel=np.array(rel, dtype=object))
    return rel


if __name__ == "__main__":
    r = compute()
    v = np.concatenate(list(r.values()))
    print(len(r), "items; relevance mean %.3f sd %.3f min %.3f max %.3f" % (v.mean(), v.std(), v.min(), v.max()))
