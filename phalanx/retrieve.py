"""
HopLite one-shot retriever: dense frontier -> lexical entity chain.
Used both as a standalone reserve list and as one of Phalanx's frontier directions.

Latency-lossless optimizations (same candidate set, same order):
  * `scores` lets the caller pass a precomputed C @ qvec (reused from the batched
    frontier matmul) instead of recomputing it.
  * per-passage capitalized-mention -> title links are precomputed once per corpus
    (query-independent) instead of re-running the regex every query.
"""
from __future__ import annotations
import re
import numpy as np

from phalanx.metrics import unique_top_k

CAP = re.compile(r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+){0,5})\b")

_ELINKS = {}   # id(title2ids) -> list[pid] -> ordered linked pids from CAP mentions


def build_entity_links(passages, title2ids):
    """Precompute, per passage, the ordered list of pids its capitalized mentions
    resolve to (query-independent). Preserves regex order + duplicates so the
    runtime `pid not in linked` dedup reproduces the original exactly."""
    key = id(title2ids)
    el = _ELINKS.get(key)
    if el is None:
        el = [[title2ids[m][0] for m in CAP.findall(p["text"]) if m in title2ids]
              for p in passages]
        _ELINKS[key] = el
    return el


def retrieve(qvec, C, passages, title2ids, method, top_n=100, k=5, scores=None):
    scores = (C @ qvec) if scores is None else scores
    order = np.argsort(-scores)
    if method == "dense":
        return unique_top_k([int(p) for p in order[:k * 3]], k)
    # HopLite: dense frontier -> entity chain
    frontier = [int(p) for p in order[:top_n]]
    first = frontier[0]
    first_text = passages[first]["text"].lower()
    linked = []
    # (A) frontier passages whose title is named in the first passage text
    for p in frontier[1:]:
        if passages[p]["title"].lower() in first_text:
            linked.append(p)
    # (B) capitalized mentions in top-2 frontier -> title index (precomputed)
    el = build_entity_links(passages, title2ids)
    for src in frontier[:2]:
        for pid in el[src]:
            if pid != first and pid not in linked:
                linked.append(pid)
    linked = list(dict.fromkeys(linked))
    rank = {p: i for i, p in enumerate(frontier)}
    inf = sorted([p for p in linked if p in rank], key=lambda p: rank[p])
    off = [p for p in linked if p not in rank]
    sel = [first] + inf + off
    sel += [p for p in frontier if p not in sel]
    return unique_top_k([int(p) for p in sel], k)
