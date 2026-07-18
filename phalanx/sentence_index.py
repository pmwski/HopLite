"""
Offline corpus-side sentence index.  Precompute sentence embeddings for every
corpus passage ONCE; at query time sentence selection is a dot-product lookup
with ZERO encoder calls.  Files are tagged by encoder:
    data/sent_index/{ds}_{tag}_sent_emb.npy  +  _sent_meta.json
"""
from __future__ import annotations
import json
import re
import numpy as np

from phalanx.config import SENT_DIR
from phalanx.data import load

SENT = re.compile(r"(?<=[.!?])\s+")


def build(ds, enc, tag):
    embf = SENT_DIR / f"{ds}_{tag}_sent_emb.npy"
    metf = SENT_DIR / f"{ds}_{tag}_sent_meta.json"
    if embf.exists():
        print(f"[idx] {ds}/{tag}: exists, skip")
        return
    passages, t2i, questions, meta = load(ds)
    all_sents, offsets, cur = [], [], 0
    for p in passages:
        sents = [s for s in SENT.split(p["text"]) if s.strip()] or [p["text"]]
        offsets.append((cur, cur + len(sents)))
        all_sents.extend(sents); cur += len(sents)
    print(f"[idx] {ds}/{tag}: {len(passages)} passages -> {len(all_sents)} sentences; embedding...")
    E = enc.embed_passages(all_sents)
    np.save(embf, E.astype(np.float32))
    json.dump({"offsets": offsets, "sents": all_sents}, open(metf, "w"))
    print(f"[idx] {ds}/{tag}: wrote {E.shape}")


class SentIndex:
    def __init__(self, ds, tag):
        self.E = np.load(SENT_DIR / f"{ds}_{tag}_sent_emb.npy")
        m = json.load(open(SENT_DIR / f"{ds}_{tag}_sent_meta.json"))
        self.offsets = m["offsets"]; self.sents = m["sents"]

    def select(self, pid, v, budget=350):
        s, e = self.offsets[pid]
        if e - s <= 1:
            return self.sents[s] if e > s else ""
        Es = self.E[s:e]
        order = np.argsort(-(Es @ v))
        chosen, used = [], 0
        for i in order:
            L = len(self.sents[s + i])
            if used + L > budget and chosen:
                break
            chosen.append(int(i)); used += L + 1
        chosen.sort()
        return " ".join(self.sents[s + i] for i in chosen)[:budget]
