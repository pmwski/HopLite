"""
psi: the trained cross-encoder selector.
psi(Q + accumulated evidence, candidate title+text) -> relevance logit.
Base: cross-encoder/ms-marco-MiniLM-L6-v2 (22M), fine-tuned with InfoNCE.
Hard negatives = blocker proxy: frontier non-gold candidates that outscore the
gold under the concat direction (the causally-binding distractors).

Encoder-agnostic: build_data / evaluate take the encoder + its precomputed
corpus embeddings, so psi is retrained on whatever encoder's frontier geometry
(e.g. NV-Embed-v2) you point it at.
"""
from __future__ import annotations
import json
import numpy as np
import torch
import torch.nn.functional as F

from phalanx.config import DATA, FILES, DEV_START, L
from phalanx.data import load
from phalanx.sentence_index import SentIndex
from phalanx.frontier import frontier_at, doc_text
from phalanx.hops import tt_index, musique_hops, gold_hops_2wiki

BASE = "cross-encoder/ms-marco-MiniLM-L6-v2"
dev = "cuda" if torch.cuda.is_available() else "cpu"
NEG = 8


class Psi:
    def __init__(self, _skip=False):
        if _skip:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(BASE)
        self.mdl = AutoModelForSequenceClassification.from_pretrained(BASE).to(dev)

    def score(self, ctx, cands, maxlen=384, bs=16):
        outs = []
        for i in range(0, len(cands), bs):                 # chunk -> bounded activation memory
            chunk = cands[i:i + bs]
            b = self.tok([ctx] * len(chunk), chunk, padding=True, truncation=True,
                         max_length=maxlen, return_tensors="pt").to(dev)
            outs.append(self.mdl(**b).logits[:, 0])
        return torch.cat(outs) if len(outs) > 1 else outs[0]

    def save(self, path):
        self.mdl.save_pretrained(str(path)); self.tok.save_pretrained(str(path))

    @classmethod
    def load(cls, path):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        m = cls(_skip=True)
        m.tok = AutoTokenizer.from_pretrained(str(path))
        m.mdl = AutoModelForSequenceClassification.from_pretrained(str(path)).to(dev)
        return m


def build_data(enc, tag, lo, hi):
    """InfoNCE hop instances over 2wiki+musique for idx in [lo, hi)."""
    ex = []
    for ds in ["2wiki", "musique"]:
        passages, t2i, questions, meta = load(ds)
        C = np.load(DATA / f"emb_{ds}_{tag}.npy")
        raw = json.load(open(DATA / f"{FILES[ds]}.json", encoding="utf-8"))
        byid = {(q.get("_id") or q.get("id")): q for q in raw}
        tt2id = tt_index(passages) if ds == "musique" else None
        sidx = SentIndex(ds, tag)
        for i, q in enumerate(questions):
            if not (lo <= i < hi):
                continue
            rq = byid[q["query_id"]]
            if ds == "2wiki":
                if rq.get("type") not in ("compositional", "inference"):
                    continue
                gh = gold_hops_2wiki(rq, t2i)
            else:
                gh = musique_hops(rq, tt2id, t2i)
            if not gh:
                continue
            qv = enc.embed_query(q["question"]); parts = [q["question"]]
            for r, g in enumerate(gh):
                vc = qv if r == 0 else enc.embed_query(" ".join(parts))
                prev = gh[r - 1] if r > 0 else None
                Fs, _ = frontier_at(vc, qv, C, passages, t2i, sidx, prev, Lc=L)
                if g in Fs:
                    gsc = float(C[g] @ vc)
                    negs = [p for p in Fs if p != g and float(C[p] @ vc) >= gsc - 0.05][:NEG]  # blockers
                    if not negs:
                        negs = [p for p in sorted(Fs, key=lambda x: -float(C[x] @ vc)) if p != g][:NEG]
                    ex.append({"ctx": " ".join(parts), "pos": doc_text(passages, g),
                               "negs": [doc_text(passages, p) for p in negs]})
                parts.append(passages[g]["title"] + ". " + sidx.select(g, vc, 350))
    print(f"[psi-data] {len(ex)} hop instances (idx {lo}-{hi})")
    return ex


def train(ex, epochs=3, lr=2e-5):
    m = Psi()
    opt = torch.optim.AdamW(m.mdl.parameters(), lr=lr)
    for ep in range(epochs):
        np.random.shuffle(ex); tot = 0.0
        for e in ex:
            logits = m.score(e["ctx"], [e["pos"]] + e["negs"])       # (1+K,)
            loss = F.cross_entropy(logits.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=dev))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        print(f"  epoch {ep}: loss {tot/max(1,len(ex)):.4f}", flush=True)
    return m
