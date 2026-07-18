"""
Ordered gold-hop extraction (for training psi and the per-hop alignment metric).
No gold hops are exposed to the retriever at eval time; used only for supervision
and diagnostics.
"""
from __future__ import annotations

from phalanx.data import _norm


def tt_index(passages):
    return {(p["title"], _norm(p["text"])): p["id"] for p in passages}


def musique_hops(rq, tt2id, t2i):
    """Ordered corpus ids of the gold supporting paragraphs (MuSiQue)."""
    hops = []
    for st in rq["question_decomposition"]:
        pi = st.get("paragraph_support_idx")
        if pi is None or pi >= len(rq["paragraphs"]):
            return None
        para = rq["paragraphs"][pi]
        pid = tt2id.get((para["title"], _norm(para["paragraph_text"]))) or (t2i.get(para["title"], [None])[0])
        if pid is None:
            return None
        hops.append(pid)
    return hops


def gold_hops_2wiki(rq, t2i):
    """First evidence triple's (subject, object) titles -> corpus ids (2Wiki)."""
    evs = rq.get("evidences") or []
    if not evs or evs[0][0] not in t2i or evs[0][2] not in t2i:
        return None
    return [t2i[evs[0][0]][0], t2i[evs[0][2]][0]]
