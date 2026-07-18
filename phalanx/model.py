"""
Phalanx retriever.

v2 multi-direction frontier + trained psi selector, augmented with question-
component (z_j) directions and an optional coverage-aware selection term:

  frontier   F_r = frontier_at(...)  UNION  { TopL over each z_j }
  select     p_r = argmax_{p in F_r} [ psi_std(Q,Ev,p) + lam * mean_j max(0, <u_p,z_j> - cov_j) ]
             cov_j = running max coverage of component j by the picked set

Set use_z=False for the frozen v2+psi baseline (clean A/B: same psi, same rounds).
Returns the ordered top-5 corpus ids so the caller can score retrieval metrics
or feed the passages to the reader for answer F1.
"""
from __future__ import annotations
import numpy as np
import torch

from phalanx.frontier import frontier_at, doc_text
from phalanx.retrieve import retrieve
from phalanx.metrics import unique_top_k
from phalanx.config import L as L_DEFAULT, SENT_BUDGET


def component_dirs(enc, subs):
    """Embed decomposed sub-questions -> list of z_j direction vectors."""
    return [enc.embed_query(s) for s in subs]


def phalanx_retrieve(question, enc, C, passages, t2i, sidx, psi, zvecs,
                     rounds, use_z=True, lam=0.0, Lc=L_DEFAULT, kmax=8,
                     collect_frontier=False, qv=None):
    """Run the greedy multi-hop retrieval; return ordered unique top-`kmax` ids
    (as ints). Slice to 5 for R@5 / the reader; 6/8 available for compR@6/@8.

    Pass `qv` (precomputed phi(Q)) to avoid re-encoding the query when the caller
    already has it (e.g. running several conditions per question).

    If collect_frontier, return (ids, union) where union is the set of ALL
    candidates that ever entered a frontier (incl. HopLite reserves) -- the
    reachable set, for the frontier-ceiling metric."""
    if qv is None:
        qv = enc.embed_query(question)
    zdirs = zvecs if use_z else None
    seen, parts, picked = set(), [question], []
    prev = None
    cov = {j: 0.0 for j in range(len(zvecs))}
    union = set()
    for r in range(rounds):
        vc = qv if r == 0 else enc.embed_query(" ".join(parts))
        # z_j directions join the SAME batched matmul inside frontier_at
        Fs, _ = frontier_at(vc, qv, C, passages, t2i, sidx, prev, Lc=Lc, z_dirs=zdirs)
        Fs = set(Fs)
        if collect_frontier:
            union |= Fs
        Fs = [p for p in Fs if p not in seen]
        if not Fs:
            break
        with torch.inference_mode():
            sc = psi.score(" ".join(parts), [doc_text(passages, p) for p in Fs])
        sc = sc.detach().cpu().numpy() if hasattr(sc, "detach") else np.asarray(sc)
        s = (sc - sc.mean()) / (sc.std() + 1e-9)
        if lam > 0 and zvecs:
            for k, p in enumerate(Fs):
                s[k] += lam * sum(max(0.0, float(C[p] @ z) - cov[j])
                                  for j, z in enumerate(zvecs)) / len(zvecs)
        pick = Fs[int(np.argmax(s))]
        picked.append(pick); seen.add(pick); prev = pick
        for j, z in enumerate(zvecs):
            cov[j] = max(cov[j], float(C[pick] @ z))
        parts.append(passages[pick]["title"] + ". " + sidx.select(pick, vc, SENT_BUDGET))
    # fill the remaining slots with HopLite dense reserves
    for c in retrieve(qv, C, passages, t2i, "hoplite", 100, 20):
        c = int(c)
        if collect_frontier:
            union.add(c)
        if c not in seen:
            picked.append(c); seen.add(c)
        if len(picked) >= kmax:
            break
    ids = [int(x) for x in unique_top_k(picked, kmax)]
    return (ids, union) if collect_frontier else ids
