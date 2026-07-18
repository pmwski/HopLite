"""
Multi-direction frontier construction (the v2 retriever core).

At round r the frontier F_r = union of TopL over directions:
    { concat re-encode phi(c_r), dense anchor phi(Q), top-J sentence atoms of prev }
  + HopLite(phi(c_r)) links.
Phalanx additionally unions in the question-component (z_j) directions -- pass them
as `z_dirs` so they join the SAME batched matmul.

Latency-lossless: all directions are stacked and multiplied by C in ONE matmul
(C @ D), and column 0 (C @ vc) is reused for the HopLite scan. Same candidate
set as the per-direction version (bar rare float tie-breaks at the TopL boundary).
"""
from __future__ import annotations
import numpy as np

from phalanx.retrieve import retrieve
from phalanx.config import L as L_DEFAULT, J as J_DEFAULT


def frontier_at(vc, qv, C, passages, t2i, sidx, prev, Lc=L_DEFAULT, Jc=J_DEFAULT, z_dirs=None):
    dirs = [vc, qv]
    if prev is not None:
        s, e = sidx.offsets[prev]; Es = sidx.E[s:e]
        if len(Es):
            for j in np.argsort(-(Es @ vc))[:Jc]:
                dirs.append(Es[int(j)])
    if z_dirs:
        dirs.extend(z_dirs)
    D = np.stack(dirs, axis=1)                    # (d, K)
    SC = C @ D                                     # (N, K) -- one matmul for all directions
    if SC.shape[0] > Lc:                            # topk (argpartition) instead of full sort
        top = np.argpartition(-SC, Lc, axis=0)[:Lc]  # (Lc, K) TopL per direction (unordered set)
    else:
        top = np.arange(SC.shape[0])[:, None]
    Fs = set(int(x) for x in top.reshape(-1))
    # HopLite reuses column 0 (= C @ vc); no recompute
    Fs.update(int(x) for x in retrieve(vc, C, passages, t2i, "hoplite", 100, Lc,
                                       scores=SC[:, 0]))
    return list(Fs), dirs


def doc_text(passages, p):
    return (passages[p]["title"] + ". " + passages[p]["text"])[:500]
