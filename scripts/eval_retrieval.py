"""
Phalanx retrieval evaluation, clean n=1000 via 2-fold CV.

Per dataset, three conditions sharing the SAME psi (clean A/B delta):
  base       : v2+psi, no z_j (the frozen baseline)
  +z_j       : add question-component directions to the frontier (lam=0)
  +z_j+cov   : also add the coverage-aware selection term (lam=1.0)

Metrics: fractional R@5, complete-chain R@5 / R@6 / R@8.
Plus a decomposition-quality panel (comp_cover / base_cover / gain / avgM) and
per-hop alignment (does some component rank each ordered gold hop #1 / top-5 / top-20).

    python -m scripts.eval_retrieval --encoder nv-embed-v2
    python -m scripts.eval_retrieval --encoder e5-small-v2 --datasets musique --limit 100

CV mapping: idx<500 scored by foldB, idx>=500 by foldA; hotpot (never trained) by foldA.
"""
from __future__ import annotations
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import argparse
import json
import time
import numpy as np
import torch


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

from phalanx.config import DATA, FILES, ROUNDS, DATASETS, CKPT_DIR, L
from phalanx.data import load
from phalanx.encoders import get_encoder, ALL_ENCODERS
from phalanx.selector import Psi
from phalanx.sentence_index import SentIndex
from phalanx.hops import tt_index, musique_hops, gold_hops_2wiki
from phalanx.decompose import decompose, get_client
from phalanx.model import phalanx_retrieve
from phalanx.metrics import complete_recall_at_k, recall_at_k


def ordered_gold(ds, rq, t2i, tt2id):
    if ds == "musique":
        return musique_hops(rq, tt2id, t2i)
    if ds == "2wiki":
        return gold_hops_2wiki(rq, t2i)
    return None                                   # hotpot: supporting_facts unordered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=ALL_ENCODERS)
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--lam", type=float, default=1.0, help="coverage weight for +z_j+cov")
    args = ap.parse_args()
    tag = args.encoder

    enc = get_encoder(tag)
    client = get_client()
    mA = Psi.load(CKPT_DIR / f"{tag}_psi_foldA")
    mB = Psi.load(CKPT_DIR / f"{tag}_psi_foldB")
    out = {}

    for ds in args.datasets:
        passages, t2i, questions, meta = load(ds)
        C = np.load(DATA / f"emb_{ds}_{tag}.npy")
        sidx = SentIndex(ds, tag)
        R = ROUNDS[ds]
        raw = json.load(open(DATA / f"{FILES[ds]}.json", encoding="utf-8"))
        byid = {(q.get("_id") or q.get("id")): q for q in raw}
        tt2id = tt_index(passages) if ds == "musique" else None

        acc = {c: {"fr": [], "c5": [], "c6": [], "c8": [], "ceil": [], "lat": []}
               for c in ("base", "z", "zc")}
        ccov, bcov, Ms = [], [], []
        hop_top1 = hop_top5 = hop_top20 = hop_tot = 0

        # warmup (cudnn autotune / first-call overhead) so latency reflects steady state
        wsubs = decompose(client, questions[0]["question"])
        wz = [enc.embed_query(s) for s in wsubs]
        for uz in (False, True):
            phalanx_retrieve(questions[0]["question"], enc, C, passages, t2i, sidx,
                             mA, wz, R, use_z=uz, lam=0.0, Lc=L, kmax=8)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        for i, q in enumerate(questions):
            if i >= args.limit:
                break
            gset = set(q["gold_passage_ids"])
            subs = decompose(client, q["question"])
            _sync(); _tz = time.perf_counter()
            zvecs = list(enc.embed_queries(subs))            # all sub-questions in ONE forward
            _sync(); z_enc_ms = (time.perf_counter() - _tz) * 1000
            Ms.append(len(subs))
            _sync(); _tq = time.perf_counter()
            qv = enc.embed_query(q["question"])              # encode phi(Q) ONCE, reused by all conditions
            _sync(); qv_enc_ms = (time.perf_counter() - _tq) * 1000
            psi = mB if i < 500 else mA                      # CV; hotpot always mA (i may be <500 but never trained)
            if ds == "hotpotqa":
                psi = mA

            # decomposition quality
            comp_hits, base_hits = set(), set(int(x) for x in np.argsort(-(C @ qv))[:L])
            for z in zvecs:
                comp_hits.update(int(x) for x in np.argsort(-(C @ z))[:L])
            if gset:
                ccov.append(len(gset & comp_hits) / len(gset))
                bcov.append(len(gset & base_hits) / len(gset))

            # per-hop alignment (ordered-hop datasets only)
            gh = ordered_gold(ds, byid[q["query_id"]], t2i, tt2id)
            if gh and all(g is not None for g in gh):
                for g in gh:
                    best = min((int(np.where(np.argsort(-(C @ z)) == g)[0][0]) + 1) for z in zvecs) if zvecs else 10**9
                    hop_tot += 1
                    hop_top1 += best == 1; hop_top5 += best <= 5; hop_top20 += best <= 20

            for name, use_z, lam in (("base", False, 0.0), ("z", True, 0.0), ("zc", True, args.lam)):
                _sync(); _t0 = time.perf_counter()
                ids, union = phalanx_retrieve(q["question"], enc, C, passages, t2i, sidx, psi,
                                              zvecs, R, use_z=use_z, lam=lam, Lc=L, kmax=8,
                                              collect_frontier=True, qv=qv)
                _sync(); lat = (time.perf_counter() - _t0) * 1000 + qv_enc_ms   # +one query encode
                if use_z:
                    lat += z_enc_ms                          # z_j sub-question encoding is part of +z_j cost
                acc[name]["fr"].append(recall_at_k(ids, gset, 5))
                acc[name]["c5"].append(complete_recall_at_k(ids, gset, 5))
                acc[name]["c6"].append(complete_recall_at_k(ids, gset, 6))
                acc[name]["c8"].append(complete_recall_at_k(ids, gset, 8))
                acc[name]["ceil"].append(float(gset <= union) if gset else 0.0)  # frontier ceiling
                acc[name]["lat"].append(lat)

        gpu_peak_mb = float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
        m = lambda a: float(np.mean(a) * 100) if a else 0.0
        row = {"n": len(acc["base"]["c5"]),
               "avgM": float(np.mean(Ms)) if Ms else 0.0,
               "decomp_gain": m(ccov) - m(bcov),
               "gpu_peak_mb": gpu_peak_mb}
        for name in ("base", "z", "zc"):
            r = {k2: m(acc[name][k2]) for k2 in ("fr", "c5", "c6", "c8", "ceil")}
            lats = acc[name]["lat"]
            r["latency_ms"] = {"mean": float(np.mean(lats)), "p50": float(np.median(lats)),
                               "p90": float(np.percentile(lats, 90))} if lats else {}
            row[name] = r
        if hop_tot:
            row["per_hop_align"] = {"top1": 100 * hop_top1 / hop_tot,
                                    "top5": 100 * hop_top5 / hop_tot,
                                    "top20": 100 * hop_top20 / hop_tot, "n_hops": hop_tot}
        out[ds] = row
        print(f"\n[{ds}] n={row['n']}  encoder={tag}  gpu_peak={row['gpu_peak_mb']:.0f} MB", flush=True)
        # one row per cell: fractional R@5, complete-chain R@5, frontier ceiling, latency, gpu
        hdr = f"   {'cell':10s} {'fracR@5':>8} {'compR@5':>8} {'ceiling':>8} {'lat_ms(p50/p90)':>18} {'gpu_MB':>8}"
        print(hdr); print("   " + "-" * (len(hdr) - 3))
        for name, label in (("base", "base"), ("z", "+z_j"), ("zc", "+z_j+cov")):
            c = row[name]; lt = c["latency_ms"]
            print(f"   {label:10s} {c['fr']:>8.1f} {c['c5']:>8.1f} {c['ceil']:>8.1f} "
                  f"{lt['p50']:>8.1f}/{lt['p90']:<8.1f} {row['gpu_peak_mb']:>8.0f}")
        print(f"   (compR@6 base={row['base']['c6']:.1f} +z_j={row['z']['c6']:.1f}  |  "
              f"compR@8 base={row['base']['c8']:.1f} +z_j={row['z']['c8']:.1f})")
        print(f"   decomp: gain={row['decomp_gain']:+.1f}  avgM={row['avgM']:.1f}")
        if "per_hop_align" in row:
            h = row["per_hop_align"]
            print(f"   per-hop align (n={h['n_hops']}): #1={h['top1']:.0f}%  top5={h['top5']:.0f}%  top20={h['top20']:.0f}%")

    resf = DATA.parent / "results" / f"phalanx_{tag}_retrieval.json"
    resf.parent.mkdir(exist_ok=True)
    json.dump(out, open(resf, "w"), indent=2)
    print(f"\n[eval] wrote {resf}")


if __name__ == "__main__":
    main()
