"""
Precompute OFFLINE, per encoder: corpus passage embeddings + the sentence index.
Run this once on the GPU box before training/eval.

    python -m scripts.precompute --encoder nv-embed-v2
    python -m scripts.precompute --encoder e5-small-v2 --datasets musique
"""
from __future__ import annotations
import argparse
import time
import numpy as np

from phalanx.config import DATA, DATASETS
from phalanx.data import load
from phalanx.encoders import get_encoder, ALL_ENCODERS
from phalanx.sentence_index import build as build_sent_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=ALL_ENCODERS)
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    args = ap.parse_args()
    tag = args.encoder

    print(f"[precompute] encoder={tag}  datasets={args.datasets}")
    enc = get_encoder(tag)
    for ds in args.datasets:
        passages, t2i, questions, meta = load(ds)
        embf = DATA / f"emb_{ds}_{tag}.npy"
        if embf.exists():
            print(f"[precompute] {ds}: corpus emb exists {np.load(embf).shape}, skip")
        else:
            t0 = time.perf_counter()
            C = enc.embed_passages([p["text"] for p in passages])
            np.save(embf, C.astype(np.float32))
            print(f"[precompute] {ds}: corpus emb {C.shape} in {time.perf_counter()-t0:.1f}s -> {embf.name}")
        build_sent_index(ds, enc, tag)
    print("[precompute] done")


if __name__ == "__main__":
    main()
