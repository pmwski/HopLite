"""
Train the psi selector on the target encoder's frontier geometry, 2-fold CV.
  foldA <- 2wiki+musique idx [0,500)      (scores the held-out idx [500,1000))
  foldB <- 2wiki+musique idx [500,1000)   (scores the held-out idx [0,500))
HotpotQA is never trained on (transfer only), scored by foldA at eval time.

    python -m scripts.train_selector --encoder nv-embed-v2

Requires: scripts.precompute already run for this encoder.
"""
from __future__ import annotations
import argparse

from phalanx.config import CKPT_DIR, DATA
from phalanx.encoders import get_encoder, ALL_ENCODERS
from phalanx.selector import build_data, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=ALL_ENCODERS)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--force", action="store_true", help="retrain even if checkpoints exist")
    args = ap.parse_args()
    tag = args.encoder

    for ds in ("2wiki", "musique"):
        assert (DATA / f"emb_{ds}_{tag}.npy").exists(), \
            f"missing emb_{ds}_{tag}.npy -- run scripts.precompute --encoder {tag} first"

    enc = get_encoder(tag)
    for fold, (lo, hi) in [("foldA", (0, 500)), ("foldB", (500, 1000))]:
        ck = CKPT_DIR / f"{tag}_psi_{fold}"
        if ck.exists() and not args.force:
            print(f"[train] {ck.name} exists, skip (use --force to retrain)")
            continue
        print(f"[train] {tag} {fold}: idx [{lo},{hi})")
        m = train(build_data(enc, tag, lo, hi), epochs=args.epochs)
        m.save(ck)
        print(f"[train] saved {ck}")
    print("[train] done")


if __name__ == "__main__":
    main()
