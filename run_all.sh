#!/usr/bin/env bash
# End-to-end Phalanx run on a GPU box. Usage: ENCODER=nv-embed-v2 ./run_all.sh
set -euo pipefail
ENCODER="${ENCODER:-nv-embed-v2}"
cd "$(dirname "$0")"

echo "== [0/4] download datasets (HippoRAG_v2 from HF) + preflight =="
python -m scripts.download_data
python -m scripts.preflight --encoder "$ENCODER"

echo "== [1/4] precompute corpus embeddings + sentence index ($ENCODER) =="
python -m scripts.precompute --encoder "$ENCODER"

echo "== [2/4] train psi selector (2-fold CV, $ENCODER frontiers) =="
python -m scripts.train_selector --encoder "$ENCODER"

echo "== [3/4] retrieval metrics: fracR@5, compR@5/6/8, decomp panel, per-hop align =="
python -m scripts.eval_retrieval --encoder "$ENCODER"

echo "== [4/4] answer EM/F1 over Phalanx top-5 (needs OPENAI_API_KEY) =="
python -m scripts.eval_f1 --encoder "$ENCODER"

echo "== done. results in ./results/ =="
