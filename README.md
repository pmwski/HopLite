# Phalanx

Multi-hop passage retrieval on the **HippoRAG_v2 1k** benchmark (HotpotQA / 2Wiki /
MuSiQue). Phalanx = a **multi-direction frontier retriever** + a **trained
cross-encoder selector (ψ)**, augmented with **question-component (zⱼ) directions**
and an optional **coverage-aware selection** term.

This repo is packaged to clone onto a GPU server and run end-to-end with
**NV-Embed-v2** on an H100 (e5 / Qwen encoders also supported).

---

## Method (one screen)

For a question `Q`, at each hop `r`:

1. **Frontier** `F_r` = union of Top-`L` over directions
   `{ concat re-encode φ(c_r), dense anchor φ(Q), top-J sentence atoms of prev pick }`
   plus `HopLite(φ(c_r))` entity-chain links,
   **∪ Top-`L` over each question component `zⱼ`** (Phalanx addition).
   `zⱼ` = embedding of the j-th LLM-decomposed sub-question of `Q`.
2. **Select** greedily
   `p_r = argmax_{p ∈ F_r} [ ψ_std(Q, Ev(S_r), p) + λ · mean_j max(0, ⟨u_p, zⱼ⟩ − cov_j) ]`
   where `ψ` is the trained selector, `cov_j` is the running coverage of component
   `j`, and `λ` weights the coverage term (`λ=0` → z-directions only).
3. Accumulate the selected sentence evidence into `c_{r+1}` and repeat
   (`R` = 2 / 2 / 4 hops for hotpot / 2wiki / musique).

`ψ` is `ms-marco-MiniLM-L6-v2` fine-tuned with InfoNCE on **blocker-proxy
negatives** (frontier non-gold candidates that outscore the gold under the concat
direction). It is **encoder-specific** — retrained on the frontier geometry of
whatever encoder you point it at.

**Frozen config:** `L=20`, `J=4`, sentence budget 350 chars, greedy per-round
top-1 selection, HopLite top-20 dense reserves to fill the 5 slots.

---

## Layout

```
phalanx/
  config.py         paths + frozen constants + .env loader
  data.py           HippoRAG_v2 loader (passage id = corpus position)
  metrics.py        recall@k (fractional + complete-chain) · answer EM/F1 (official)
  encoders.py       get_encoder(): e5-{small,large}-v2 · bge-m3 · mpnet · qwen4b · nv-embed-v2
  retrieve.py       HopLite one-shot retriever (dense frontier + entity chain)
  sentence_index.py offline corpus-side sentence index (zero encoder calls at query time)
  frontier.py       multi-direction frontier construction
  hops.py           ordered gold-hop extraction (psi supervision + per-hop metric)
  selector.py       ψ cross-encoder + 2-fold CV training (encoder-parameterized)
  decompose.py      LLM question decomposition -> zⱼ (content-addressed cache)
  model.py          the Phalanx retriever (returns top-8 ids)
scripts/
  download_data.py  fetch HippoRAG_v2 benchmark+corpus JSONs from HuggingFace
  preflight.py      fail-fast env/data/key check (run right after install)
  precompute.py     corpus embeddings + sentence index for an encoder   (GPU, once)
  train_selector.py 2-fold CV ψ training on the encoder's frontiers      (GPU)
  eval_retrieval.py fracR@5 · compR@5/6/8 · decomp panel · per-hop align (GPU)
  eval_f1.py        answer EM/F1 over Phalanx top-5                       (GPU + OpenAI key)
data/               id_aliases.json + decomp_cache.json (in repo); benchmark JSONs downloaded
```

---

## Metrics reported

`scripts.eval_retrieval` records, **per cell** (dataset × condition):

- **Fractional Recall@5** — `|top5 ∩ gold| / |gold|`, macro-averaged.
- **Complete-chain Recall@5** — 1.0 iff *all* gold passages are in top-5 (also @6/@8).
- **Frontier ceiling** — complete-chain coverage of the *reachable set* (union of
  every frontier candidate + HopLite reserves): the max a perfect selector could
  reach. Rises with `+z_j` exactly when the z-directions surface otherwise-missing hops.
- **Latency** — per-query wall-clock ms (question → top-5), CUDA-synced, mean/p50/p90;
  `+z_j` includes the sub-question encoding cost.
- **GPU cost** — peak allocated GPU memory (MB), per dataset.

`scripts.eval_f1` (separate) records:

- **Answer EM / F1** — official hotpot normalization; MuSiQue + 2Wiki answer
  aliases; reader = **Llama-3.3-70B via OpenRouter** (default; `--reader
  gpt-4o-mini` for OpenAI) over Phalanx's top-5 (vs `oracle` / `no_retrieval`).
- **Decomposition-quality panel** — `comp_cover` (gold reachable via any zⱼ
  frontier) − `base_cover` (gold via the base query) = **`gain`**; plus `avgM`
  (avg components per question).
- **Per-hop alignment** — for each ordered gold hop, does *some* component rank it
  #1 / top-5 / top-20 (ordered-hop datasets: MuSiQue, 2Wiki).

Each condition (`base` = v2+ψ, `+z_j`, `+z_j+cov`) shares the **same ψ**, so the
delta is a clean A/B of the zⱼ mechanism.

---

## Setup (H100 server)

Plain `git clone` — **no Git LFS needed**. The repo is ~18 MB (code + the 2Wiki
alias file + the decomposition cache); the ~40 MB of benchmark/corpus JSONs are
downloaded on the server.

```bash
# 1. clone
git clone <your-repo-url> phalanx && cd phalanx

# 2. environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. datasets: pull the HippoRAG_v2 benchmark+corpus JSONs from HuggingFace
python -m scripts.download_data

# 4. key (only eval_f1 needs it; retrieval is offline via the shipped decomp cache)
cp .env.example .env   # then edit: OPENROUTER_API_KEY=sk-or-...   (Llama-3.3-70B reader)

# 5. preflight: verifies deps, CUDA, transformers pin, data, cache, key.
#    Add --download to pull the encoder now (~15 GB for NV-Embed-v2) so the
#    first real run doesn't stall on the fetch.
python -m scripts.preflight --encoder nv-embed-v2 --download
```

## Run

```bash
ENCODER=nv-embed-v2 ./run_all.sh
```

**What actually happens / expect:** the encoder auto-downloads from HuggingFace on
first use (internet + ~15 GB disk for NV-Embed-v2). `precompute` embeds all three
corpora + their sentence indices (GPU, ~tens of minutes), `train_selector` fits ψ
(2-fold CV, GPU), then the two evals run. It is **not instant** — it is a full
precompute → train → eval pipeline — but it is one command after preflight passes.

or step by step:

```bash
python -m scripts.precompute      --encoder nv-embed-v2   # corpus emb + sentence index (offline, once)
python -m scripts.train_selector  --encoder nv-embed-v2   # ψ, 2-fold CV on NV-Embed frontiers
python -m scripts.eval_retrieval  --encoder nv-embed-v2   # recall + decomp + per-hop
python -m scripts.eval_f1         --encoder nv-embed-v2   # answer EM/F1 over Phalanx top-5
```

Smoke test without downloading a 7B encoder (small, CPU/GPU):

```bash
python -m scripts.precompute     --encoder e5-small-v2 --datasets musique
python -m scripts.train_selector --encoder e5-small-v2
python -m scripts.eval_retrieval --encoder e5-small-v2 --datasets musique --limit 100
```

Results land in `./results/phalanx_<encoder>_{retrieval,f1}.json`.

---

## Notes

- **NV-Embed-v2** (`nvidia/NV-Embed-v2`, ~7.8B) uses its own `.encode()` with
  latent-attention pooling; queries carry an instruction, passages do not. It
  fits in fp16 on one 80GB H100. Its custom code is validated against
  `transformers 4.42.x` (pinned in `requirements.txt`); flash-attn is optional.
- **ψ is retrain-only here** — no checkpoints are committed. `train_selector`
  builds them on the server from the encoder's own frontiers (the methodologically
  clean choice; transferring another encoder's ψ would mismatch the geometry).
- **Decomposition cache** (`data/decomp_cache.json`, ~3k entries) is
  encoder-independent and covers the 1k×3 benchmark questions, so **retrieval runs
  with no API calls**. Only `eval_f1` needs a live key — an **OpenRouter** key for
  the default Llama-3.3-70B reader (so the whole run needs only `OPENROUTER_API_KEY`).
- **Embeddings / sentence indices** are per-encoder and **regenerated on the
  server** (they are gitignored); the repo stays lean.
- **Latency-lossless execution** — the retriever preserves the exact candidate set
  and top-k (verified: identical top-8 / identical metrics on a held sample), via:
  batching all frontier directions (concat, dense, atoms, z_j) into one `C @ D`
  matmul; taking TopL via `argpartition` (topk) instead of a full `argsort`;
  reusing the `C·vc` scores for the HopLite scan; precomputing per-passage
  entity links; encoding φ(Q) once per question; running ψ under
  `torch.inference_mode()`; **batching φ(Q)+sub-questions in one encoder forward**
  (`embed_queries`); and loading encoders with **SDPA attention**
  (`attn_implementation="sdpa"`, auto-fallback if unsupported). On the tiny e5-small
  smoke box the matmul/inference_mode changes cut latency ~2.3–2.5× and GPU peak
  ~20×; the encoder-batching + SDPA changes are ~free there but are the main win on
  a 7B encoder (NV-Embed), where each query forward dominates. SDPA + fp16 batched
  encoding introduce ~1e-4 score noise (fp16 kernel level) that can, in principle,
  flip a candidate at a TopL tie boundary; it changed no output on the verified
  sample. For bit-exact runs, drop SDPA and per-sub encoding.
- `.env` is gitignored — never commit keys.
