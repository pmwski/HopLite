"""
Central paths + constants for the Phalanx release.

All paths are relative to the repo root (the parent of this package dir), so the
repo is portable: clone anywhere, on any OS, and everything resolves.
"""
from __future__ import annotations
import os
from pathlib import Path

# repo root = parent of the `phalanx/` package directory
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"                       # benchmark JSONs, embeddings, sent index
SENT_DIR = DATA / "sent_index"             # precomputed sentence embeddings
DEC_CACHE_FILE = DATA / "decomp_cache.json"  # single-file z_j decomposition cache {hash: subs}
CKPT_DIR = ROOT / "checkpoints"            # trained psi selectors (retrain-only)
READER_CACHE = ROOT / "cache" / "reader"   # cached reader generations (F1)
for _d in (DATA, SENT_DIR, CKPT_DIR, READER_CACHE):
    _d.mkdir(parents=True, exist_ok=True)

# frozen Phalanx config (see SNAPSHOT in README)
L = 20                                      # per-direction TopL frontier width (locked)
J = 4                                       # sentence atoms of prior pick
DEV_START = 700                             # idx<700 train psi, idx>=700 dev (single-fold)
ROUNDS = {"hotpotqa": 2, "2wiki": 2, "musique": 4}
SENT_BUDGET = 350                           # chars of selected evidence per hop

FILES = {"hotpotqa": "hotpotqa", "2wiki": "2wikimultihopqa", "musique": "musique"}
DATASETS = ["hotpotqa", "2wiki", "musique"]

# LLM for z_j decomposition (retrieval side). PINNED. Cached for the benchmark
# questions, so no live key is needed for standard retrieval runs.
DEC_MODEL = "gpt-4o-mini-2024-07-18"

# Answer reader backends (F1 side). Default = Llama-3.3-70B via OpenRouter.
# key_prefix lets us also pick up a mis-named key by its value (e.g. any sk-or-... ).
READERS = {
    "llama-3.3-70b": {"model": "meta-llama/llama-3.3-70b-instruct",
                      "key_env": "OPENROUTER_API_KEY", "key_prefix": "sk-or-",
                      "base_url": "https://openrouter.ai/api/v1"},
    "gpt-4o-mini":   {"model": "gpt-4o-mini-2024-07-18",
                      "key_env": "OPENAI_API_KEY", "key_prefix": "sk-",
                      "base_url": None},
}
DEFAULT_READER = "llama-3.3-70b"


def load_env():
    """Populate os.environ from repo-root .env if keys aren't already set.

    .env is gitignored; only .env.example ships. On the server, either export
    OPENAI_API_KEY or drop a .env at the repo root.
    """
    if os.environ.get("OPENAI_API_KEY"):
        return
    p = ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip():
                os.environ.setdefault(k.strip(), v.strip())
