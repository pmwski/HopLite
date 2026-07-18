"""
Fast environment + data sanity check. Run this right after clone+install,
BEFORE the (slow) precompute, so problems fail loudly in seconds.

    python -m scripts.preflight --encoder nv-embed-v2
    python -m scripts.preflight --encoder nv-embed-v2 --download   # also pull the encoder now

Checks: python deps, CUDA, transformers version vs the chosen encoder, that the
LFS-tracked data JSONs are real (not pointer stubs), the decomp cache, and the
reader key. With --download it loads the encoder (triggers the HF download) so
the first real run doesn't stall on a 15GB fetch.
"""
from __future__ import annotations
import argparse
import json
import os
import sys

OK, WARN, BAD = "  ok ", " WARN", " FAIL"
_fail = 0


def line(status, msg):
    global _fail
    if status == BAD:
        _fail += 1
    print(f"[{status}] {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="nv-embed-v2")
    ap.add_argument("--download", action="store_true", help="load the encoder now (HF download)")
    args = ap.parse_args()

    print(f"== Phalanx preflight (encoder={args.encoder}) ==")
    print(f"python {sys.version.split()[0]}")

    # 1. deps
    for pkg in ("torch", "transformers", "numpy", "openai", "accelerate", "einops",
                "sentencepiece"):
        try:
            m = __import__(pkg)
            line(OK, f"import {pkg} {getattr(m, '__version__', '')}")
        except Exception as e:
            line(BAD, f"import {pkg}: {e}")

    # 2. CUDA
    try:
        import torch
        if torch.cuda.is_available():
            line(OK, f"CUDA: {torch.cuda.get_device_name(0)} "
                     f"({torch.cuda.get_device_properties(0).total_memory/1e9:.0f} GB)")
        else:
            line(WARN, "CUDA not available -- CPU will be extremely slow for a 7B encoder")
    except Exception as e:
        line(BAD, f"torch/CUDA check: {e}")

    # 3. transformers vs encoder
    try:
        import transformers as tf
        v = tuple(int(x) for x in tf.__version__.split(".")[:2])
        if args.encoder == "nv-embed-v2" and not (v == (4, 42)):
            line(WARN, f"transformers {tf.__version__}: NV-Embed-v2 is validated on 4.42.x; "
                       "pin transformers==4.42.4 if the encoder errors")
        elif args.encoder == "qwen4b" and v < (4, 51):
            line(WARN, f"transformers {tf.__version__}: Qwen3-Embedding-4B needs >=4.51")
        else:
            line(OK, f"transformers {tf.__version__} ok for {args.encoder}")
    except Exception as e:
        line(BAD, f"transformers version check: {e}")

    # 4. data JSONs real (not truncated/missing)
    from phalanx.config import DATA, FILES, DEC_CACHE_FILE
    for stem in set(FILES.values()):
        for suf in ("", "_corpus"):
            p = DATA / f"{stem}{suf}.json"
            if not p.exists():
                line(BAD, f"missing {p.name} -- run `python -m scripts.download_data`"); continue
            sz = p.stat().st_size
            if sz < 5000:                       # a real corpus/question file is MBs
                line(BAD, f"{p.name} is only {sz} B -- run `python -m scripts.download_data`")
            else:
                try:
                    json.load(open(p, encoding="utf-8")); line(OK, f"{p.name} ({sz/1e6:.1f} MB)")
                except Exception:
                    line(BAD, f"{p.name} does not parse as JSON (LFS stub?)")

    # 5. decomp cache
    n = len(json.load(open(DEC_CACHE_FILE, encoding="utf-8"))) if DEC_CACHE_FILE.exists() else 0
    line(OK if n > 2000 else WARN, f"decomp cache: {n} entries "
         f"({'covers benchmark' if n > 2000 else 'sparse -- z_j will call the LLM'})")

    # 6. reader key
    from phalanx.config import load_env, READERS, DEFAULT_READER
    load_env()
    spec = READERS[DEFAULT_READER]
    has_key = bool(os.environ.get(spec["key_env"]) or
                   any(isinstance(v, str) and v.startswith(spec["key_prefix"])
                       for v in os.environ.values()))
    line(OK if has_key else WARN,
         f"reader key ({spec['key_env']}): {'found' if has_key else 'missing -- eval_f1 will fail (retrieval still runs)'}")

    # 7. optional encoder download
    if args.download:
        print("-- loading encoder (this pulls model weights from HuggingFace) --")
        try:
            from phalanx.encoders import get_encoder
            enc = get_encoder(args.encoder)
            v = enc.embed_query("test question")
            line(OK, f"encoder loaded; query dim = {v.shape[0]}")
        except Exception as e:
            line(BAD, f"encoder load: {e}")

    print("==", "ALL GOOD -- ready to run" if _fail == 0 else f"{_fail} FAILURE(S) -- fix before running", "==")
    sys.exit(1 if _fail else 0)


if __name__ == "__main__":
    main()
