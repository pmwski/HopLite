"""
Question decomposition -> the z_j directions of Phalanx.

An LLM splits a multi-hop question into ordered atomic sub-questions; each is
embedded to a direction z_j.  Every decomposition is cached in a single
file (data/decomp_cache.json), so a question already seen costs no API call and is fully
deterministic.  The shipped cache covers the 1k x 3 benchmark questions, so
retrieval runs OFFLINE (only the F1 reader needs a live key).
"""
from __future__ import annotations
import hashlib
import json
import os
import time

from phalanx.config import DEC_CACHE_FILE, DEC_MODEL, load_env

DEC_PROMPT = ("Decompose this multi-hop question into the minimal ordered list of atomic "
              "single-hop sub-questions needed to answer it. Output ONLY the sub-questions, "
              "one per line, no numbering. If already single-hop, output it unchanged.\n\n"
              "Question: {q}")

_CACHE = None                       # {sha256(model|question): [sub, ...]}, loaded once


def _cache():
    global _CACHE
    if _CACHE is None:
        _CACHE = json.load(open(DEC_CACHE_FILE, encoding="utf-8")) if DEC_CACHE_FILE.exists() else {}
    return _CACHE


def get_client():
    load_env()
    from openai import OpenAI
    return OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), max_retries=6, timeout=60)


def decompose(client, question):
    cache = _cache()
    key = hashlib.sha256((DEC_MODEL + "|" + question).encode()).hexdigest()
    if key in cache:
        return cache[key] or [question]
    if client is None:
        raise RuntimeError(
            "decomposition cache miss and no LLM client. Set OPENAI_API_KEY "
            "(or a repo-root .env) so uncached questions can be decomposed.")
    subs = None
    for a in range(8):
        try:
            r = client.chat.completions.create(
                model=DEC_MODEL, temperature=0, max_tokens=200,
                messages=[{"role": "user", "content": DEC_PROMPT.format(q=question)}])
            subs = [l.strip(" -*\t") for l in r.choices[0].message.content.splitlines() if l.strip()]
            break
        except Exception:
            time.sleep(min(2 ** a, 20))
    if subs is None:
        subs = [question]
    cache[key] = subs                                        # persist the whole map
    json.dump(cache, open(DEC_CACHE_FILE, "w", encoding="utf-8"), ensure_ascii=False)
    return subs or [question]
