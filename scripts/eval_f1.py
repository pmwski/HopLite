"""
Answer EM/F1 with the reader fed Phalanx's retrieved top-5.

Conditions per question (all share one cached reader):
  no_retrieval  parametric only (answer ceiling floor)
  phalanx@5     Phalanx +z_j top-5 passages
  oracle        the gold supporting passages (answer ceiling)

Reader: Llama-3.3-70B via OpenRouter (default; needs OPENROUTER_API_KEY), or
gpt-4o-mini via OpenAI (--reader gpt-4o-mini). Generations are content-addressed
cached (keyed by model), so reruns are free.
Scoring: official hotpot normalization; MuSiQue/2Wiki answer aliases.

    python -m scripts.eval_f1 --encoder nv-embed-v2                       # Llama-3.3-70B (OpenRouter)
    python -m scripts.eval_f1 --encoder nv-embed-v2 --reader gpt-4o-mini  # OpenAI reader
    python -m scripts.eval_f1 --encoder e5-small-v2 --datasets musique --limit 200
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import time
import numpy as np

from phalanx.config import (DATA, FILES, ROUNDS, DATASETS, CKPT_DIR, L,
                            READER_CACHE, READERS, DEFAULT_READER, load_env)
from phalanx.data import load
from phalanx.encoders import get_encoder, ALL_ENCODERS
from phalanx.selector import Psi
from phalanx.sentence_index import SentIndex
from phalanx.decompose import decompose, get_client
from phalanx.model import phalanx_retrieve
from phalanx.metrics import gold_answers, score, recall_at_k

PROMPT_TMPL = ("Answer the question using ONLY the context. If it is a yes/no "
               "question, answer exactly \"yes\" or \"no\". Otherwise reply with the "
               "shortest exact answer span (a few words), copied from the context, "
               "with no explanation and without restating the question.\n\n"
               "Context:\n{ctx}\n\nQuestion: {q}\nAnswer:")
CONDITIONS = ["no_retrieval", "phalanx@5", "oracle"]


def resolve_key(spec):
    """Accept the key under its env name, common alternates, or ANY .env value
    with the expected prefix (so a mis-named paste still works)."""
    for name in (spec["key_env"], "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        if os.environ.get(name):
            return os.environ[name]
    for v in os.environ.values():
        if isinstance(v, str) and v.startswith(spec["key_prefix"]):
            return v
    return None


def make_reader(reader_name):
    from openai import OpenAI
    spec = READERS[reader_name]
    key = resolve_key(spec)
    if not key:
        raise SystemExit(f"[f1] reader {reader_name}: no API key "
                         f"(expected {spec['key_env']} or an {spec['key_prefix']}... value in .env)")
    kw = {"api_key": key, "max_retries": 6, "timeout": 90}
    if spec["base_url"]:
        kw["base_url"] = spec["base_url"]
    return OpenAI(**kw), spec["model"]


def ask(client, model, question, paragraphs):
    ctx = "\n\n".join(f"[{t}] {x}" for t, x in paragraphs)
    prompt = PROMPT_TMPL.format(ctx=ctx, q=question)
    cf = READER_CACHE / f"{hashlib.sha256((model + '|' + prompt).encode()).hexdigest()}.json"
    if cf.exists():
        return json.load(open(cf))
    last = None
    for attempt in range(8):
        try:
            r = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                max_tokens=32, temperature=0)
            outd = {"answer": r.choices[0].message.content.strip()}
            json.dump(outd, open(cf, "w")); return outd
        except Exception as e:
            last = e; time.sleep(min(2 ** attempt, 30))
    raise last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=ALL_ENCODERS)
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--reader", default=DEFAULT_READER, choices=list(READERS),
                    help="answer reader backend (default: Llama-3.3-70B via OpenRouter)")
    args = ap.parse_args()
    tag = args.encoder
    load_env()
    reader_client, reader_model = make_reader(args.reader)
    print(f"[f1] reader = {args.reader} ({reader_model})", flush=True)
    # z_j decomposition client: only used for questions NOT in the shipped cache
    client = get_client()

    enc = get_encoder(tag)
    mA = Psi.load(CKPT_DIR / f"{tag}_psi_foldA")
    mB = Psi.load(CKPT_DIR / f"{tag}_psi_foldB")
    out = {}

    for ds in args.datasets:
        passages, t2i, questions, meta = load(ds)
        C = np.load(DATA / f"emb_{ds}_{tag}.npy")
        sidx = SentIndex(ds, tag); R = ROUNDS[ds]
        golds = gold_answers(ds)
        paras = lambda ids: [(passages[int(i)]["title"], passages[int(i)]["text"]) for i in ids]

        agg = {c: {"em": [], "f1": []} for c in CONDITIONS}
        rec5 = []
        for i, q in enumerate(questions):
            if i >= args.limit:
                break
            gset = q["gold_passage_ids"]
            golist = golds.get(q["query_id"], [""])
            psi = mA if (ds == "hotpotqa" or i >= 500) else mB
            subs = decompose(client, q["question"])
            zvecs = list(enc.embed_queries(subs))            # sub-questions in ONE forward
            phx = phalanx_retrieve(q["question"], enc, C, passages, t2i, sidx, psi,
                                   zvecs, R, use_z=True, lam=0.0, Lc=L, kmax=5)
            rec5.append(recall_at_k(phx, gset, 5))
            feeds = {"no_retrieval": [], "phalanx@5": paras(phx), "oracle": paras(gset)}
            for c in CONDITIONS:
                a = ask(reader_client, reader_model, q["question"], feeds[c])["answer"]
                em, f1 = score(a, golist)
                agg[c]["em"].append(em); agg[c]["f1"].append(f1)

        m = lambda a: float(np.mean(a) * 100) if a else 0.0
        row = {"n": len(rec5), "phalanx_recall@5": m(rec5),
               **{c: {"em": m(agg[c]["em"]), "f1": m(agg[c]["f1"])} for c in CONDITIONS}}
        out[ds] = row
        print(f"\n[{ds}] n={row['n']} encoder={tag}  (Phalanx R@5={row['phalanx_recall@5']:.1f})", flush=True)
        for c in CONDITIONS:
            print(f"   {c:14s} EM={row[c]['em']:5.1f}  F1={row[c]['f1']:5.1f}")

    resf = DATA.parent / "results" / f"phalanx_{tag}_f1_{args.reader}.json"
    resf.parent.mkdir(exist_ok=True)
    json.dump(out, open(resf, "w"), indent=2)
    print(f"\n[f1] wrote {resf}")


if __name__ == "__main__":
    main()
