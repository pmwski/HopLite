"""
Loader for the exact HippoRAG_v2 benchmark files (osunlp/HippoRAG_v2).

Passage ID = position (idx) in the corpus file (MuSiQue has duplicate titles, so
title cannot be the ID).  Gold supporting-passage IDs:
  * HotpotQA / 2Wiki: unique titles in supporting_facts -> corpus positions.
  * MuSiQue: paragraphs with is_supporting==True -> corpus positions matched by
    (title, text), falling back to title.

Returns corpus passages (id/title/text), title->ids index, and questions with
gold_ids.  No gold information is exposed to the retriever.
"""
from __future__ import annotations
import hashlib
import json

from phalanx.config import DATA, FILES


def _norm(s):
    return " ".join(str(s).split()).strip()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(dataset):
    stem = FILES[dataset]
    corp = json.load(open(DATA / f"{stem}_corpus.json", encoding="utf-8"))
    qs = json.load(open(DATA / f"{stem}.json", encoding="utf-8"))
    passages = [{"id": i, "title": c["title"], "text": c["text"]} for i, c in enumerate(corp)]
    title2ids = {}
    tt2id = {}
    for p in passages:
        title2ids.setdefault(p["title"], []).append(p["id"])
        tt2id[(p["title"], _norm(p["text"]))] = p["id"]

    def gold_ids(q):
        if dataset == "musique":
            ids = set()
            for para in q["paragraphs"]:
                if str(para.get("is_supporting")).lower() != "true":
                    continue
                key = (para["title"], _norm(para["paragraph_text"]))
                if key in tt2id:
                    ids.add(tt2id[key])
                elif para["title"] in title2ids:
                    ids.add(title2ids[para["title"]][0])
            return sorted(ids)
        else:
            ids = set()
            for sf in q["supporting_facts"]:
                t = sf[0]
                if t in title2ids:
                    ids.add(title2ids[t][0])
            return sorted(ids)

    questions = []
    for q in qs:
        qid = q.get("_id") or q.get("id")
        questions.append({"query_id": qid, "question": q["question"],
                          "gold_passage_ids": gold_ids(q)})
    meta = {"dataset": dataset, "n_passages": len(passages), "n_questions": len(questions),
            "corpus_sha256": sha256(DATA / f"{stem}_corpus.json"),
            "questions_sha256": sha256(DATA / f"{stem}.json")}
    return passages, title2ids, questions, meta


if __name__ == "__main__":
    for ds in FILES:
        p, t2i, qs, meta = load(ds)
        gs = {}
        for q in qs:
            gs[len(q["gold_passage_ids"])] = gs.get(len(q["gold_passage_ids"]), 0) + 1
        print(f"{ds}: {meta['n_passages']} passages, {meta['n_questions']} Qs, "
              f"gold_size_dist={dict(sorted(gs.items()))}, corpus_sha={meta['corpus_sha256'][:12]}")
