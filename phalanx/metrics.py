"""
Metrics for Phalanx.

Retrieval (passage-level):
  recall_at_k           fractional supporting-passage Recall@k (dedup, macro-avg)
  complete_recall_at_k  1.0 iff ALL gold passages are in top-k (complete-chain)
  any_hit_at_k          1.0 iff at least one gold in top-k

Answer (F1/EM):
  official hotpot_evaluate_v1 normalization + token-F1 + exact-match, scored max
  over acceptable gold answers (MuSiQue aliases / 2Wiki aliases+demonyms).
"""
from __future__ import annotations
import json
import re
import string
from collections import Counter

from phalanx.config import DATA, FILES


# ------------------------- retrieval -------------------------
def unique_top_k(ids, k=5):
    seen, out = set(), []
    for pid in ids:
        pid = str(pid)
        if pid not in seen:
            seen.add(pid); out.append(pid)
        if len(out) == k:
            break
    return out


def recall_at_k(predictions, gold_passages, k=5):
    predictions = unique_top_k(list(predictions), k)
    gold = set(map(str, gold_passages))
    if not gold:
        return 0.0
    return len(set(predictions) & gold) / len(gold)


def any_hit_at_k(predictions, gold, k=5):
    return float(bool(set(unique_top_k(predictions, k)) & set(map(str, gold))))


def complete_recall_at_k(predictions, gold, k=5):
    predicted = set(unique_top_k(predictions, k))
    return float(set(map(str, gold)).issubset(predicted))


# ------------------------- answer F1/EM -------------------------
# OFFICIAL hotpot_evaluate_v1.py answer functions (verbatim)
# https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py
def normalize(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def f1_one(pred, gold):
    npred, ngold = normalize(pred), normalize(gold)
    if npred in ("yes", "no", "noanswer") and npred != ngold:
        return 0.0
    if ngold in ("yes", "no", "noanswer") and npred != ngold:
        return 0.0
    p, g = npred.split(), ngold.split()
    if not p or not g:
        return 0.0
    common = Counter(p) & Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    prec, rec = ns / len(p), ns / len(g)
    return 2 * prec * rec / (prec + rec)


def em_one(pred, gold):
    return float(normalize(pred) == normalize(gold))


def score(pred, golds):
    """(EM, F1) taking the max over acceptable gold answers."""
    return max(em_one(pred, g) for g in golds), max(f1_one(pred, g) for g in golds)


def _load_2wiki_aliases():
    path = DATA / "id_aliases.json"
    idx = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                idx[d["Q_id"]] = list(d.get("aliases", [])) + list(d.get("demonyms", []))
    return idx


def gold_answers(dataset):
    """query_id -> list of acceptable gold answer strings."""
    stem = FILES[dataset]
    qs = json.load(open(DATA / f"{stem}.json", encoding="utf-8"))
    aliases = _load_2wiki_aliases() if dataset == "2wiki" else {}
    out = {}
    for q in qs:
        qid = q.get("_id") or q.get("id")
        ans = [q["answer"]] if q.get("answer") is not None else []
        ans += [a for a in q.get("answer_aliases", []) if a]     # MuSiQue
        aid = q.get("answer_id")                                 # 2Wiki
        if aid and aid in aliases:
            ans += aliases[aid]
        out[qid] = ans or [""]
    return out
