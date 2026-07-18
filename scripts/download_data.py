"""
Download the HippoRAG_v2 benchmark + corpus JSONs onto the server (so they are
NOT cloned with the repo). Pulls from the official HuggingFace dataset
`osunlp/HippoRAG_v2` into ./data/.

    python -m scripts.download_data

id_aliases.json (official 2Wiki v1.1 answer aliases, used only for 2Wiki F1) is
NOT on that HF repo, so it ships in the repo already. The decomposition cache
ships too. Everything else is fetched here.
"""
from __future__ import annotations
import json
import sys

from phalanx.config import DATA

REPO = "osunlp/HippoRAG_v2"
NEEDED = ["hotpotqa.json", "hotpotqa_corpus.json",
          "2wikimultihopqa.json", "2wikimultihopqa_corpus.json",
          "musique.json", "musique_corpus.json"]


def main():
    from huggingface_hub import hf_hub_download
    print(f"[download] {REPO} -> {DATA}")
    for fn in NEEDED:
        dest = DATA / fn
        if dest.exists() and dest.stat().st_size > 5000:
            try:
                json.load(open(dest, encoding="utf-8"))
                print(f"[download]   {fn}: present, skip"); continue
            except Exception:
                pass
        print(f"[download]   fetching {fn} ...")
        p = hf_hub_download(repo_id=REPO, repo_type="dataset", filename=fn,
                            local_dir=str(DATA))
        sz = (DATA / fn).stat().st_size
        json.load(open(DATA / fn, encoding="utf-8"))     # verify it parses
        print(f"[download]   {fn}: {sz/1e6:.1f} MB ok")
    # id_aliases.json ships with the repo; warn (don't fail) if it's absent
    if not (DATA / "id_aliases.json").exists():
        print("[download]   NOTE: data/id_aliases.json missing -- 2Wiki F1 will "
              "score without answer aliases (slightly below official).")
    print("[download] done")


if __name__ == "__main__":
    try:
        main()
    except ImportError:
        sys.exit("[download] needs huggingface_hub: pip install -r requirements.txt")
