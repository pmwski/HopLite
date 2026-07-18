"""
Encoders for Phalanx.  One factory: get_encoder(tag) -> object exposing
    embed_query(text) -> (d,) float32 L2-normalized
    embed_passages(list[str]) -> (n,d) float32 L2-normalized
Corpus/sentence embeddings are precomputed OFFLINE and cached as .npy; only the
query side runs at eval time.

  e5-small-v2 / e5-large-v2 / bge-m3 / mpnet : generic HF mean/cls pooling
  qwen4b      : Qwen3-Embedding-4B (int8, last-token pool, query instruction)
  nv-embed-v2 : NVIDIA NV-Embed-v2 (latent-attention pool, query instruction)

The filename tag == the encoder tag, so embeddings live at
data/emb_{ds}_{tag}.npy and data/sent_index/{ds}_{tag}_sent_emb.npy.
"""
from __future__ import annotations
import os
import numpy as np
import torch

# multi-hop retrieval task instruction (shared by instruction-tuned encoders)
TASK = "Given a multi-hop question, retrieve the passages needed to answer it"

# generic HF encoders: (hf_name, pooling, passage_prefix, query_prefix)
GENERIC = {
    "e5-small-v2": ("intfloat/e5-small-v2", "mean", "passage: ", "query: "),
    "e5-large-v2": ("intfloat/e5-large-v2", "mean", "passage: ", "query: "),
    "bge-m3":      ("BAAI/bge-m3", "cls", "", ""),
    "mpnet":       ("sentence-transformers/all-mpnet-base-v2", "mean", "", ""),
}
ALL_ENCODERS = list(GENERIC) + ["qwen4b", "nv-embed-v2"]


def _from_pretrained_sdpa(name, **kw):
    """Load with SDPA (fused/flash attention kernels) where supported; fall back
    to the default implementation if the architecture/version doesn't accept it."""
    from transformers import AutoModel
    try:
        return AutoModel.from_pretrained(name, attn_implementation="sdpa", **kw)
    except (TypeError, ValueError, ImportError, KeyError):
        return AutoModel.from_pretrained(name, **kw)


class GenericEncoder:
    def __init__(self, tag):
        from transformers import AutoTokenizer
        self.name, self.pool, self.p_pref, self.q_pref = GENERIC[tag]
        self.tok = AutoTokenizer.from_pretrained(self.name, trust_remote_code=True)
        self.mdl = _from_pretrained_sdpa(self.name, trust_remote_code=True).half().cuda().eval()
        self.dev = "cuda"

    @torch.no_grad()
    def _embed(self, texts, prefix, bs=128, maxlen=160):
        out = []
        for s in range(0, len(texts), bs):
            chunk = [prefix + t for t in texts[s:s + bs]]
            b = self.tok(chunk, padding=True, truncation=True, max_length=maxlen,
                         return_tensors="pt").to(self.dev)
            o = self.mdl(**b)
            if self.pool == "cls":
                v = o.last_hidden_state[:, 0]
            else:
                m = b["attention_mask"].unsqueeze(-1)
                v = (o.last_hidden_state * m).sum(1) / m.sum(1)
            v = torch.nn.functional.normalize(v, dim=1)
            out.append(v.float().cpu().numpy())
        return np.concatenate(out, 0).astype(np.float32)

    def embed_passages(self, texts, **kw):
        return self._embed(list(texts), self.p_pref, **kw)

    def embed_queries(self, texts):
        """Batch several queries (e.g. phi(Q) + its sub-questions) in ONE forward."""
        return self._embed(list(texts), self.q_pref)

    def embed_query(self, text):
        return self.embed_queries([text])[0]


def _last_token_pool(h, mask):
    if mask[:, -1].sum() == mask.shape[0]:            # left-padded
        return h[:, -1]
    idx = mask.sum(1) - 1
    return h[torch.arange(h.shape[0], device=h.device), idx]


class QwenEncoder:
    """Qwen3-Embedding-4B (int8). Last-token (EOS) pool; queries get an
    instruction prefix, documents do not; L2-normalized."""
    NAME = "Qwen/Qwen3-Embedding-4B"

    def __init__(self):
        from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
        self.tok = AutoTokenizer.from_pretrained(self.NAME, padding_side="left")
        bnb = BitsAndBytesConfig(load_in_8bit=True)
        try:
            self.mdl = AutoModel.from_pretrained(self.NAME, quantization_config=bnb,
                                                 torch_dtype=torch.float16,
                                                 attn_implementation="sdpa").eval()
        except (TypeError, ValueError, ImportError, KeyError):
            self.mdl = AutoModel.from_pretrained(self.NAME, quantization_config=bnb,
                                                 torch_dtype=torch.float16).eval()
        self.dev = "cuda"

    @torch.no_grad()
    def _embed(self, texts, bs=16, maxlen=512):
        out = []
        for s in range(0, len(texts), bs):
            b = self.tok(texts[s:s + bs], padding=True, truncation=True, max_length=maxlen,
                         return_tensors="pt").to(self.dev)
            h = self.mdl(**b).last_hidden_state
            v = torch.nn.functional.normalize(_last_token_pool(h, b["attention_mask"]), dim=1)
            out.append(v.float().cpu().numpy())
        return np.concatenate(out, 0).astype(np.float32)

    def embed_passages(self, texts, **kw):
        return self._embed(list(texts), **kw)

    def embed_queries(self, texts):
        return self._embed([f"Instruct: {TASK}\nQuery: {t}" for t in texts])

    def embed_query(self, text):
        return self.embed_queries([text])[0]


class NVEmbedEncoder:
    """NVIDIA NV-Embed-v2 (~7.8B). Uses the model's own .encode() with
    latent-attention pooling. Queries carry an instruction; passages do not.
    L2-normalized. Fits comfortably on an 80GB H100 in fp16.

    Model card: https://huggingface.co/nvidia/NV-Embed-v2
    """
    NAME = "nvidia/NV-Embed-v2"
    QUERY_INSTRUCTION = f"Instruct: {TASK}\nQuery: "

    def __init__(self):
        try:
            self.mdl = _from_pretrained_sdpa(self.NAME, trust_remote_code=True,
                                             torch_dtype=torch.float16).cuda().eval()
        except Exception:
            from transformers import AutoModel
            self.mdl = AutoModel.from_pretrained(self.NAME, trust_remote_code=True,
                                                 torch_dtype=torch.float16).cuda().eval()
        # NV-Embed's custom code expects right padding for its EOS handling
        try:
            self.mdl.tokenizer.padding_side = "right"
        except Exception:
            pass

    @torch.no_grad()
    def _encode(self, texts, instruction, bs=8, maxlen=512):
        out = []
        for s in range(0, len(texts), bs):
            emb = self.mdl.encode(texts[s:s + bs], instruction=instruction, max_length=maxlen)
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            out.append(emb.float().cpu().numpy())
        return np.concatenate(out, 0).astype(np.float32)

    def embed_passages(self, texts, bs=8, maxlen=512):
        # passages get an EMPTY instruction (per the model card)
        return self._encode(list(texts), instruction="", bs=bs, maxlen=maxlen)

    def embed_queries(self, texts):
        return self._encode(list(texts), instruction=self.QUERY_INSTRUCTION, bs=8, maxlen=128)

    def embed_query(self, text):
        return self.embed_queries([text])[0]


def get_encoder(tag):
    if tag in GENERIC:
        return GenericEncoder(tag)
    if tag == "qwen4b":
        return QwenEncoder()
    if tag == "nv-embed-v2":
        return NVEmbedEncoder()
    raise ValueError(f"unknown encoder tag {tag!r}; choices: {ALL_ENCODERS}")
