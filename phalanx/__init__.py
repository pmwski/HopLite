"""Phalanx: multi-direction frontier retrieval with question-component (z_j)
directions and a trained cross-encoder selector (psi), on the HippoRAG_v2 1k
benchmark (HotpotQA / 2Wiki / MuSiQue)."""
__all__ = ["config", "data", "metrics", "encoders", "retrieve",
           "sentence_index", "hops", "frontier", "selector", "decompose", "model"]
