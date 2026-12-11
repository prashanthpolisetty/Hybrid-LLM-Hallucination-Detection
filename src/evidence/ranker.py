"""
src/evidence/ranker.py
───────────────────────
Passage ranker — selects the top-k most semantically relevant evidence passages
for a given atomic claim.

Embedding backend:
  Phase 1 → all-MiniLM-L6-v2 (HuggingFace SentenceTransformer)
  Phase 2 → nomic-embed-text:latest (local Ollama, 274 MB)
"""
from __future__ import annotations
from sentence_transformers import util
from src.config_loader import cfg
from src.llm.embedder import get_encoder


def rank_passages(
    claim: str,
    passages: list[str],
    top_k: int | None = None,
    phase: int | None = None,
) -> list[dict]:
    """
    Ranks passages by semantic similarity to the claim using cosine similarity.

    Args:
        claim:   The atomic claim text to verify.
        passages: List of candidate evidence passage strings.
        top_k:   Number of top passages to return (default from config).
        phase:   LLM phase (1=HuggingFace embeddings, 2=Ollama nomic-embed-text).

    Returns:
        List of dicts sorted by similarity descending:
        [{"passage": str, "similarity": float}, ...]
    """
    k = top_k or cfg["evidence"]["top_k_passages"]

    if not passages:
        return []

    encoder = get_encoder(phase=phase)
    claim_emb = encoder.encode(claim, convert_to_tensor=True)
    passage_embs = encoder.encode(passages, convert_to_tensor=True)
    scores = util.cos_sim(claim_emb, passage_embs)[0].tolist()

    ranked = sorted(
        [{"passage": p, "similarity": round(s, 4)} for p, s in zip(passages, scores)],
        key=lambda x: x["similarity"],
        reverse=True,
    )
    return ranked[:k]
