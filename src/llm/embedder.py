"""
src/llm/embedder.py
───────────────────
Embedding model factory.
  Phase 1 → HuggingFace sentence-transformers (all-MiniLM-L6-v2)
  Phase 2 → Local Ollama embedding model (nomic-embed-text:latest, 274 MB)

Usage:
    from src.llm.embedder import get_encoder
    encoder = get_encoder(phase=2)   # returns object with .encode(texts) interface
"""
from __future__ import annotations
import logging
import numpy as np
from src.config_loader import cfg

logger = logging.getLogger(__name__)

# Cached singletons — loaded once per process
_st_encoder = None


class _OllamaEncoder:
    """
    Thin wrapper around Ollama's REST embedding API.
    Matches the SentenceTransformer .encode(texts, convert_to_tensor=True) interface
    used in ranker.py and self_consistency.py.

    Model: nomic-embed-text:latest (274 MB, user-installed).
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        try:
            import ollama as _ollama  # type: ignore
            self._client = _ollama
            # Quick connectivity smoke-test
            _ollama.embeddings(model=self.model_name, prompt="test")
            logger.info(f"OllamaEncoder ready: model={self.model_name}")
        except Exception as e:
            raise RuntimeError(
                f"Cannot connect to Ollama embedding model '{self.model_name}'. "
                f"Make sure Ollama is running.\n"
                f"Run: ollama pull {self.model_name}\nError: {e}"
            ) from e

    def encode(
        self,
        sentences,
        convert_to_tensor: bool = False,
        **kwargs,
    ):
        """
        Encodes one or more strings into embedding vectors.
        Returns 2-D array/tensor of shape (N, dim), or 1-D for a single string.
        """
        single = isinstance(sentences, str)
        texts = [sentences] if single else list(sentences)

        embeddings = []
        for text in texts:
            resp = self._client.embeddings(model=self.model_name, prompt=text)
            embeddings.append(resp["embedding"])

        arr = np.array(embeddings, dtype=np.float32)  # (N, dim)

        if convert_to_tensor:
            import torch
            arr = torch.from_numpy(arr)

        return arr[0] if single else arr


def get_encoder(phase: int | None = None):
    """
    Returns the right embedding encoder for the given phase.

    Phase 1 → SentenceTransformer(all-MiniLM-L6-v2)   [HuggingFace, cached singleton]
    Phase 2 → OllamaEncoder(nomic-embed-text:latest)   [local Ollama, 274 MB]

    Both objects expose .encode(texts, convert_to_tensor=True) compatible with
    sentence_transformers.util.cos_sim().
    """
    global _st_encoder

    active_phase = phase or cfg["llm"]["phase"]

    if active_phase == 2:
        local_emb_model = cfg["evidence"].get(
            "local_embedding_model", "nomic-embed-text:latest"
        )
        return _OllamaEncoder(local_emb_model)

    # Phase 1 — SentenceTransformer singleton
    if _st_encoder is None:
        from sentence_transformers import SentenceTransformer
        _st_encoder = SentenceTransformer(cfg["evidence"]["semantic_ranker_model"])
        logger.info(f"SentenceTransformer loaded: {cfg['evidence']['semantic_ranker_model']}")
    return _st_encoder
