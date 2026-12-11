"""
src/consistency/self_consistency.py
────────────────────────────────────
Self-Consistency Evaluator.
Generates N stochastic samples from the SAME LLM and computes
agreement/contradiction metrics using fine-grained sentence-level alignment.

Embedding backend:
  Phase 1 → all-MiniLM-L6-v2 (HuggingFace)
  Phase 2 → nomic-embed-text:latest (local Ollama, 274 MB)

Chat LLM:
  Phase 1 → Gemini API
  Phase 2 → qwen2.5:7b (local Ollama, 4.7 GB)
"""
from __future__ import annotations
import re
import logging
import statistics
from sentence_transformers import util
from src.config_loader import cfg
from src.llm.client import generate_samples
from src.llm.embedder import get_encoder

logger = logging.getLogger(__name__)

CONSISTENCY_PROMPT = """Answer the following question in 2-3 sentences with factual, concise information.

Question: {question}

Answer:"""


def split_sentences(text: str) -> list[str]:
    """Splits response text into discrete sentences for fine-grained alignment."""
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    return sentences if sentences else [text]


def evaluate_claim_consistency(
    question: str,
    claim_text: str,
    n_samples: int | None = None,
    phase: int | None = None,
    model_name: str | None = None,
) -> dict:
    """
    Generates N stochastic LLM responses to the question and measures
    how consistently the generated samples support or contradict the claim
    using sentence-level proposition alignment.

    Returns:
        dict with keys:
          - consistency_score (float 0-1): mean of max-sentence alignment across samples
          - contradiction_freq (float 0-1): fraction of samples with strong divergence
          - stability (float 0-1): 1 - std of sample alignment scores
          - samples (list[str]): raw sample texts
    """
    n = n_samples or cfg["self_consistency"]["num_samples"]
    prompt = CONSISTENCY_PROMPT.format(question=question)

    try:
        samples = generate_samples(prompt, n=n, phase=phase, model_name=model_name)
    except Exception as e:
        logger.warning(f"Self-consistency sampling failed: {e}. Falling back to claim text.")
        samples = [claim_text]

    if not samples:
        samples = [claim_text]

    # Use phase-aware encoder: nomic-embed-text (Phase 2) or all-MiniLM-L6-v2 (Phase 1)
    encoder = get_encoder(phase=phase)
    claim_emb = encoder.encode(claim_text, convert_to_tensor=True)

    sample_scores = []
    contradiction_count = 0

    for sample in samples:
        sentences = split_sentences(sample)
        sent_embs = encoder.encode(sentences, convert_to_tensor=True)
        sims = util.cos_sim(claim_emb, sent_embs)[0].tolist()
        max_sent_sim = max(sims) if sims else 0.0
        sample_scores.append(max_sent_sim)

        if max_sent_sim < 0.35:
            contradiction_count += 1

    mean_consistency = sum(sample_scores) / len(sample_scores) if sample_scores else 0.0
    contradiction_freq = contradiction_count / len(sample_scores) if sample_scores else 0.0
    std = statistics.stdev(sample_scores) if len(sample_scores) > 1 else 0.0
    stability = max(0.0, 1.0 - std)

    return {
        "consistency_score": round(mean_consistency, 4),
        "contradiction_freq": round(contradiction_freq, 4),
        "stability": round(stability, 4),
        "samples": samples,
    }
