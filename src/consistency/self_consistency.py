"""Sample once per question. Score claims independently against those same draws."""
from __future__ import annotations

import logging
import re
import statistics

import numpy as np

from src.config_loader import cfg
from src.llm.client import generate_samples
from src.llm.embedder import get_encoder

logger = logging.getLogger(__name__)
CONSISTENCY_PROMPT = """Answer the following question in 2-3 sentences with factual, concise information.

Question: {question}

Answer:"""


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]


def normalized_vectors(encoder, texts):
    vectors = np.asarray(encoder.encode(texts, convert_to_tensor=False), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def score_samples(claims, samples, requested, phase=None):
    """Return scores and reusable unit vectors in claim order, without generation."""
    samples = [s.strip() for s in samples if isinstance(s, str) and s.strip()]
    available = len(samples) >= 2
    info = dict(samples=samples, requested_samples=requested, successful_samples=len(samples),
                consistency_available=available)
    if not available:
        return [dict(info, consistency_score=None, contradiction_freq=None, stability=None)
                for _ in claims], None

    groups = [split_sentences(s) for s in samples]
    sentences = [sentence for group in groups for sentence in group]
    vectors = normalized_vectors(get_encoder(phase=phase), claims + sentences)
    claim_vectors = vectors[:len(claims)]
    similarities = claim_vectors @ vectors[len(claims):].T
    starts = np.cumsum([0] + [len(group) for group in groups[:-1]])
    maxima = np.maximum.reduceat(similarities, starts, axis=1)
    results = []
    for scores in maxima.tolist():
        # Legacy feature name: low similarity measures divergence, not logical negation.
        results.append(dict(info, consistency_score=round(statistics.mean(scores), 4),
                            contradiction_freq=round(sum(x < 0.35 for x in scores) / len(scores), 4),
                            stability=round(max(0.0, 1 - statistics.stdev(scores)), 4)))
    return results, claim_vectors


def evaluate_claim_consistency(question, claim_text, n_samples=None, phase=None, model_name=None):
    """Accept a list for pipeline use, preserving the original single-claim interface."""
    n = cfg["self_consistency"]["num_samples"] if n_samples is None else n_samples
    single = isinstance(claim_text, str)
    claims = [claim_text] if single else claim_text
    if not claims:
        return [], None
    try:
        samples = generate_samples(CONSISTENCY_PROMPT.format(question=question), n=n,
                                   phase=phase, model_name=model_name)
    except Exception as error:
        logger.warning("Sampling unavailable (%s)", type(error).__name__)
        samples = []
    results, vectors = score_samples(claims, samples, n, phase)
    return results[0] if single else (results, vectors)
