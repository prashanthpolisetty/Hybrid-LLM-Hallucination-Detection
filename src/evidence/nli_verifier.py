"""
src/evidence/nli_verifier.py
─────────────────────────────
DeBERTa-v3 NLI Cross-Encoder Verifier.
Given a (premise, hypothesis) pair:
  - Premise: Verified evidence passage
  - Hypothesis: Atomic factual claim
Computes:
  - P(Entailment): evidence logically entails/supports the claim
  - P(Contradiction): evidence logically contradicts/refutes the claim
  - P(Neutral): evidence is logically unrelated or insufficient

Uses SentenceTransformers CrossEncoder wrapper for batching,
truncation handling, and correct logit softmax normalization.
"""
from __future__ import annotations
import logging
from typing import TYPE_CHECKING
from threading import Lock

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

from src.config_loader import cfg, HOSTED

logger = logging.getLogger(__name__)

# Model config & initialization
MODEL_NAME = cfg["evidence"]["nli_model"]
_encoder: CrossEncoder | None = None
_label_mapping: dict[int, str] = {}


_encoder_lock = Lock()


def _get_encoder() -> CrossEncoder:
    with _encoder_lock:
        return _load_encoder()


def _load_encoder() -> CrossEncoder:
    """Lazy loader for the cross-encoder model to prevent startup latency."""
    global _encoder, _label_mapping
    if _encoder is None:
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading NLI CrossEncoder model: {MODEL_NAME}")
        # max_length=512 ensures long passages are safely truncated without crashing
        _encoder = CrossEncoder(MODEL_NAME, max_length=512, device="cpu" if HOSTED else None)
        # Inspect model's internal id2label mapping directly
        config_id2label = getattr(getattr(_encoder, "config", None), "id2label", None)
        if config_id2label:
            # Normalize labels to lowercase: e.g. {0: 'contradiction', 1: 'entailment', 2: 'neutral'}
            _label_mapping = {int(idx): label.lower() for idx, label in config_id2label.items()}
        else:
            # Fallback based on verified deberta-v3-base standard
            _label_mapping = {0: "contradiction", 1: "entailment", 2: "neutral"}
        logger.info(f"NLI CrossEncoder loaded with label mapping: {_label_mapping}")
    return _encoder


def verify(claim: str, passage: str) -> dict:
    """
    Run NLI inference on a single (evidence_passage, claim) pair.
    Evidence passage is Premise; Atomic claim is Hypothesis.

    Returns:
        dict with:
          - entailment_prob (float)
          - contradiction_prob (float)
          - neutral_prob (float)
          - verdict (str): "entailment" | "contradiction" | "neutral"
    """
    if not claim or not claim.strip() or not passage or not passage.strip():
        return {
            "entailment_prob": 0.0,
            "contradiction_prob": 0.0,
            "neutral_prob": 1.0,
            "verdict": "neutral",
        }

    encoder = _get_encoder()
    # CrossEncoder takes list of (premise, hypothesis) tuples
    # Premise = passage, Hypothesis = claim
    pairs = [(passage.strip(), claim.strip())]
    scores = encoder.predict(pairs, apply_softmax=True)[0]

    # Map scores dynamically using the model's verified label mapping
    probs = {}
    for idx, score in enumerate(scores):
        label_name = _label_mapping.get(idx, f"label_{idx}")
        probs[label_name] = round(float(score), 4)

    entailment = probs.get("entailment", 0.0)
    contradiction = probs.get("contradiction", 0.0)
    neutral = probs.get("neutral", 0.0)

    verdict = max(["entailment", "contradiction", "neutral"], key=lambda k: probs.get(k, 0.0))

    return {
        "entailment_prob": entailment,
        "contradiction_prob": contradiction,
        "neutral_prob": neutral,
        "verdict": verdict,
    }


def verify_batch(claim: str, passages: list[dict]) -> list[dict]:
    """
    Verify a claim against multiple ranked passages in a single batched tensor pass.

    Args:
        claim: Atomic claim text (Hypothesis)
        passages: List of passage dicts [{"passage": str, "similarity": float, ...}]

    Returns:
        List of passage dicts enriched with NLI probabilities and verdict.
    """
    return verify_groups([(claim, passages)])[0]


def verify_groups(groups):
    """Flatten for one batched prediction, then restore per-claim provenance."""
    results = [[] for _ in groups]
    items = [(i, p, (p["passage"].strip(), claim.strip()))
             for i, (claim, passages) in enumerate(groups) if claim and claim.strip()
             for p in passages if p.get("passage", "").strip()]
    if not items:
        return results
    encoder = _get_encoder()
    pairs = list(dict.fromkeys(pair for _, _, pair in items))
    predictions = encoder.predict(pairs, apply_softmax=True, batch_size=16)
    by_pair = dict(zip(pairs, predictions, strict=True))
    for group_index, p, pair in items:
        scores = by_pair[pair]
        probs = {}
        for idx, score in enumerate(scores):
            label_name = _label_mapping.get(idx, f"label_{idx}")
            probs[label_name] = round(float(score), 4)

        entailment = probs.get("entailment", 0.0)
        contradiction = probs.get("contradiction", 0.0)
        neutral = probs.get("neutral", 0.0)
        verdict = max(["entailment", "contradiction", "neutral"], key=lambda k: probs.get(k, 0.0))

        results[group_index].append({
            **p,
            "entailment_prob": entailment,
            "contradiction_prob": contradiction,
            "neutral_prob": neutral,
            "verdict": verdict,
        })

    return results
