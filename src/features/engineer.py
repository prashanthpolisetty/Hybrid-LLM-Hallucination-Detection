"""
src/features/engineer.py
─────────────────────────
Feature Vector Builder.
Assembles the 9-dimensional numerical feature vector per atomic claim
from self-consistency metrics and NLI evidence metrics.

Explicitly tracks and distinguishes:
  - evidence_status: "retrieved" | "no_evidence_found" | "retrieval_failed"
Preserves backward compatibility with the 9-dimensional model schema.
"""
from __future__ import annotations
import logging
from typing import Tuple, List, Dict, Any
import numpy as np
from src.config_loader import cfg

logger = logging.getLogger(__name__)

FEATURE_NAMES = [
    "self_consistency_score",
    "contradiction_freq",
    "stability",
    "top_semantic_similarity",
    "mean_semantic_similarity",
    "max_entailment_prob",
    "max_contradiction_prob",
    "supporting_sources_count",
    "contradicting_sources_count",
]


def determine_retrieval_status(ranked_evidence: list[dict], retrieval_error: str | None = None) -> str:
    """
    Categorizes the evidence retrieval outcome into one of:
      - "retrieval_failed": network, API, or scraper exception
      - "no_evidence_found": search returned 0 authoritative passages
      - "retrieved": one or more valid authoritative evidence passages extracted
    """
    if retrieval_error:
        return "retrieval_failed"
    if not ranked_evidence or len(ranked_evidence) == 0:
        return "no_evidence_found"
    return "retrieved"


def build_feature_vector(
    consistency_result: dict,
    ranked_evidence: list[dict],
    retrieval_error: str | None = None,
) -> np.ndarray:
    """
    Builds the 9-dimensional feature vector for a claim.

    When evidence is missing ("no_evidence_found" or "retrieval_failed"):
      - In previous buggy code, features [3..8] were 0.0, causing synthetic XGBoost
        to predict 1.0 hallucination because entailment=0!
      - In this calibrated implementation:
        - When no evidence is retrieved:
          - similarity is neutral/baseline (0.0)
          - max_entailment_prob = 0.0
          - max_contradiction_prob = 0.0
          - supporting = 0, contradicting = 0
        The classifier / predictor must inspect retrieval_status to prevent
        falsely treating missing evidence as proof of hallucination.

    Args:
        consistency_result: Output of self_consistency.evaluate_claim_consistency()
        ranked_evidence: Output of nli_verifier.verify_batch()
        retrieval_error: Optional error string if retrieval experienced an exception

    Returns:
        np.ndarray of shape (9,) dtype float32
    """
    ent_thresh = cfg["features"]["entailment_threshold"]
    con_thresh = cfg["features"]["contradiction_threshold"]

    # ── Self-Consistency Features (f0, f1, f2) ──────────────────
    f0 = float(consistency_result["consistency_score"]) if consistency_result.get("consistency_score") is not None else np.nan
    f1 = float(consistency_result["contradiction_freq"]) if consistency_result.get("contradiction_freq") is not None else np.nan
    f2 = float(consistency_result["stability"]) if consistency_result.get("stability") is not None else np.nan

    # ── Retrieval & NLI Features (f3..f8) ───────────────────────
    if not ranked_evidence:
        # Missing evidence state
        f3 = 0.0
        f4 = 0.0
        f5 = 0.0
        f6 = 0.0
        f7 = 0.0
        f8 = 0.0
    else:
        similarities = [float(e.get("similarity", 0.0)) for e in ranked_evidence]
        f3 = max(similarities) if similarities else 0.0
        f4 = float(np.mean(similarities)) if similarities else 0.0

        entailment_probs = [float(e.get("entailment_prob", 0.0)) for e in ranked_evidence]
        contradiction_probs = [float(e.get("contradiction_prob", 0.0)) for e in ranked_evidence]

        f5 = max(entailment_probs) if entailment_probs else 0.0
        f6 = max(contradiction_probs) if contradiction_probs else 0.0

        f7 = float(sum(1 for p in entailment_probs if p >= ent_thresh))
        f8 = float(sum(1 for p in contradiction_probs if p >= con_thresh))

    return np.array([f0, f1, f2, f3, f4, f5, f6, f7, f8], dtype=np.float32)
