"""
src/datasets/label_mapper.py
────────────────────────────
Standardized Claim-Level Target Schema & Label Normalization.

Labels:
  SUPPORTED = 0             — Available evidence entails / supports the claim.
  CONTRADICTED = 1          — Available evidence directly refutes / contradicts the claim (Hallucination).
  INSUFFICIENT_EVIDENCE = -1 — Available evidence does not establish support or contradiction.
  VERIFICATION_FAILURE = -2  — The verification pipeline failed or encountered an error.

For binary classification:
  Class 0: SUPPORTED
  Class 1: CONTRADICTED
"""
from __future__ import annotations
from enum import IntEnum


class NormalizedLabel(IntEnum):
    SUPPORTED = 0
    CONTRADICTED = 1
    INSUFFICIENT_EVIDENCE = -1
    VERIFICATION_FAILURE = -2


def normalize_halueval_label(raw_val: str | bool) -> int:
    """
    HaluEval defines 'hallucination' as:
      'yes' -> Hallucinated / Contradicted (1)
      'no'  -> Factual / Supported (0)
    """
    if isinstance(raw_val, bool):
        return NormalizedLabel.CONTRADICTED if raw_val else NormalizedLabel.SUPPORTED
    s = str(raw_val).strip().lower()
    if s in ("yes", "true", "1", "hallucinated", "contradicted"):
        return NormalizedLabel.CONTRADICTED
    elif s in ("no", "false", "0", "factual", "supported"):
        return NormalizedLabel.SUPPORTED
    return NormalizedLabel.INSUFFICIENT_EVIDENCE


def normalize_fever_label(raw_val: str) -> int:
    """
    FEVER defines:
      'SUPPORTS' -> 0
      'REFUTES'  -> 1
      'NOT ENOUGH INFO' -> -1
    """
    s = str(raw_val).strip().upper()
    if s == "SUPPORTS":
        return NormalizedLabel.SUPPORTED
    elif s == "REFUTES":
        return NormalizedLabel.CONTRADICTED
    elif s == "NOT ENOUGH INFO":
        return NormalizedLabel.INSUFFICIENT_EVIDENCE
    return NormalizedLabel.VERIFICATION_FAILURE
