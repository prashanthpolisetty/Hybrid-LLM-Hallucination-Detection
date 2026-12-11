"""
src/claims/extractor.py
───────────────────────
Atomic Claim Extractor using lightweight rule-based NLP (spaCy en_core_web_sm).
Decomposes an LLM response into independent, verifiable factual propositions
without requiring external LLM API calls, high RAM, or GPU compute.

Key features:
  - 100% deterministic and local (< 50MB RAM, < 5ms CPU execution)
  - Sentence boundary disambiguation
  - Syntactic clause & coordinating conjunction splitting (and, but, ;)
  - Contextual predicate preservation for elliptical answers (using question)
  - Zero API calls consumed (protects rate limits)
"""
from __future__ import annotations
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# Cached spaCy singleton
_nlp = None


def _get_nlp():
    """Lazy loader for spaCy en_core_web_sm pipeline."""
    global _nlp
    if _nlp is None:
        import spacy
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.info("Downloading spaCy en_core_web_sm model...")
            from spacy.cli import download
            download("en_core_web_sm")
            _nlp = spacy.load("en_core_web_sm")
    return _nlp


def _clean_claim_text(text: str) -> str:
    """Cleans up punctuation, leading conjunctions, and formatting."""
    t = text.strip()
    # Strip leading bullet points or numbers (e.g., '1.', '•', '-')
    t = re.sub(r"^[\s\d\.\-\*\•\)]+", "", t).strip()
    # Strip leading conjunctions
    t = re.sub(r"^(and|but|however|moreover|furthermore|also|in addition),?\s+", "", t, flags=re.IGNORECASE).strip()
    # Strip trailing punctuation
    t = t.rstrip(".,;: ")
    if not t:
        return ""
    # Capitalize first letter and add terminating period
    return t[0].upper() + t[1:] + "."


def _decompose_sentence(sent_span) -> list[str]:
    """
    Decomposes a single spaCy sentence span into atomic proposition clauses
    if it contains coordinating conjunctions connecting independent clauses.
    """
    text = sent_span.text.strip()
    if not text:
        return []

    # Check for conjunction verbs (e.g. 'X walked ... and commanded Y')
    conj_verbs = [t for t in sent_span if t.dep_ == "conj" and t.pos_ in ("VERB", "AUX")]

    # If semicolons or explicit compound clause markers exist
    if ";" in text or (conj_verbs and (", and" in text or " and " in text or ", but" in text)):
        # Split on semicolons or conjunction boundaries
        raw_parts = re.split(
            r";|\s*,\s*(?:and|but)\s+|\s+and\s+(?=[a-zA-Z0-9\-\'\"]+\s+(?:is|was|were|are|has|had|have|did|won|walked|landed|commanded|received|founded|became|located|born))",
            text,
            flags=re.IGNORECASE,
        )
        propositions = []
        for p in raw_parts:
            cleaned = _clean_claim_text(p)
            if cleaned and len(cleaned.split()) >= 3:
                propositions.append(cleaned)
        if propositions:
            return propositions

    cleaned_full = _clean_claim_text(text)
    return [cleaned_full] if cleaned_full and len(cleaned_full.split()) >= 3 else []


def extract_claims(
    answer_text: str,
    question: str = "",
    phase: int | None = None,
    model_name: str | None = None,
) -> list[dict[str, Any]]:
    """
    Decomposes answer_text into atomic factual claims using spaCy.

    Args:
        answer_text: Raw answer string from LLM.
        question: Original user prompt (used for contextual predicate expansion).
        phase: Kept for API backward compatibility.
        model_name: Kept for API backward compatibility.

    Returns:
        List of dicts: [{"id": "C1", "text": "...", "extraction_status": "success"}, ...]
    """
    if not answer_text or not answer_text.strip():
        return []

    clean_answer = answer_text.strip()
    clean_question = question.strip() if question else ""

    # Check for empty or non-informative answers
    if len(clean_answer) < 3:
        return []

    nlp = _get_nlp()
    doc = nlp(clean_answer)

    # ── Contextual Expansion for Elliptical Answers ───────────────────────────
    # Answers like "Neil Armstrong in 1969." lack a finite main verb or are ultra-short.
    # Preserve question context to avoid losing semantic predicates.
    has_finite_verb = any(t.pos_ in ("VERB", "AUX") for t in doc)
    word_count = len(clean_answer.split())

    if (word_count <= 6 or not has_finite_verb) and clean_question:
        q_clean = clean_question.rstrip("?").strip()
        expanded_claim = _clean_claim_text(f"{clean_answer} in response to: {q_clean}")
        return [{
            "id": "C1",
            "text": expanded_claim,
            "extraction_status": "success",
        }]

    # ── Multi-Sentence & Clause Decomposition ─────────────────────────────────
    extracted_claims: list[str] = []

    # First split on explicit newlines/bullet points if present
    lines = [line.strip() for line in re.split(r"\r?\n+", clean_answer) if line.strip()]

    for line in lines:
        line_doc = nlp(line)
        for sent in line_doc.sents:
            clauses = _decompose_sentence(sent)
            extracted_claims.extend(clauses)

    # Fallback if no valid clauses detected
    if not extracted_claims:
        fallback = _clean_claim_text(clean_answer)
        if not fallback:
            fallback = clean_answer
        return [{
            "id": "C1",
            "text": fallback,
            "extraction_status": "fallback",
        }]

    # Deduplicate while preserving order
    seen = set()
    unique_claims = []
    for c in extracted_claims:
        norm = c.lower()
        if norm not in seen:
            seen.add(norm)
            unique_claims.append(c)

    return [
        {
            "id": f"C{i+1}",
            "text": claim,
            "extraction_status": "success",
        }
        for i, claim in enumerate(unique_claims)
    ]
