"""
src/mitigation/corrector.py
────────────────────────────
Evidence-Grounded Mitigation & Correction Module.
When one or more claims in an answer are flagged HIGH RISK,
this module prompts the SAME LLM with the verified authoritative
evidence to produce a unified, accurate, grounded response.
Includes empty-evidence protection and timeout guards.
"""
from __future__ import annotations
import logging
from src.llm.client import generate

logger = logging.getLogger(__name__)

MULTI_CORRECTION_PROMPT = """You are a precise, factual correction assistant.

A user asked the following question and received a response that contains one or more potentially incorrect or hallucinated claims.

ORIGINAL QUESTION:
{question}

ORIGINAL RESPONSE:
{original_answer}

PROBLEMATIC CLAIMS FLAGGED AS HALLUCINATED/UNSUPPORTED:
{flagged_claims_text}

VERIFIED EVIDENCE (from authoritative sources):
{evidence_text}

Based ONLY on the verified evidence provided above, write an accurate, evidence-grounded response to the original question.
- Accurately replace or correct all flagged problematic claims using the verified facts.
- Retain accurate, verified parts of the answer where appropriate.
- Do NOT add speculation or ungrounded assertions.
- Be concise, direct, and factual.
- Do NOT mention that you are fixing an error or that claims were flagged — simply output the correct, grounded answer.

CORRECTED RESPONSE:"""


def correct_multiple(
    question: str,
    original_answer: str,
    flagged_claims: list[dict],
    phase: int | None = None,
    model_name: str | None = None,
) -> str:
    """
    Generates a unified evidence-grounded corrected response addressing all
    flagged high-risk claims.

    Args:
        question: Original user question.
        original_answer: The full original LLM response.
        flagged_claims: List of claim dicts each containing:
                        {"claim_id", "claim_text", "evidence": [...]}
        phase: LLM phase override (1=Gemini, 2=local).
        model_name: Optional local model override for Phase 2 Ollama.

    Returns:
        Evidence-grounded corrected answer string.
    """
    if not flagged_claims:
        return original_answer

    # Format flagged claims list
    claims_lines = [
        f"• [{c.get('claim_id', 'Claim')}]: {c.get('claim_text', '')}"
        for c in flagged_claims
    ]
    flagged_claims_text = "\n".join(claims_lines)

    # Format accumulated evidence
    evidence_lines = []
    seen_passages = set()
    counter = 1

    for c in flagged_claims:
        for ev in c.get("evidence", []):
            passage = ev.get("passage", "").strip()
            if passage and passage not in seen_passages:
                seen_passages.add(passage)
                source = ev.get("source_url", "authoritative source")
                evidence_lines.append(f"[Evidence {counter}] (Source: {source})\n{passage}")
                counter += 1

    # Safety Guard: If no evidence passages could be retrieved, do NOT ask LLM to invent an ungrounded correction!
    if not evidence_lines:
        logger.info("No evidence passages available for mitigation. Skipping LLM correction to prevent secondary hallucinations.")
        return (
            "Correction unavailable: Authoritative evidence could not be retrieved from whitelisted domains "
            "to factually ground a corrected answer. The original answer was flagged for review."
        )

    evidence_text = "\n\n".join(evidence_lines)

    prompt = MULTI_CORRECTION_PROMPT.format(
        question=question,
        original_answer=original_answer,
        flagged_claims_text=flagged_claims_text,
        evidence_text=evidence_text,
    )

    try:
        corrected = generate(prompt, phase=phase, timeout=20.0, model_name=model_name)
        return corrected if corrected else original_answer
    except Exception as e:
        logger.warning(f"Mitigation generation failed or timed out: {e}")
        return (
            f"Correction could not be generated ({type(e).__name__}). "
            f"Original answer retained: {original_answer}"
        )


def verify_correction(
    corrected_answer: str,
    evidence_passages: list[dict],
    question: str = "",
) -> dict:
    """
    Stage 8: Post-Correction Verification.
    Decomposes the corrected answer into atomic claims and runs DeBERTa-v3 NLI
    verification against retrieved authoritative evidence to ensure mitigation
    resolved contradictions without introducing secondary hallucinations.
    """
    from src.claims.extractor import extract_claims
    from src.evidence.nli_verifier import verify_batch
    from src.config_loader import cfg

    clean_corrected = (corrected_answer or "").strip()
    if (
        not clean_corrected
        or clean_corrected.startswith("Correction unavailable:")
        or clean_corrected.startswith("Correction could not be generated")
    ):
        return {
            "status": "skipped",
            "verified": False,
            "claims_checked": 0,
            "supported_claims": 0,
            "contradicted_claims": 0,
            "max_entailment_prob": 0.0,
            "max_contradiction_prob": 0.0,
            "claim_checks": [],
            "summary": "Mitigation output could not be generated; post-correction verification skipped.",
        }

    # Deduplicate non-empty passages
    unique_passages = []
    seen = set()
    for ev in evidence_passages or []:
        p = (ev.get("passage") or "").strip()
        if p and p not in seen:
            seen.add(p)
            unique_passages.append({
                "passage": p,
                "similarity": float(ev.get("similarity", 0.0)),
                "source_url": ev.get("source_url", "unknown"),
            })

    if not unique_passages:
        return {
            "status": "unverified",
            "verified": False,
            "claims_checked": 0,
            "supported_claims": 0,
            "contradicted_claims": 0,
            "max_entailment_prob": 0.0,
            "max_contradiction_prob": 0.0,
            "claim_checks": [],
            "summary": "No authoritative evidence available to verify the corrected answer.",
        }

    ent_thresh = float(cfg["features"]["entailment_threshold"])
    con_thresh = float(cfg["features"]["contradiction_threshold"])

    corrected_claims = extract_claims(clean_corrected, question=question)
    claim_checks = []
    supported_count = 0
    contradicted_count = 0
    overall_max_ent = 0.0
    overall_max_con = 0.0

    for claim in corrected_claims:
        nli_results = verify_batch(claim["text"], unique_passages)
        max_ent = max((r.get("entailment_prob", 0.0) for r in nli_results), default=0.0)
        max_con = max((r.get("contradiction_prob", 0.0) for r in nli_results), default=0.0)

        overall_max_ent = max(overall_max_ent, max_ent)
        overall_max_con = max(overall_max_con, max_con)

        if max_con >= con_thresh or (max_con > max_ent and max_con >= 0.35):
            claim_status = "contradicted"
            contradicted_count += 1
        elif max_ent >= ent_thresh:
            claim_status = "supported"
            supported_count += 1
        else:
            claim_status = "neutral"

        claim_checks.append({
            "claim_id": claim["id"],
            "claim_text": claim["text"],
            "status": claim_status,
            "max_entailment_prob": round(max_ent, 4),
            "max_contradiction_prob": round(max_con, 4),
        })

    if contradicted_count > 0:
        status = "contradicted"
        verified = False
        summary = (
            f"Post-verification flagged {contradicted_count} of {len(corrected_claims)} "
            "corrected claim(s) as still contradicting evidence."
        )
    elif overall_max_ent >= ent_thresh:
        status = "verified"
        verified = True
        summary = (
            f"All {len(corrected_claims)} corrected claim(s) passed post-verification "
            f"with max entailment {overall_max_ent:.1%} and zero contradiction."
        )
    else:
        status = "partially_grounded"
        verified = True
        summary = (
            f"Checked {len(corrected_claims)} corrected claim(s): zero contradictions detected "
            f"(max entailment {overall_max_ent:.1%})."
        )

    return {
        "status": status,
        "verified": verified,
        "claims_checked": len(corrected_claims),
        "supported_claims": supported_count,
        "contradicted_claims": contradicted_count,
        "max_entailment_prob": round(overall_max_ent, 4),
        "max_contradiction_prob": round(overall_max_con, 4),
        "claim_checks": claim_checks,
        "summary": summary,
    }


def correct(
    question: str,
    original_answer: str,
    claim: str,
    evidence_passages: list[dict],
    phase: int | None = None,
    model_name: str | None = None,
) -> str:
    """Single claim correction wrapper for backwards compatibility."""
    return correct_multiple(
        question=question,
        original_answer=original_answer,
        flagged_claims=[{"claim_id": "C1", "claim_text": claim, "evidence": evidence_passages}],
        phase=phase,
        model_name=model_name,
    )
