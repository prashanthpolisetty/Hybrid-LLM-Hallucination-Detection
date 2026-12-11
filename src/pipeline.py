"""
src/pipeline.py
───────────────
Main Pipeline Orchestrator.
Wires all modules together in sequence and yields live stage events
for SSE streaming to the FastAPI backend.
Integrates retrieval status tracking and predicate-preserving claim extraction.
"""
from __future__ import annotations
import logging
from typing import Generator
from src.llm.client import generate
from src.claims.extractor import extract_claims
from src.consistency.self_consistency import evaluate_claim_consistency
from src.web_retrieval.search_client import search
from src.web_retrieval.page_scraper import scrape
from src.evidence.ranker import rank_passages
from src.evidence.nli_verifier import verify_batch
from src.features.engineer import build_feature_vector, determine_retrieval_status
from src.detector.predictor import predict
from src.mitigation.corrector import correct_multiple, verify_correction
from src.storage import save_query, save_claim, save_evidence
from src.config_loader import cfg

logger = logging.getLogger(__name__)

ANSWER_PROMPT = """Answer the following question with accurate, concise information.

Question: {question}

Answer:"""


def run_pipeline(question: str, phase: int | None = None, model_name: str | None = None) -> Generator[dict, None, None]:
    """
    Full pipeline generator — yields stage events for SSE streaming.
    Each event is a dict: {stage, status, data}

    Args:
        question:   User question to verify.
        phase:      1 = Gemini API, 2 = Local Ollama (qwen2.5:7b by default).
        model_name: Optional Ollama model override for Phase 2 (e.g. "qwen2.5:7b").

    Final event has status="complete" with full result payload.
    """
    clean_question = question.strip()

    # ── Stage 1: LLM Answer Generation ────────────────────────
    yield {"stage": "llm_generation", "status": "start", "data": {}}
    prompt = ANSWER_PROMPT.format(question=clean_question)
    original_answer = generate(prompt, phase=phase, model_name=model_name)
    yield {"stage": "llm_generation", "status": "done", "data": {"answer": original_answer}}

    # ── Stage 2: Atomic Claim Extraction ──────────────────────
    # Pass question to preserve predicates for elliptical answers (e.g. "Neil Armstrong in 1969.")
    yield {"stage": "claim_extraction", "status": "start", "data": {}}
    claims = extract_claims(original_answer, question=clean_question, phase=phase, model_name=model_name)
    yield {"stage": "claim_extraction", "status": "done", "data": {"claims": claims}}

    # ── Process each claim through the verification pipeline ──
    claim_results = []

    for claim in claims:
        claim_id = claim["id"]
        claim_text = claim["text"]

        # ── Stage 3: Self-Consistency ──────────────────────────
        yield {"stage": "self_consistency", "status": "start", "data": {"claim_id": claim_id}}
        n_samples = cfg["self_consistency"]["num_samples"]
        consistency = evaluate_claim_consistency(
            clean_question,
            claim_text,
            n_samples,
            phase,
            model_name=model_name,
        )
        yield {"stage": "self_consistency", "status": "done", "data": {"claim_id": claim_id}}

        # ── Stage 4: Web Retrieval ─────────────────────────────
        yield {"stage": "web_retrieval", "status": "start", "data": {"claim_id": claim_id}}
        retrieval_error = None
        search_results = []
        all_passages = []
        source_map = {}

        try:
            search_results = search(claim_text)
            for result in search_results:
                passages = scrape(result["url"])
                for p in passages:
                    source_map[p] = result["url"]
                all_passages.extend(passages)
        except Exception as e:
            logger.warning(f"Web retrieval exception for claim {claim_id}: {e}")
            retrieval_error = str(e)

        retrieval_status = determine_retrieval_status(all_passages, retrieval_error=retrieval_error)

        yield {"stage": "web_retrieval", "status": "done", "data": {
            "claim_id": claim_id,
            "sources_found": len(search_results),
            "passages_extracted": len(all_passages),
            "retrieval_status": retrieval_status,
        }}

        # ── Stage 5: Evidence Selection & NLI Verification ────
        yield {"stage": "nli_verification", "status": "start", "data": {"claim_id": claim_id}}
        verified_evidence = []
        if all_passages:
            ranked = rank_passages(claim_text, all_passages, phase=phase)
            verified_evidence = verify_batch(claim_text, ranked)
            # Attach source URLs to each evidence item
            for ev in verified_evidence:
                ev["source_url"] = source_map.get(ev.get("passage", ""), "unknown")

        yield {"stage": "nli_verification", "status": "done", "data": {"claim_id": claim_id}}

        # ── Stage 6: Feature Engineering & ML Scoring ─────────
        yield {"stage": "xgboost_scoring", "status": "start", "data": {"claim_id": claim_id}}
        features = build_feature_vector(consistency, verified_evidence, retrieval_error=retrieval_error)
        prediction = predict(features, retrieval_status=retrieval_status)

        yield {"stage": "xgboost_scoring", "status": "done", "data": {
            "claim_id": claim_id,
            "risk_score": prediction["risk_score"],
            "risk_label": prediction["risk_label"],
            "verification_category": prediction["verification_category"],
            "model_used": prediction["model_used"],
            "explanation": prediction["explanation"],
            "confidence": prediction.get("confidence", 0.0),
            "confidence_interval": prediction.get("confidence_interval", [0.0, 1.0]),
        }}

        claim_results.append({
            "claim_id": claim_id,
            "claim_text": claim_text,
            "risk_score": prediction["risk_score"],
            "risk_label": prediction["risk_label"],
            "verification_category": prediction["verification_category"],
            "model_used": prediction["model_used"],
            "explanation": prediction["explanation"],
            "confidence": prediction.get("confidence", 0.0),
            "confidence_interval": prediction.get("confidence_interval", [0.0, 1.0]),
            "consistency": consistency,
            "evidence": verified_evidence,
            "retrieval_status": retrieval_status,
        })

    # ── Stage 7: Unified Multi-Claim Mitigation ───────────────
    yield {"stage": "mitigation", "status": "start", "data": {}}
    high_risk_claims = [c for c in claim_results if c["risk_label"] == "HIGH"]
    unverified_claims = [c for c in claim_results if c["risk_label"] == "UNVERIFIED"]

    if high_risk_claims:
        overall_risk = "HIGH"
    elif unverified_claims:
        overall_risk = "UNVERIFIED"
    else:
        overall_risk = "LOW"

    final_corrected = None
    if high_risk_claims:
        final_corrected = correct_multiple(
            question=clean_question,
            original_answer=original_answer,
            flagged_claims=high_risk_claims,
            phase=phase,
            model_name=model_name,
        )

    yield {"stage": "mitigation", "status": "done", "data": {
        "flagged_claims_count": len(high_risk_claims),
        "unverified_claims_count": len(unverified_claims),
        "mitigated": bool(final_corrected),
    }}

    # ── Stage 8: Post-Correction Verification ─────────────────
    yield {"stage": "post_verification", "status": "start", "data": {}}
    if final_corrected:
        all_retrieved_evidence = [
            ev
            for c in claim_results
            for ev in c.get("evidence", [])
        ]
        post_verification = verify_correction(
            corrected_answer=final_corrected,
            evidence_passages=all_retrieved_evidence,
            question=clean_question,
        )
    else:
        post_verification = {
            "status": "not_required",
            "verified": overall_risk == "LOW",
            "claims_checked": 0,
            "supported_claims": 0,
            "contradicted_claims": 0,
            "max_entailment_prob": 0.0,
            "max_contradiction_prob": 0.0,
            "claim_checks": [],
            "summary": "No mitigation required; original response verified directly.",
        }

    yield {"stage": "post_verification", "status": "done", "data": {
        "status": post_verification["status"],
        "verified": post_verification["verified"],
        "claims_checked": post_verification["claims_checked"],
    }}

    # Best supporting evidence from top low-risk claims
    supporting_evidence = []
    if overall_risk == "LOW" and claim_results:
        top_ev = claim_results[0].get("evidence", [])
        supporting_evidence = [
            {"passage": e["passage"], "source_url": e.get("source_url", "")}
            for e in top_ev[:2] if e.get("passage")
        ]

    # ── Persist Run Data to SQLite Database ───────────────────
    try:
        active_model = cfg["llm"]["gemini_model"] if phase != 2 else (model_name or cfg["llm"]["local_model"])
        q_id = save_query(
            question=clean_question,
            raw_answer=original_answer,
            llm_model=active_model,
            overall_risk=overall_risk,
            corrected_answer=final_corrected,
        )
        for idx, c in enumerate(claim_results, 1):
            c_id = save_claim(
                query_id=q_id,
                claim_index=idx,
                claim_text=c["claim_text"],
                risk_score=c["risk_score"],
                risk_label=c["risk_label"],
            )
            for ev in c.get("evidence", []):
                save_evidence(
                    claim_id=c_id,
                    source_url=ev.get("source_url", ""),
                    passage_text=ev.get("passage", ""),
                    similarity_score=ev.get("similarity", 0.0),
                    entailment_prob=ev.get("entailment_prob", 0.0),
                    contradiction_prob=ev.get("contradiction_prob", 0.0),
                    neutral_prob=ev.get("neutral_prob", 0.0),
                )
    except Exception as e:
        logger.warning(f"Error persisting to SQLite: {e}")

    # ── Final Complete Event ───────────────────────────────────
    yield {
        "stage": "complete",
        "status": "complete",
        "data": {
            "question": clean_question,
            "original_answer": original_answer,
            "overall_risk_label": overall_risk,  # "LOW", "HIGH", or "UNVERIFIED"
            "claim_results": claim_results,
            "corrected_answer": final_corrected,        # Set if HIGH risk
            "post_verification": post_verification,     # Stage 8 NLI verification of correction
            "supporting_evidence": supporting_evidence, # Set if LOW risk
        },
    }
