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
from concurrent.futures import ThreadPoolExecutor, wait
from time import perf_counter
from urllib.parse import urldefrag
from typing import Generator
from src.llm.client import generate, _metrics
from src.claims.extractor import extract_claims
from src.consistency.self_consistency import evaluate_claim_consistency
from src.web_retrieval.search_client import search
from src.web_retrieval.page_scraper import scrape
from src.evidence.ranker import rank_passages
from src.evidence.nli_verifier import verify_groups
from src.features.engineer import build_feature_vector, determine_retrieval_status
from src.detector.predictor import predict
from src.mitigation.corrector import correct_multiple, verify_correction
from src.storage import save_query, save_claim, save_evidence
from src.config_loader import cfg, HOSTED

logger = logging.getLogger(__name__)

ANSWER_PROMPT = """Answer the following question with accurate, concise information.

Question: {question}

Answer:"""


_coordinator = ThreadPoolExecutor(max_workers=4, thread_name_prefix="retrieval")
_searches = ThreadPoolExecutor(max_workers=3, thread_name_prefix="search")
_pages = ThreadPoolExecutor(max_workers=5, thread_name_prefix="page")


def _retrieve(text):
    return list(dict.fromkeys(urldefrag(r["url"]).url for r in search(text)))


def _retrieve_all(texts, deadline):
    start = perf_counter()
    if start >= deadline:
        return {}, set(texts), {}, set(), 0
    searches = {text: _searches.submit(_retrieve, text) for text in dict.fromkeys(texts)}
    sources, errors = _collect(searches, deadline)
    urls = dict.fromkeys(url for group in sources.values() for url in group)
    pages, failed = _collect({url: _pages.submit(scrape, url) for url in urls}, deadline)
    return sources, errors, pages, failed, round((perf_counter() - start) * 1000, 1)


def _collect(futures, deadline):
    if not futures:
        return {}, set()
    done, pending = wait(futures.values(), timeout=max(0, deadline - perf_counter()))
    for future in pending:
        future.cancel()
    values = {key: future.result() for key, future in futures.items()
              if future in done and not future.cancelled() and future.exception() is None}
    return values, set(futures) - values.keys()


def run_pipeline(question, phase=None, model_name=None):
    # Reset context before each yield so interleaved generators stay isolated.
    metrics = {"llm_attempts": 0}
    start = perf_counter()
    stream = _run(question, phase, model_name, metrics)
    while True:
        token = _metrics.set(metrics)
        try:
            event = next(stream, None)
        finally:
            _metrics.reset(token)
        if event is None:
            return
        elapsed = round((perf_counter() - start) * 1000, 1)
        if event["stage"] == "llm_generation" and event["status"] == "done":
            metrics["original_answer_ms"] = elapsed
        if event["stage"] == "complete":
            event["data"]["metrics"] = dict(metrics, total_ms=elapsed)
        yield event


def _run(question: str, phase: int | None = None, model_name: str | None = None, metrics=None) -> Generator[dict, None, None]:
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

    claim_results = []
    texts = [c["text"] for c in claims]
    start = perf_counter()
    deadline = start + cfg["web_retrieval"].get("deadline_seconds", 15)
    retrieval = _coordinator.submit(_retrieve_all, texts, deadline)
    for c in claims:
        yield {"stage": "self_consistency", "status": "start", "data": {"claim_id": c["id"]}}
    scores, vectors = evaluate_claim_consistency(
        clean_question, texts, phase=phase, model_name=model_name)
    metrics["consistency_ms"] = round((perf_counter() - start) * 1000, 1)
    for c in claims:
        yield {"stage": "self_consistency", "status": "done", "data": {"claim_id": c["id"]}}
        yield {"stage": "web_retrieval", "status": "start", "data": {"claim_id": c["id"]}}

    sources, search_errors, pages, failed, retrieval_ms = retrieval.result()
    metrics.update(unique_urls=len(pages) + len(failed), failed_urls=len(failed),
                   searches=len(set(texts)), retrieval_ms=retrieval_ms)

    groups, statuses = [], []
    for i, claim in enumerate(claims):
        text = claim["text"]
        links = sources.get(text, [])
        source_map = {}
        for url in links:
            for passage in pages.get(url, []):
                source_map.setdefault(passage, url)
        error = text in search_errors or (not source_map and bool(failed.intersection(links)))
        status = determine_retrieval_status(list(source_map), "retrieval_failed" if error else None)
        statuses.append(status)
        yield {"stage": "web_retrieval", "status": "done", "data": {
            "claim_id": claim["id"], "sources_found": len(links),
            "passages_extracted": len(source_map), "retrieval_status": status}}
        yield {"stage": "nli_verification", "status": "start", "data": {"claim_id": claim["id"]}}
        ranked = rank_passages(text, list(source_map), phase=phase,
                               claim_vector=None if vectors is None else vectors[i])
        groups.append((text, [dict(p, source_url=source_map[p["passage"]]) for p in ranked]))

    start = perf_counter()
    batches = verify_groups(groups)
    metrics["nli_ms"] = round((perf_counter() - start) * 1000, 1)
    for claim, consistency, retrieval_status, verified_evidence in zip(
            claims, scores, statuses, batches, strict=True):
        claim_id, claim_text = claim["id"], claim["text"]
        yield {"stage": "nli_verification", "status": "done", "data": {"claim_id": claim_id}}
        yield {"stage": "xgboost_scoring", "status": "start", "data": {"claim_id": claim_id}}
        features = build_feature_vector(consistency, verified_evidence)
        prediction = predict(features, retrieval_status=retrieval_status)

        yield {"stage": "xgboost_scoring", "status": "done", "data": {
            "claim_id": claim_id,
            "risk_score": prediction["risk_score"],
            "risk_label": prediction["risk_label"],
            "verification_category": prediction["verification_category"],
            "model_used": prediction["model_used"],
            "explanation": prediction["explanation"],
        }}

        claim_results.append({
            "claim_id": claim_id,
            "claim_text": claim_text,
            "risk_score": prediction["risk_score"],
            "risk_label": prediction["risk_label"],
            "verification_category": prediction["verification_category"],
            "model_used": prediction["model_used"],
            "explanation": prediction["explanation"],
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
    elif unverified_claims or not claim_results:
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

    if final_corrected and final_corrected.startswith(("Correction unavailable:", "Correction could not be generated")):
        final_corrected = None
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
            "status": "failed" if high_risk_claims else "not_required",
            "verified": overall_risk == "LOW",
            "claims_checked": 0,
            "supported_claims": 0,
            "contradicted_claims": 0,
            "max_entailment_prob": 0.0,
            "max_contradiction_prob": 0.0,
            "claim_checks": [],
            "summary": "No correction available." if high_risk_claims else "No correction requested.",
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
            for e in top_ev if e.get("passage") and e.get("entailment_prob", 0) >= cfg["features"]["entailment_threshold"]
        ]

    # ── Persist Run Data to SQLite Database ───────────────────
    if not HOSTED:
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
