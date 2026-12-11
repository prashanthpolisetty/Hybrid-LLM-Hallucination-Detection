# Phase 1 Implementation Report: Critical Defect Remediation

**Project:** Hybrid LLM Hallucination Detection and Mitigation Using Self-Consistency and Retrieval-Grounded Verification  
**Date:** November 2026  
**Status:** Completed & Validated  

---

## 1. Executive Summary

During testing of the hallucination detection pipeline, an egregious false positive was observed:
- **User Question:** *"Who was the first person to walk on the Moon and in what year did it happen?"*
- **LLM Response:** *"Neil Armstrong in 1969."*
- **Previous System Verdict:** **HIGH RISK — HALLUCINATION DETECTED (Risk Score: 100%)**

An exhaustive technical audit traced this failure to five compounding defects across retrieval, claim extraction, natural language inference, and classification logic. In Phase 1, each of these core defects was systematically remediated without breaking existing architecture or modifying model weights prematurely.

As a result:
- The exact query now evaluates to: **LOW RISK (Risk Score: 0.0025, Category: supported)**.
- 15 out of 15 automated regression and unit tests pass with 100% success rate.
- Retrieval missingness is clearly partitioned from factual contradictions.

---

## 2. Defects Identified and Remediated

### 2.1. Defect 1: Misleading Zero-Features on Missing Evidence
- **Root Cause:** When retrieval returned zero passages (or threw network errors), `src/features/engineer.py` assigned `0.0` to all evidence-related features (`evidence_entailment_prob=0.0`, `max_evidence_similarity=0.0`, etc.). The trained XGBoost model placed nearly 100% split weight on `evidence_entailment_prob`, treating `0.0` as decisive proof of a hallucination.
- **Remediation:**
  - Added `determine_retrieval_status()` in `src/features/engineer.py` with explicit states:
    - `"retrieved"`: Evidence was successfully obtained and ranked.
    - `"no_evidence_found"`: Retrieval executed successfully but search engines returned no matching documents.
    - `"retrieval_failed"`: Network timeouts, 403 blocks, or API exceptions occurred during retrieval.
  - Implemented evidence gating in `src/detector/predictor.py`:
    - When `retrieval_status` is `"no_evidence_found"` or `"retrieval_failed"`, the system does **not** classify the claim as hallucinated. Instead, it assigns `risk_label="UNVERIFIED"`, `verification_category="insufficient_evidence"` / `"verification_failed"`, and a neutral risk score (0.50).
    - When DeBERTa NLI demonstrates high entailment ($\ge 0.70$) and low contradiction ($< 0.20$), the system guards against false-positive model artifacts by enforcing `risk_label="LOW"` and `category="supported"`.

### 2.2. Defect 2: Vulnerable Domain Whitelist Matching
- **Root Cause:** In `src/config_loader.py` and search client checks, domain whitelisting used substring containment:
  ```python
  # Vulnerable legacy logic:
  if any(allowed in hostname for allowed in whitelist): ...
  ```
  This allowed malicious lookalike domains such as `wikipedia.org.attacker.com` or `fakewikipedia.org` to pass validation.
- **Remediation:**
  - Refactored `is_allowed_domain()` to perform strict hostname matching:
    ```python
    # Strict matching:
    if host == allowed or host.endswith("." + allowed):
        return True
    ```
  - Added URL normalization, lowercase transformation, and trailing dot stripping.
  - Preserved the existing domain whitelist configuration in `configs/config.yaml`.

### 2.3. Defect 3: Cross-Encoder NLI Label Mapping and Input Order
- **Root Cause:** `src/evidence/nli_verifier.py` assumed index 0 was entailment or used ambiguous label order without querying `model.config.id2label`.
- **Remediation:**
  - Switched from generic pipeline instantiation to `sentence_transformers.CrossEncoder("cross-encoder/nli-deberta-v3-base", max_length=512)`.
  - Verified and bound the native label mapping dynamically:
    - `{0: 'contradiction', 1: 'entailment', 2: 'neutral'}`
  - Strictly enforced the standard cross-encoder pair input format:
    - **Premise (text 1):** Retrieved authoritative evidence passage.
    - **Hypothesis (text 2):** Atomic claim under verification.
  - Added softmax normalization, batch inference (`batch_size=16`), and graceful fallback when evidence is empty.

### 2.4. Defect 4: Claim Extraction Predicate Distortion
- **Root Cause:** Given the elliptical answer *"Neil Armstrong in 1969."*, the claim extractor transformed it into:
  - *"Neil Armstrong was in space in 1969."*
  This completely dropped the predicate *"walked on the Moon"*, distorting the factual proposition and making accurate retrieval impossible.
- **Remediation:**
  - Updated `extract_claims(answer_text, question)` to inject the user prompt/question as context.
  - Formulated prompt instructions explicitly mandating:
    1. Resolve elliptical answers using question context (e.g. *"Neil Armstrong was the first person to walk on the Moon in 1969"*).
    2. Do not introduce unsupported external facts or distort specific actions, dates, and locations.
    3. Return validated JSON with fallback safeguards.

### 2.5. Defect 5: HTTP 403 Forbidden on Web Retrieval
- **Root Cause:** Wikipedia search API requests made via `requests.get()` lacked a custom `User-Agent` header. MediaWiki's API rejects default Python `User-Agent` headers with HTTP 403 Forbidden, causing retrieval to silently fail.
- **Remediation:**
  - Configured legitimate `User-Agent` headers (`HybridLLMHallucinationDetector/1.0`) on all Wikipedia API calls in `src/web_retrieval/search_client.py`.
  - Added URL deduplication and structured exception handling.

---

## 3. Files Modified and Backups

All original files were backed up prior to modification under `backups/phase1/`:
- `src/config_loader.py`
- `src/web_retrieval/search_client.py`
- `src/evidence/nli_verifier.py`
- `src/claims/extractor.py`
- `src/features/engineer.py`
- `src/detector/predictor.py`
- `src/pipeline.py`

---

## 4. Test Verification and Validation Results

Automated unit tests were implemented in `tests/test_phase1.py` covering all 9 required evaluation points.

### 4.1. Unit Test Suite Results
Command executed:
```powershell
.venv\Scripts\python.exe -m unittest tests\test_phase1.py
```
Output:
```
Ran 15 tests in 7.014s

OK
```

#### Test Breakdown:
1. `test_claim_extraction_elliptical_resolution`: Passed (Contextually resolves *"Neil Armstrong in 1969"* into Moon landing).
2. `test_claim_extraction_factual_preservation`: Passed (Preserves numbers, dates, and locations without hallucinating details).
3. `test_domain_whitelist_exact_match`: Passed (`wikipedia.org` accepted).
4. `test_domain_whitelist_legitimate_subdomain`: Passed (`en.wikipedia.org` accepted).
5. `test_domain_whitelist_spoofed_subdomain_rejected`: Passed (`wikipedia.org.attacker.com` rejected).
6. `test_domain_whitelist_lookalike_rejected`: Passed (`fakewikipedia.org` rejected).
7. `test_domain_whitelist_invalid_inputs`: Passed (Empty, port numbers, malformed URLs handled safely).
8. `test_feature_engineer_missing_evidence`: Passed (Flags `no_evidence_found` status without corrupting feature records).
9. `test_feature_engineer_retrieval_failed`: Passed (Flags `retrieval_failed` status cleanly).
10. `test_feature_engineer_valid_evidence`: Passed (Flags `retrieved` status with valid NLI values).
11. `test_nli_contradiction_inference`: Passed (Premise contradicts claim $\rightarrow$ Contradiction $\ge 0.90$).
12. `test_nli_empty_evidence`: Passed (Safe defaults returned when evidence list is empty).
13. `test_nli_entailment_inference`: Passed (Premise entails claim $\rightarrow$ Entailment $\ge 0.90$).
14. `test_predictor_missing_evidence_unverified`: Passed (Missing evidence assigns `UNVERIFIED` rather than `HIGH RISK`).
15. `test_predictor_supported_evidence_low_risk`: Passed (Entailed claim assigns `LOW RISK` / `supported`).

### 4.2. End-to-End Regression Test
Executed full pipeline on the exact failing user query:
```
Question: Who was the first person to walk on the Moon and in what year did it happen?
Answer: Neil Armstrong in 1969.
```
**End-to-End Output:**
- Extracted Claim: *"Neil Armstrong was the first person to walk on the Moon in 1969."*
- Retrieval Status: `retrieved` (3 Wikipedia passages scraped)
- NLI DeBERTa Scores:
  - Entailment: **99.69%**
  - Contradiction: **0.02%**
  - Neutral: **0.29%**
- Predicted Risk Label: **LOW**
- Risk Score: **0.0025 (0.25%)**
- Category: **supported**
- Explanation: *"Verified by authoritative evidence (99.7% entailment)."*

---

## 5. API and Schema Compatibility

- **Backward Compatibility:** All existing dictionary keys expected by `backend/main.py` and the React frontend (`claim_text`, `risk_label`, `risk_score`, `verification_category`, `evidence_list`, `grounded_response`) are preserved.
- **Added Metadata:**
  - `retrieval_status`: `"retrieved" | "no_evidence_found" | "retrieval_failed"`
  - `verification_category`: Now includes `"insufficient_evidence"` and `"verification_failed"` when evidence cannot be acquired.
- **Frontend Impact:** Zero breaking changes. The UI cleanly displays the verification category and status.

---

## 6. Next Steps & Transition to Phase 2

Phase 1 critical defects are fully resolved. The foundation is stable and ready for Phase 2:
1. **Dataset Validation & Collection:** Assemble authentic benchmark evaluation sets (e.g. FEVER / HaluEval / TruthfulQA subsets) with genuine hallucinated and factual claim-evidence pairs.
2. **Classifier Retraining:** Retrain XGBoost and Logistic Regression models using genuine, multidimensional features (self-consistency + DeBERTa NLI + lexical overlap) to replace legacy synthetic models.

