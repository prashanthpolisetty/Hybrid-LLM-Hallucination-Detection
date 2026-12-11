# Comprehensive Project Audit & Scientific Architecture Review

**Project Title:** Hybrid LLM Hallucination Detection and Mitigation Using Self-Consistency and Retrieval-Grounded Verification  
**Evaluation Role:** Senior AI/ML Engineer, Research Scientist, and Software Architect  
**Date:** November 2026  
**Status:** Audit Completed — Implementation Pending User Approval  

---

## 1. Executive Diagnosis: Why Did "Neil Armstrong in 1969" Flag as HIGH RISK (100%)?

The user submitted the question:
> *"Who was the first person to walk on the Moon and in what year did it happen?"*  
> **LLM Response:** `"Neil Armstrong in 1969."`

Yet the system flagged it as:
> `🔴 HIGH RISK — HALLUCINATION DETECTED (Risk Score: 0.9950 / 100%)`

### Root Cause Analysis Grounded in System Telemetry & Logs
By querying `logs/runtime.db` (`query_id = 4`), the exact execution trace was uncovered:

1. **Claim Extraction Distortion:**
   * Claim extracted: `"Neil Armstrong was in space in 1969."`
   * The query asked for *"walk on the Moon"*, but the claim was transformed into a vague or shifted proposition.
2. **Web Retrieval & Scraping Failure:**
   * Search query: `"Neil Armstrong was in space in 1969."`
   * DuckDuckGo Search returned 0 whitelisted URLs or Trafilatura scraping extracted 0 valid passages for this specific URL set.
   * `SELECT * FROM evidence WHERE claim_id = 2;` returned **0 rows** in `logs/runtime.db`.
3. **Catastrophic Zero-Default Feature Vector (`src/features/engineer.py`):**
   * When `ranked_evidence` is empty (`[]`), the feature vector builder sets:
     * `top_semantic_similarity = 0.0`
     * `mean_semantic_similarity = 0.0`
     * `max_entailment_prob = 0.0`
     * `max_contradiction_prob = 0.0`
     * `supporting_sources_count = 0`
     * `contradicting_sources_count = 0`
   * Notice that **missing evidence is conflated with zero entailment**.
4. **XGBoost Decision Tree Pathology:**
   * In `models/xgboost_detector.joblib` (trained on synthetic distribution in `src/detector/trainer.py`), the feature importance is:
     * `max_contradiction_prob`: 0.4401
     * `top_semantic_similarity`: 0.3499
     * `max_entailment_prob`: 0.2100
     * `self_consistency_score`: **0.0000**
   * The model completely ignores self-consistency. When `top_semantic_similarity = 0.0` and `max_entailment_prob = 0.0`, the trees evaluate this as a **guaranteed hallucination**, outputting `risk_score = 0.9950 (HIGH RISK)`.
5. **Architectural Confusion:**
   * The system failed to distinguish between:
     * **Contradicted (Falsified):** Evidence directly refutes the claim.
     * **Insufficient Evidence / Retrieval Failure:** Web search failed or returned no text.
     * **Supported:** Evidence entails the claim.
   * Instead, **retrieval silence was treated as 100% proof of a hallucination**.

---

## 2. Current End-to-End Architecture Diagram

```
                              [ User Prompt ]
                                     │
                                     ▼
                          [ LLM Generation ]
                    (Gemini 2.5 Flash Lite API / Ollama)
                                     │
                                     ▼
                         [ Raw Original Answer ]
                                     │
                                     ▼
                        [ Claim Extraction Module ]
          (Lightweight spaCy en_core_web_sm Syntactic Decomposition)
                                     │
                ┌────────────────────┴────────────────────┐
                ▼                                         ▼
   [ Self-Consistency Branch ]               [ Web Retrieval Branch ]
   • Generates N samples from LLM             • Searches DuckDuckGo / Tavily / Wiki
   • Embeds claim vs full answers             • Filters by domain whitelist
   • Computes cosine similarity               • Scrapes via Trafilatura / BS4
   • Stability & contradiction freq           • Ranks passages (all-MiniLM-L6-v2)
                │                             • NLI Inference (DeBERTa-v3 cross-encoder)
                │                               (P(Entail), P(Contradict), P(Neutral))
                └────────────────────┬────────────────────┘
                                     ▼
                        [ Feature Vector Builder ]
                      (9-Dimensional Feature Vector)
                                     │
                                     ▼
                         [ XGBoost ML Detector ]
                       (Trained on Synthetic Data)
                                     │
                                     ▼
                         [ Hallucination Score ]
                         (Threshold tau = 0.50)
                                     │
                ┌────────────────────┴────────────────────┐
                ▼                                         ▼
    [ LOW RISK: Verified ]                    [ HIGH RISK: Hallucination ]
    • Displays original answer                • Flags "HALLUCINATION DETECTED"
    • Displays supporting evidence            • Preserves original answer
                                              • Prompts SAME LLM with evidence
                                              • Generates Corrected Answer
                                              • [PIPELINE TERMINATES: No Verification]
```

---

## 3. Module-by-Module Technical Audit

| Module / File | Responsibility | Current Implementation Status | Classification | Identified Flaws & Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **`src/llm/client.py`** | Multi-tier LLM interface (Gemini API & Ollama) | Working with retry logic & pacing | **Implemented but needs improvement** | Lacks standardized streaming tokens; Ollama fallback not verified when Gemini rate limits trigger. |
| **`src/claims/extractor.py`** | Decomposes answers into atomic testable statements | Lightweight rule-based NLP (`spaCy en_core_web_sm`) | **Optimized & Production Ready** | Replaced LLM prompting with syntactic clause and conjunction splitting. Zero API calls consumed, < 50MB RAM, < 5ms latency, context-preserving elliptical handling. |
| **`src/consistency/self_consistency.py`** | Measures internal model agreement | Compares claim embedding to full-answer text embeddings via MiniLM | **Incorrect implementation (Scientific flaw)** | **Methodological error:** Comparing an atomic claim to an entire paragraph embedding does not test claim truth or contradiction. Semantic similarity $\ne$ logical entailment. |
| **`src/web_retrieval/search_client.py`** | Live external search | DuckDuckGo with Wikipedia API fallback | **Implemented but needs improvement** | Uses naive string queries; domain whitelist check had flawed substring logic (`allowed in hostname`). |
| **`src/web_retrieval/page_scraper.py`** | Scrapes clean text passages | Trafilatura with BS4 fallback + MD5 caching | **Correct and reusable** | Cache works well; needs timeout safety and cleaner sentence boundary parsing for Wikipedia tables. |
| **`src/evidence/ranker.py`** | Ranks passages by semantic similarity | `all-MiniLM-L6-v2` cosine similarity | **Correct and reusable** | Dense ranking works as expected; could benefit from BM25 hybrid ranking to catch exact entity dates/names. |
| **`src/evidence/nli_verifier.py`** | Formal inferential reasoning | `cross-encoder/nli-deberta-v3-base` CPU pipeline | **Implemented but needs improvement** | Does not handle multiple conflicting evidence passages gracefully; lacks explicit premise-hypothesis truncation protection. |
| **`src/features/engineer.py`** | Assembles 9D feature vector $\mathbf{x} \in \mathbb{R}^9$ | Numerical concatenation | **Incorrect implementation (Bug)** | Sets all retrieval/NLI features to 0.0 when retrieval yields no evidence, causing false-positive hallucinations. Lacks missingness indicators. |
| **`src/detector/trainer.py`** | Trains XGBoost and LogReg | Generates synthetic feature distributions | **Requires experimental validation (Scientific flaw)** | **Crucial flaw:** Models are trained on synthetic Gaussian/beta numbers, not real NLP claim-evidence extractions. Artificially drives model to ignore self-consistency. |
| **`src/detector/predictor.py`** | Runs inference with scaler + XGBoost | Loads joblib artifacts | **Correct and reusable** | Functional, but inherits vulnerabilities of the synthetically trained model. |
| **`src/mitigation/corrector.py`** | Rewrites high-risk claims using evidence | Prompt with evidence citations | **Implemented but needs improvement** | Does not re-verify the corrected output (violates the objective of reliable closed-loop mitigation). |
| **`src/storage.py`** | SQLite runtime audit database | Tables for queries, claims, evidence, run_logs | **Correct and reusable** | Schema is clean and functional. |
| **`src/pipeline.py`** | Orchestrates entire sequence | Generator yielding stage events | **Implemented but needs improvement** | Lacks Stage 8: Post-correction claim extraction and NLI re-verification. |
| **`backend/main.py`** | FastAPI REST & SSE endpoints | Async queue thread-worker streaming | **Correct and reusable** | Fast and responsive. |
| **`frontend/src/App.jsx`** | User dashboard & history modal | React 18 + Vite | **Correct and reusable** | Modern, clean glassmorphic UI. |
| **`frontend/src/components/ClaimCard.jsx`** | Claim signal breakdown inspector | React component | **Correct and reusable** | Displays metrics and links clearly. |
| **`frontend/src/components/ResultView.jsx`** | Comparison presentation | React component | **Implemented but needs improvement** | Needs to display post-correction verification results and differentiate between "Contradicted" and "Unverified / Insufficient Evidence". |

---

## 4. Dataset and Training Validation (Critical Audit)

### Inspection of `data/raw/` and `data/processed/`
* `data/raw/`: **Empty directory**. No raw benchmark datasets (FEVER, HaluEval, TruthfulQA) are present.
* `data/processed/`: Contains `train_features.csv` (1,280 rows) and `test_features.csv` (320 rows).
* **The Reality:** These CSV files were produced by `generate_benchmark_feature_data()` inside `src/detector/trainer.py`. They consist of **synthetic random numbers** generated via `np.random.default_rng()`.
* **Scientific Assessment:**
  > [!CAUTION]
  > Training an XGBoost model on synthetic numerical distributions produces arbitrary decision trees that fail on real-world inputs. The near 100% test accuracy reported in `logs/evaluation_report.md` is an artifact of synthetic class separability, not genuine hallucination detection capability. Real NLP benchmark datasets (FEVER, HaluEval) must be processed through the pipeline to generate authentic feature matrices.

---

## 5. Critical Bugs & Scientific Methodology Concerns

### 🔴 Critical Bug 1: Conflation of "No Evidence Found" with "Confirmed Hallucination"
* In `src/features/engineer.py`, if a search fails or no passages are scraped, `max_entailment_prob = 0.0` and `max_contradiction_prob = 0.0`.
* The synthetic XGBoost trees classify any claim with `max_entailment_prob < 0.21` as a **hallucination**, even when `max_contradiction_prob == 0.0` and `self_consistency == 1.0`!
* **Remediation:** Introduce an explicit `evidence_retrieval_status` feature or ternary classification (Supported, Contradicted, Insufficient Evidence). If contradiction probability is low and self-consistency is high, the system must not declare a high-risk hallucination.

### 🔴 Critical Bug 2: Methodological Flaw in Self-Consistency
* `src/consistency/self_consistency.py` calculates cosine similarity between the embedding of a single atomic claim ($C_1$) and the embeddings of $N$ complete paragraph answers.
* **Why this is invalid:** A complete paragraph answer contains many other sentences, causing the global embedding to drift. Cosine similarity only measures topical relatedness, not truth value or contradiction.
* **Remediation:** Implement proposition matching or NLI cross-checking between the sampled responses and the original claim.

### 🔴 Critical Bug 3: Domain Whitelist Substring Matching Vulnerability
* In `src/config_loader.py`:
  ```python
  if any(allowed in hostname for allowed in _exact_domains):
      return True
  ```
* **Security & Reliability Flaw:** Any malicious or spoofed domain containing the substring (e.g., `wikipedia.org.malicious-site.com` or `fake-cdc.gov.co`) will evaluate to `True`.
* **Remediation:** Parse the hostname strictly using `hostname == allowed or hostname.endswith('.' + allowed)`.

### 🟡 High Priority 4: Missing Post-Correction Verification
* Once the LLM generates a mitigated response, the pipeline stops. It never verifies whether the corrected response introduced new hallucinations or hallucinations were actually resolved.
* **Remediation:** Implement Stage 8: Post-correction verification pass.

---

## 6. Prioritized Improvement Roadmap

| Priority | Stage | Action Item | Target Files |
| :---: | :--- | :--- | :--- |
| **P0 (Critical)** | **Stage 1 & 5** | Fix zero-evidence default bug in feature engineering so empty retrieval does not flag 100% hallucination. | `src/features/engineer.py`, `src/detector/predictor.py` |
| **P0 (Critical)** | **Stage 4** | Fix domain whitelist security matching & query formulation to ensure authoritative sources are found. | `src/config_loader.py`, `src/web_retrieval/search_client.py` |
| **P1 (High)** | **Stage 3** | Replace paragraph-level self-consistency with claim-level proposition agreement / NLI verification. | `src/consistency/self_consistency.py` |
| **P1 (High)** | **Stage 2 & 6**| Ingest genuine benchmark dataset (HaluEval / FEVER subset) to build authentic feature matrices and train valid XGBoost weights. | `data/raw/`, `src/detector/trainer.py` |
| **P1 (High)** | **Stage 8** | Implement mandatory Post-Correction Verification in the pipeline and frontend. | `src/pipeline.py`, `src/mitigation/corrector.py`, `ResultView.jsx` |
| **P2 (Medium)** | **Stage 7** | Refine claim extraction prompt to avoid semantic drift (e.g. "walked on moon" $\to$ "was in space"). | `src/claims/extractor.py` |
| **P2 (Medium)** | **Stage 9** | Differentiate UI verdicts: `Supported`, `Contradicted`, and `Unverified / Insufficient Evidence`. | `frontend/src/components/ResultView.jsx` |
| **P2 (Medium)** | **Stage 10**| Construct comprehensive automated test suite (`pytest`) covering unit and integration tests. | `tests/test_pipeline.py` |

---

## 7. Audit Sign-Off

The repository is structurally complete and operational, but suffers from two fundamental flaws:
1. **Feature engineering penalizes missing web evidence as active hallucination.**
2. **The ML classifier was trained on synthetic random numbers rather than real NLP claim-evidence distributions.**

Addressing these points systematically will transform this project into an academically sound, publication-grade B.Tech Major Project.

