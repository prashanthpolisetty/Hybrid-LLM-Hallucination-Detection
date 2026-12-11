# Comprehensive Project Analysis & System Understanding

## Project Title
**Hybrid LLM Hallucination Detection and Mitigation using Self-Consistency and Retrieval-Grounded Verification**

---

## 1. Executive Summary & Objective

Modern Large Language Models (LLMs) produce fluent, persuasive, yet factually erroneous or unsupported statements, commonly known as **hallucinations**. Relying on a single verification technique—such as checking internal consistency alone or relying purely on isolated web lookups—is inadequate:
- An LLM can be consistently wrong across multiple generations.
- Web search alone does not perform formal inferential reasoning over claims.

This project designs and implements a **hybrid, dual-signal detection and evidence-grounded mitigation system**:
1. **Dual-Signal Verification:** Fuses **internal model uncertainty** (Self-Consistency via stochastic multi-sampling from the *same* LLM) with **external factuality** (Web Retrieval + Sentence Transformers + Pretrained DeBERTa-v3 Natural Language Inference).
2. **Machine-Learned Hybrid Classifier:** Engineered numerical features are fed into an **XGBoost Classifier** (benchmarked against a **Logistic Regression** baseline) to compute a calibrated **Hallucination Risk Score** per atomic claim.
3. **Transparent Evidence-Grounded Mitigation:** When a high hallucination risk is flagged:
   - The **original response is preserved and displayed** (never silently overwritten).
   - The **problematic claim and retrieved evidence** are clearly presented to the user.
   - The **same LLM** is prompted with the verified evidence to generate an evidence-grounded correction.
4. **Explicit Architectural Boundary:** The system intentionally **does not include a post-correction re-verification module**. The corrected response is grounded directly by the evidence prompt.

---

## 2. Core Architectural Philosophy & "What Must Not Be Confused"

Based on the project documentation, key technical distinctions must be maintained without ambiguity:

| Entity | What It IS | What It IS NOT |
| :--- | :--- | :--- |
| **AutoHall / HaluEval / RAGTruth** | Offline benchmark datasets used for training feature tables and evaluation. | NOT the live detector. |
| **spaCy (en_core_web_sm)** | Deterministic local syntactic proposition parser (<50MB RAM). | NOT an LLM; does not consume API calls or prompt tokens. |
| **LangChain** | Orchestration framework connecting the application to a single LLM. | NOT the hallucination detector. |
| **Web Retrieval** | Search & extraction pipeline for finding candidate external evidence passages. | NOT evidence verification (search retrieves text; it does not reason). |
| **Self-Consistency** | Statistical agreement/contradiction measure across stochastic samples of the *same* LLM. | NOT proof of ground-truth factuality. |
| **DeBERTa-v3 NLI** | Cross-encoder scoring Entailment, Contradiction, and Neutral relationships. | NOT the final decision maker (only produces feature signals). |
| **XGBoost** | Tabular ML model trained on heterogeneous numerical feature vectors. | NOT an LLM; does not process raw generative text directly. |
| **Mitigation** | Transparent correction presenting original text + warning + evidence + grounded answer. | NOT silent rewriting or text replacement. |
| **Post-Correction** | Final output generation stops after the single grounded correction pass. | NO secondary re-verification loop is performed. |

---

## 3. End-to-End System Workflow & Data Flow

### 3.1 High-Level Flow
```
User Question
     │
     ▼
[LangChain Engine] ──► [Single LLM] ──► [Original Answer Preserved]
                                              │
                                              ▼
                                    [Claim Extraction Module]
                                    (Decompose into Atomic Claims)
                                              │
            ┌─────────────────────────────────┴─────────────────────────────────┐
            ▼                                                                   ▼
  [Self-Consistency Branch]                                          [Web Retrieval Branch]
  • Generate N stochastic samples                                    • Formulate claim search query
    from the SAME LLM                                                • Query Web Search API
  • Compute semantic agreement /                                     • Scrape pages (Trafilatura / BS4)
    contradiction among samples                                      • Segment into passage candidates
  • Extract stability / uncertainty                                  • Rank & select via all-MiniLM-L6-v2
    numerical features                                               • NLI cross-encoder (DeBERTa-v3)
            │                                                          (Entailment / Contradiction / Neutral)
            └─────────────────────────────────┬─────────────────────────────────┘
                                              ▼
                                   [Feature Engineering]
                             (Assemble Heterogeneous Vector)
                                              │
                                              ▼
                                   [XGBoost Hybrid Detector]
                               (Baseline: Logistic Regression)
                                              │
                                              ▼
                                  [Hallucination Risk Score]
                                              │
                       ┌──────────────────────┴──────────────────────┐
                       ▼                                             ▼
             [Low Risk (Verified)]                         [High Risk (Hallucination)]
        • Flag as verified response                   • Flag "HALLUCINATION DETECTED"
        • Output original answer                      • Preserve & display Original Answer
        • Display supporting evidence                 • Highlight problematic atomic claim
                                                      • Show retrieved evidence & NLI status
                                                      • Prompt SAME LLM with verified evidence
                                                      • Output Evidence-Grounded Corrected Answer
                                                      • [PIPELINE TERMINATES - No Re-verification]
```

### 3.2 Detailed Step-by-Step Data Flow

1. **P1: Answer Generation**
   - *Input:* User natural-language question.
   - *Operation:* Invoked via LangChain to a single selected LLM (e.g., via API).
   - *Output:* Raw `original_answer` (persisted in SQLite/JSON runtime logs).
2. **P2: Claim Extraction**
   - *Input:* `original_answer`.
   - *Operation:* Decomposes the answer into discrete, independent, verifiable factual statements (Atomic Claims $C_1, C_2, \dots, C_k$) with unique IDs using `spaCy` (`en_core_web_sm`) syntactic clause decomposition. Preserves contextual predicates for elliptical answers, consumes 0 API calls, and runs entirely in local memory (<50MB RAM, <5ms). Does not edit or correct the text.
   - *Output:* Structured claim list with claim IDs.
3. **P3: Self-Consistency Evaluation**
   - *Input:* Original question + the active LLM.
   - *Operation:* Samples $N$ responses (temperature $> 0$) from the same LLM; computes inter-sample consistency/variance.
   - *Output:* Consistency score, contradiction frequency, stability metric.
4. **P4: Verified Web Retrieval & Evidence Extraction (Authoritative Whitelist)**
   - *Input:* Individual atomic claim $C_i$.
   - *Operation:*
     - Generates targeted factual search queries.
     - Enforces an **Authoritative Domain Whitelist** (e.g., `wikipedia.org`, `britannica.com`, `.gov`, `.edu`, `who.int`, `nasa.gov`, `reuters.com`, `apnews.com`, `bbc.com`).
     - Rejects unverified, user-generated sources (forums, social media, blogs) to prevent noisy or fabricated evidence from contaminating verification.
     - Fetches and parses clean textual content using Trafilatura/BeautifulSoup and segments text into discrete passages.
   - *Output:* Clean candidate evidence passages with verified source metadata (domain, URL, title, verification badge).
5. **P5: Evidence Selection & NLI Verification**
   - *Input:* Claim $C_i$ + Candidate passages.
   - *Operation:*
     - `all-MiniLM-L6-v2` computes cosine similarity to select top-$k$ relevant passages.
     - `cross-encoder/nli-deberta-v3-base` pairs $(C_i, \text{passage})$ to output probabilities for:
       - $P(\text{Entailment})$
       - $P(\text{Contradiction})$
       - $P(\text{Neutral})$
   - *Output:* Top NLI probabilities, best matching evidence passage, evidence status.
6. **P6: Feature Engineering**
   - *Input:* Metrics from P3, P4, and P5.
   - *Operation:* Synthesizes a unified numerical feature vector per claim:
     - Self-consistency agreement score
     - Top retrieval semantic similarity score
     - Mean retrieval semantic similarity score
     - Max Entailment score ($P_{ent}$)
     - Max Contradiction score ($P_{con}$)
     - Neutral score ($P_{neu}$)
     - Number of supporting sources ($P_{ent} > \tau_{ent}$)
     - Number of conflicting sources ($P_{con} > \tau_{con}$)
     - Source agreement ratio
   - *Output:* 1D tabular numerical feature vector $\mathbf{x} \in \mathbb{R}^d$.
7. **P7: Hybrid Hallucination Detection**
   - *Input:* Feature vector $\mathbf{x}$.
   - *Operation:* Evaluated by the pre-trained **XGBoost Classifier** (and Logistic Regression baseline).
   - *Output:* Hallucination Risk Score $S \in [0, 1]$ and binary classification (Low Risk vs. High Risk).
8. **P8: Evidence-Grounded Mitigation (Conditional)**
   - *Trigger:* Fired only if claim risk is classified as **High Risk**.
   - *Operation:*
     - Original response is preserved for UI rendering.
     - A structured prompt containing the user question, original claim, and verified retrieved evidence is dispatched to the **same LLM**.
     - Generates the evidence-grounded corrected response.
   - *Output:* Corrected answer text.
9. **P9: User Presentation**
   - *Output:* Interactive React + Vite UI displaying original text, claim breakdown, evidence links, risk confidence, and corrected text (if mitigated).

---

## 4. Hardware Constraints & Operational Feasibility

* **Target Hardware:** 13th Gen Intel Core i5-1334U with 16 GB RAM.
* **Design Mitigations for Resource Efficiency:**
  - Avoid training large foundation models locally from scratch.
  - LLM text generation is handled via lightweight API calls or optimized quantized local models.
  - Evidence verification uses lightweight, specialized inference models (`cross-encoder/nli-deberta-v3-base` and `sentence-transformers/all-MiniLM-L6-v2`).
  - Web retrieval utilizes caching (evidence cache in SQLite/JSON) to avoid redundant network requests and API rate limits.
  - XGBoost and Logistic Regression are computationally lightweight tabular algorithms that train and infer in milliseconds on CPU.

---

## 5. Technology Stack & Component Mapping

### 5.1 Core Technology Stack

| Role | Technology | Purpose / Configuration |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core language for the entire pipeline. |
| **Orchestration** | LangChain | Manages prompt templates, LLM calls, and output parsers. |
| **Primary LLM (Phase 1)** | **Google Gemini API** (`ChatGoogleGenerativeAI`) | Fast, reliable API for pipeline development, structured claim extraction, multi-sampling, and evidence-grounded correction. |
| **Evaluation LLM (Phase 2)** | **3B – 7B Models** (e.g., Llama-3.2-3B, Qwen2.5-3B/7B, Mistral-7B) | Smaller, less trained models to actively generate realistic factual hallucinations for testing detector sensitivity, recall, and mitigation. |
| **Search API & Domain Whitelist** | Web Search API (DuckDuckGo / Wikipedia API / Tavily) | Live external knowledge retrieval restricted strictly to **Authoritative Whitelisted Domains** (`wikipedia.org`, `britannica.com`, `.gov`, `.edu`, `reuters.com`, `apnews.com`). |
| **HTML / Text Extraction** | Trafilatura / BeautifulSoup4 | Cleans web pages into readable textual passages. |
| **Semantic Similarity** | `sentence-transformers/all-MiniLM-L6-v2` | Passage ranking and claim-passage relevance scoring. |
| **Tabular Hybrid Classifier** | **XGBoost** | Main trained model predicting claim hallucination risk. |
| **Baseline Classifier** | **Logistic Regression** (Scikit-Learn) | Benchmark reference to demonstrate XGBoost performance gain. |
| **Data Manipulation** | Pandas, NumPy | Feature matrix processing and data transformations. |
| **Model Persistence** | Joblib | Serialization of trained XGBoost and scaler models. |
| **Data Storage** | SQLite / JSON | Cache for evidence, queries, claims, runtime logs, and config. |
| **Backend API** | **FastAPI** | High-performance asynchronous REST & SSE (Server-Sent Events) backend to stream live pipeline execution stages. |
| **Frontend Application** | **React (Vite)** | Modern interactive UI with dynamic animated pipeline execution tracking, glassmorphism aesthetics, and claim inspector. |

### 5.2 Two-Stage LLM Deployment Strategy

To ensure seamless pipeline implementation and rigorous validation of hallucination detection:

1. **Phase 1 — Initial Development & Pipeline Stabilization (Gemini API):**
   - **Why:** High instruction-following accuracy, zero local GPU overhead, reliable JSON/structured output for atomic claim extraction, and consistent multi-sample generation.
   - **Role:** Build, debug, and stabilize every modular pipeline stage (Extraction $\to$ Self-Consistency $\to$ Retrieval $\to$ NLI $\to$ Feature Engineering $\to$ XGBoost $\to$ Mitigation).

2. **Phase 2 — Hallucination Inducement & Stress Testing (3B – 7B Models):**
   - **Why:** Advanced frontier models like Gemini have extensive pretraining and frequently give factual answers on general benchmarks, making natural hallucinations rarer. Smaller 3B – 7B parameter models (such as Llama-3.2-3B, Qwen-2.5-3B/7B, or Mistral-7B via Ollama, Hugging Face, or Groq) frequently produce plausible but factually incorrect assertions (hallucinations).
   - **Role:** Rigorously stress-test the XGBoost detector on live, unconstrained hallucinations to demonstrate that the detector accurately detects factual drift, flags high risk, and triggers effective evidence-grounded correction.

### 5.3 React Frontend & Animated Execution Pipeline UX

Because the multi-stage hybrid pipeline performs multiple compute and network tasks (initial LLM response $\to$ claim decomposition $\to$ stochastic multi-sampling $\to$ live web search & scraping $\to$ NLI cross-encoder inference $\to$ XGBoost prediction $\to$ conditional evidence-grounded correction), query response latency can span several seconds.

To provide a responsive, transparent, and engaging user experience:

1. **Live Animated Pipeline Stepper:**
   - The React frontend displays an animated, reactive pipeline visualization with pulsing nodes and active progress tracks while the backend executes:
     - ✍️ **Stage 1: LLM Response Generation** — Generating initial candidate response from the active LLM.
     - 📑 **Stage 2: Atomic Claim Decomposition** — Isolating factual propositions and assigning unique claim IDs.
     - 🔄 **Stage 3: Self-Consistency Sampling** — Running parallel stochastic queries to compute agreement & stability metrics.
     - 🌐 **Stage 4: Web Retrieval & Passage Scraping** — Querying live web search and extracting clean textual evidence passages.
     - ⚖️ **Stage 5: DeBERTa-v3 NLI Verification** — Calculating entailment, contradiction, and neutral distribution for claim-evidence pairs.
     - 📊 **Stage 6: XGBoost Hybrid Risk Scoring** — Fusing tabular features to classify claim hallucination risk.
     - 🛠️ **Stage 7: Evidence-Grounded Correction** — (Triggered if high risk is flagged) Prompting the same LLM with verified evidence.
2. **Real-time Backend Communication:**
   - A FastAPI backend streams progress updates via **Server-Sent Events (SSE)** or WebSockets as each modular step begins and finishes, driving the animated stepper states dynamically.
3. **Focused Initial Result Presentation:**
   - Once backend processing completes, the animation transitions cleanly into a clear, focused final response view containing only the essential verdict and text:
     - **Question Asked:** Clear display of the input user prompt.
     - **Risk Verdict & Status:**
       - **Case A: Low Risk (Supported / Verified)**
         - Risk Badge: `LOW RISK — VERIFIED`
         - Verification Status: **Supported by Evidence**
         - Final Output: The supported response with brief citation/evidence grounding.
       - **Case B: High Risk (Contradicted / Hallucination)**
         - Risk Badge: `HIGH RISK — HALLUCINATION DETECTED`
         - Verification Status: **Contradicted by Evidence**
         - Original Response: Preserved and explicitly marked as contradicted.
         - Corrected Response: The evidence-grounded corrected response generated using retrieved evidence.

---

## 6. Evaluation Framework & Datasets

### 6.1 Datasets
- **AutoHall:** Benchmark dataset for factuality hallucination generation and evaluation.
- **HaluEval & RAGTruth:** Additional benchmark references for hallucination classification.
- **Data Splitting:** Train / Validation / Test splits partitioned strictly by **question/example level** (never claim level) to prevent data leakage.

### 6.2 Metrics
- **Classification Performance:** Accuracy, Precision, Recall, F1-Score, Confusion Matrix.
- **Discriminative Capability:** Area Under ROC Curve (AUROC), Precision-Recall Curve (AUPRC).
- **Ablation Studies:**
  - Self-Consistency features only.
  - Retrieval & NLI features only.
  - Hybrid combined features (evaluating performance delta).
  - Baseline comparison (Logistic Regression vs. XGBoost).

---

## 7. Recommended Repository Structure

```
major_project_ LLM_HALL/
├── analyze.md                      # Comprehensive analysis document
├── requirements.txt                # Python backend dependencies
├── configs/
│   └── config.yaml                 # System, API, thresholds, model settings
├── data/
│   ├── raw/                        # AutoHall / HaluEval raw benchmarks
│   ├── processed/                  # Feature matrices and preprocessed datasets
│   └── evidence_cache/             # Cached web retrieval snippets and URLs
├── models/
│   ├── xgboost_detector.joblib     # Serialized trained XGBoost model
│   ├── baseline_logreg.joblib      # Serialized Logistic Regression baseline
│   └── feature_scaler.joblib       # Fitted feature transformers
├── logs/
│   └── runtime.db                  # SQLite database for run logs & claims
├── src/
│   ├── __init__.py
│   ├── llm/
│   │   └── client.py               # Dual-stage LLM interface (Gemini / 3B-7B)
│   ├── claims/
│   │   └── extractor.py            # Claim extraction & validation module
│   ├── consistency/
│   │   └── self_consistency.py     # Multi-sampling & agreement calculator
│   ├── web_retrieval/
│   │   ├── search_client.py        # Web search API integration
│   │   └── page_scraper.py         # Trafilatura / BS4 text extractor
│   ├── evidence/
│   │   ├── ranker.py               # all-MiniLM-L6-v2 passage ranker
│   │   └── nli_verifier.py         # DeBERTa-v3 cross-encoder verifier
│   ├── features/
│   │   └── engineer.py             # Feature vector builder
│   ├── detector/
│   │   ├── trainer.py              # XGBoost & LogReg training scripts
│   │   └── predictor.py            # Live risk score predictor
│   ├── mitigation/
│   │   └── corrector.py            # Grounded correction prompter (same LLM)
│   └── evaluation/
│       └── metrics.py              # Scikit-learn evaluation & ablation runner
├── backend/
│   └── main.py                     # FastAPI server with SSE streaming endpoints
└── frontend/                       # React + Vite web application
    ├── package.json
    ├── vite.config.js
    ├── src/
    │   ├── components/
    │   │   ├── AnimatedPipeline.jsx # Dynamic animated step-by-step progress tracker
    │   │   ├── ClaimCard.jsx       # Interactive claim & evidence breakdown
    │   │   └── ResultView.jsx      # Original vs. Corrected comparison dashboard
    │   ├── App.jsx
    │   └── index.css
```

---

## 8. Summary & Status

All theoretical principles, architectural constraints, feature pipelines, and evaluation methodologies have been reviewed and structured. **No implementation has been initiated**, in strict accordance with your instructions. Implementation will commence only when you provide explicit direction.
