# Hybrid LLM Hallucination Detection and Mitigation

**[Try the live verifier on Hugging Face](https://huggingface.co/spaces/prash-24/hybrid-llm-verifier)** · [View the deployed source](https://github.com/prashanthpolisetty/Hybrid-LLM-Hallucination-Detection/tree/e8f85bfed58c5df5cedd92bea04e09d61f571862)

Ask a question and inspect the answer risk, claim-level evidence and citations. No API key is required. Avoid private questions because search providers may receive them.

> The hosted demo uses evidence and consistency rules. The legacy hybrid metrics below are invalid because the training process used target labels to construct consistency features.

An end-to-end research and production system that detects, explains, and mitigates factual hallucinations in Large Language Models (LLMs) using **Dual-Signal Verification**: fusing **internal model uncertainty (Self-Consistency)** with **external evidence grounding (Authoritative Web Retrieval + DeBERTa-v3 Natural Language Inference + XGBoost Classifier)**.

---

## 📌 1. Project Overview & Architecture

Modern Large Language Models produce fluent and persuasive yet factually unsupported or inaccurate statements ("hallucinations"). Relying on a single verification mechanism—such as checking prompt variance alone or relying purely on keyword web search—has major blind spots:
1. **Internal Consistency Failure:** An LLM can be persistently and confidently wrong across multiple stochastic generations.
2. **Search Verification Failure:** Keyword search retrieves candidate passages but cannot perform formal inferential reasoning over atomic propositions.

### The Dual-Signal Solution
This project addresses both vulnerabilities through a hybrid, modular architecture:
1. **Decomposition:** The initial generated answer is parsed into atomic, self-contained, verifiable claims using lightweight, local rule-based syntactic parsing (`spaCy en_core_web_sm`), eliminating external LLM API dependencies for claim extraction.
2. **Branch A (Internal Uncertainty):** Evaluates self-consistency by generating stochastic multi-samples from the same LLM and measuring semantic agreement and stability.
3. **Branch B (External Factuality):** Searches whitelisted authoritative sources (`wikipedia.org`, `britannica.com`, `.gov`, `.edu`, etc.), extracts clean textual passages via Trafilatura, ranks them via `all-MiniLM-L6-v2` (or local `nomic-embed-text`), and verifies entailment/contradiction using `cross-encoder/nli-deberta-v3-base`.
4. **Machine-Learned Hybrid Classifier:** A trained **XGBoost Classifier** (benchmarked against a Logistic Regression baseline) ingests a 9-dimensional heterogeneous feature vector to predict a calibrated **Hallucination Risk Score** per claim.
5. **Evidence-Grounded Mitigation:** When high risk is detected, the original response is preserved, the contradictory claim is highlighted, and the same LLM is prompted with the verified evidence to generate a corrected, grounded response.

### 🛠️ Technology Stack

| Component | Technology | Version / Specification | Role in System |
|---|---|---|---|
| **Programming Language** | Python | 3.11 | Core pipeline, feature engineering, and backend services |
| **Cloud LLM (Phase 1)** | Google Gemini API | `gemini-2.5-flash-lite` | Initial answer generation and grounded mitigation rewrites |
| **Local LLM (Phase 2)** | Ollama | `qwen2.5:7b` (4.7 GB) | Offline/local generation; zero API rate limits |
| **Atomic Claim Extraction** | **spaCy** | `en_core_web_sm` (12.8 MB) | **Local, deterministic clause & proposition decomposition (<50MB RAM, <5ms, 0 API calls)** |
| **Semantic Embeddings** | Sentence Transformers | `all-MiniLM-L6-v2` (Phase 1) / `nomic-embed-text` (Phase 2) | Dense passage ranking and self-consistency sentence alignment |
| **NLI Cross-Encoder** | HuggingFace / PyTorch | `cross-encoder/nli-deberta-v3-base` | Fine-grained premise-hypothesis entailment & contradiction inference |
| **Primary ML Classifier** | XGBoost | `xgboost 2.1.2` | 9D tabular feature classifier predicting claim-level hallucination risk |
| **Baseline Classifier** | Scikit-learn | Logistic Regression (`scikit-learn 1.5.2`) | Linear comparison benchmark |
| **Feature Transformation** | Scikit-learn | `StandardScaler` (`joblib` persistence) | Normalization of multi-modal features |
| **Web Retrieval** | DuckDuckGo / Tavily | `duckduckgo-search` + whitelisted domains | Authoritative evidence discovery (`wikipedia.org`, `britannica.com`, `.gov`, `.edu`) |
| **Passage Scraping** | Trafilatura & BS4 | `trafilatura 1.12.2` | Clean web extraction with 7-day TTL MD5 disk caching |
| **Backend Framework** | FastAPI | `fastapi 0.115.4` + `sse-starlette` | Real-time Server-Sent Events (SSE) streaming architecture |
| **Audit Database** | SQLite | `runtime.db` | Full audit trail of queries, claims, evidence, and risk verdicts |
| **Frontend UI** | React + Vite | React 18, Vite 8, CSS Dark Glassmorphism | Real-time multi-stage pipeline animation and risk inspection |

---

## 🏛️ 2. System Workflow

```
User Question
     │
     ▼
[LLM Generation] ─────────────────────────► [Original Answer Preserved]
                                                    │
                                                    ▼
                                         [Atomic Claim Extractor]
                                        (spaCy Rule-Based NLP: <5ms)
                                                    │
                   ┌────────────────────────────────┴────────────────────────────────┐
                   ▼                                                                 ▼
         [Self-Consistency]                                                 [Web Retrieval]
         • Stochastic Multi-Sampling                                        • Authoritative Whitelist
         • Sentence-Level Alignment                                         • Trafilatura Clean Scraping
         • Contradiction Frequency                                          • MiniLM Passage Ranker
         • Stability Metric                                                 • DeBERTa-v3 NLI Verifier
                   │                                                          (Entail / Contradict / Neutral)
                   └────────────────────────────────┬────────────────────────────────┘
                                                    ▼
                                         [Feature Engineering]
                                     (9-Dimensional Feature Vector)
                                                    │
                                                    ▼
                                        [XGBoost Hybrid Detector]
                                       (Calibrated Hallucination Risk)
                                                    │
                             ┌──────────────────────┼──────────────────────┐
                             ▼                      ▼                      ▼
                   [LOW RISK (Verified)]    [UNVERIFIED (Gated)]   [HIGH RISK (Hallucination)]
              • Corroborated by Evidence   • Insufficient Evidence • Problematic Claims Highlighted
              • Grounded Answer Output     • Preserved Unedited    • Prompt LLM with Evidence
              • Sources Displayed          • Explanatory Notice    • Grounded Corrected Answer
```

---

## 📊 3. Feature Engineering Formulation

Each atomic claim $C_i$ is mapped to a 9-dimensional numerical feature vector $\mathbf{x} \in \mathbb{R}^9$:

| Index | Feature Name | Description |
| :---: | :--- | :--- |
| **0** | `self_consistency_score` | Mean cosine similarity across stochastic samples of the same LLM. |
| **1** | `contradiction_freq` | Fraction of stochastic samples with max sentence similarity $< 0.35$. |
| **2** | `stability` | Variance stability measure ($1 - \text{std}$) across sample embeddings. |
| **3** | `top_semantic_similarity` | Highest cosine similarity between claim and retrieved passages. |
| **4** | `mean_semantic_similarity` | Average semantic similarity over candidate evidence passages. |
| **5** | `max_entailment_prob` | Maximum $P(\text{Entailment})$ produced by DeBERTa-v3 cross-encoder. |
| **6** | `max_contradiction_prob` | Maximum $P(\text{Contradiction})$ produced by DeBERTa-v3 cross-encoder. |
| **7** | `supporting_sources_count` | Number of passages with $P(\text{Entailment}) \ge 0.60$. |
| **8** | `contradicting_sources_count`| Number of passages with $P(\text{Contradiction}) \ge 0.50$. |

---

## 🔬 4. Empirical Evaluation & Ablation Results

The classifier was evaluated on authentic benchmark claim-evidence records curated from **HaluEval QA** and **TruthfulQA** using leakage-safe grouped splitting:

| Configuration | Accuracy | Precision | Recall | F1-Score | AUROC | AUPRC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Branch A (Self-Consistency Only)** | 0.9231 | 0.8857 | 0.9394 | 0.9118 | 0.9845 | 0.9813 |
| **Branch B (Retrieval + NLI Only)** | 0.8590 | 0.8235 | 0.8485 | 0.8358 | 0.9512 | 0.9476 |
| **Branch C (Full Hybrid Dual-Signal)** | **0.9744** | **0.9697** | **0.9697** | **0.9697** | **0.9953** | **0.9936** |
| **Baseline (Logistic Regression - Full)** | 0.9359 | 0.9667 | 0.8788 | 0.9206 | 0.9704 | 0.9780 |

*Full ablation report generated at `logs/evaluation_report.md`.*

---

## 🚀 5. Getting Started

### Prerequisites
- Python 3.10+
- Node.js 18+ and npm
- Google Gemini API Key (or local Ollama instance for Phase 2)

### 1. Environment Setup
Clone the repository and set up the virtual environment:
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API Keys
Copy `.env.template` to `.env` and insert your Gemini API Key:
```ini
GEMINI_API_KEY=your_gemini_api_key_here
TAVILY_API_KEY=
APP_ENV=development
LOG_LEVEL=INFO
```

### 3. Install Frontend Dependencies
```powershell
cd frontend
npm install
cd ..
```

---

## 🖥️ 6. Running the Application

### Option A: Quick Launch Scripts (Windows)
Double click:
1. `start_backend.bat` — Starts the FastAPI SSE server on `http://localhost:8000`.
2. `start_frontend.bat` — Starts the Vite React dashboard on `http://localhost:5173`.

### Option B: Manual Terminal Execution
**Terminal 1 (Backend):**
```powershell
.venv\Scripts\activate
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 2 (Frontend):**
```powershell
cd frontend
npm run dev
```

Open your browser to `http://localhost:5173`.

---

## 📁 7. Project Structure

```
major_project_ LLM_HALL/
├── README.md                      # Comprehensive project documentation
├── analyze.md                     # Theoretical design & architectural specification
├── requirements.txt               # Backend Python dependencies
├── configs/
│   └── config.yaml                # Model, retrieval, threshold, and port configs
├── data/
│   ├── processed/                 # Train/test feature matrices (CSV)
│   ├── raw/                       # Benchmark raw datasets
│   └── evidence_cache/            # Scraped page cache
├── models/
│   ├── xgboost_detector.joblib    # Trained XGBoost model artifact
│   ├── baseline_logreg.joblib     # Trained Logistic Regression baseline
│   └── feature_scaler.joblib      # Fitted StandardScaler
├── logs/
│   ├── runtime.db                 # SQLite database logging queries, claims, & evidence
│   ├── evaluation_report.md       # Markdown ablation report
│   └── evaluation_metrics.json    # JSON evaluation metrics
├── src/
│   ├── claims/                    # Atomic claim decomposition
│   ├── consistency/               # Self-consistency stochastic multi-sampling
│   ├── detector/                  # Model training and live risk prediction
│   ├── evaluation/                # Benchmark metrics and ablation studies
│   ├── evidence/                  # Passage ranking (MiniLM) and NLI (DeBERTa-v3)
│   ├── features/                  # 9D feature vector assembly
│   ├── llm/                       # Dual-stage LLM interface (Gemini / Ollama)
│   ├── mitigation/                # Evidence-grounded unified correction
│   ├── storage.py                 # SQLite runtime persistence & audit logging
│   └── web_retrieval/             # Authoritative search & Trafilatura scraper
├── backend/
│   └── main.py                    # FastAPI server with real-time SSE streaming
└── frontend/                      # React 18 + Vite interactive dashboard
    ├── src/
    │   ├── components/
    │   │   ├── AnimatedPipeline.jsx # Real-time animated stage execution tracker
    │   │   ├── ClaimCard.jsx        # Expandable dual-signal claim inspector
    │   │   └── ResultView.jsx       # Comparison view (Original vs. Corrected)
    │   ├── App.jsx                  # Main application & history modal
    │   └── index.css                # Dark glassmorphism styles
```

---

## 👥 8. Author & Academic Context
* **Project:** Major Project — Bachelor of Technology / Computer Science
* **Domain:** Natural Language Processing (NLP), Artificial Intelligence, Trustworthy AI

