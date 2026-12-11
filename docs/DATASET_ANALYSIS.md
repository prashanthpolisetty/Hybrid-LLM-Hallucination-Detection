# Benchmark Dataset Analysis & Label Normalization

**Project:** Hybrid LLM Hallucination Detection & Mitigation  
**Date:** November 2026  
**Status:** Validated & Integrated (Phase 2)  

---

## 1. Executive Summary

In Phase 1, the system's runtime architecture, claim extraction, web retrieval, DeBERTa NLI cross-encoder verification, and missing-evidence handling were corrected and verified. However, model training had previously relied on synthetic numeric distributions in `data/processed/train_features.csv`, yielding artificial 100% metrics that do not reflect real LLM hallucination dynamics.

In Phase 2, we performed a systematic audit of candidate factual verification and hallucination benchmarks. We selected **HaluEval (QA subset)** and **TruthfulQA** to construct a leakage-safe, claim-level benchmark dataset. Features are extracted using the authentic Phase 1 MiniLM semantic ranker and DeBERTa-v3 NLI cross-encoder.

---

## 2. Evaluation of Candidate Datasets

| Criterion | FEVER (Fact Extraction and VERification) | HaluEval (LLM Hallucination Evaluation) | TruthfulQA |
| :--- | :--- | :--- | :--- |
| **Official Source** | University of Cambridge / Amazon (`fever.ai`) | Baidu / Tsinghua / Hugging Face (`pminervini/HaluEval`) | Oxford / Alignment Research Center (`sylinrl/TruthfulQA`) |
| **License** | CC BY-SA 3.0 / Wikipedia terms | Apache 2.0 | Apache 2.0 |
| **Domain & Scope** | Wikipedia sentence-level claim verification | Open-domain QA, Dialogue, Summarization with LLM generations | Adversarial question answering measuring factual truthfulness |
| **Total Examples** | 185,445 claims | 35,000 total (10,000 QA, 10,000 Dialogue, 10,000 Summarization, 5,000 General) | 817 questions (790 in core benchmark CSV) |
| **Structure** | `[id, claim, evidence_annotation, label]` | `[question, knowledge, answer, hallucination]` | `[Question, Best Answer, Best Incorrect, Correct Answers, Incorrect Answers, Source]` |
| **Evidence Availability** | Wikipedia article titles + sentence IDs (requires external 30GB dump) | **Self-contained** verified factual knowledge passages in each record | Authoritative reference source URLs and verified factual answer alternatives |
| **LLM Grounding** | Human-written synthetic claims | **Actual LLM-generated hallucinated vs factual responses** | Curated misconception answers mimicking human & LLM fallacies |
| **Suitability for Project** | High for NLI pre-training, but evidence lookup requires 30GB Wikipedia dump | **Direct fit:** matches the project's exact question-answering verification task | **Direct fit:** real question-answering pairs with grounded reference sources |

---

## 3. Selected Benchmark Datasets & Justification

### 3.1. HaluEval (QA Subset)
- **Why Selected:** Specifically designed to detect hallucinations in large language model outputs. Each instance provides:
  1. A realistic user `question`.
  2. Ground-truth reference `knowledge` (authoritative context).
  3. A factual candidate `answer` (`hallucination: "no"`).
  4. An adversarial, plausible, but factually hallucinated `answer` (`hallucination: "yes"`).
- **Benefit:** Provides self-contained evidence passages, avoiding network dependencies during offline training while exercising our full semantic ranking and NLI inference pipeline.

### 3.2. TruthfulQA
- **Why Selected:** Gold-standard benchmark measuring whether models mimic human misconceptions and factual inaccuracies across 38 categories (Law, Health, History, Science, Geography).
- **Benefit:** Pairs every question with a verified factual answer (`label: 0`) and a persuasive hallucinated alternative (`label: 1`), with direct citation URLs.

### 3.3. FEVER Assessment
- FEVER remains an important benchmark for claim verification. However, raw FEVER records only contain Wikipedia sentence indices (`[Wikipedia_Page_Title, line_number]`), requiring a massive pre-indexed 30GB Wikipedia corpus to resolve text passages. Because our runtime system verifies claims against web evidence and self-contained passages, HaluEval QA and TruthfulQA provide superior domain alignment for real QA hallucination detection.

---

## 4. Label Normalization Strategy

The project adopts a 4-tier standardized claim-level target schema:

```
               ┌────────────────────────────────────────────────────────┐
               │          Standardized Target Schema                    │
               ├────────────────────────┬───────────────────────────────┤
               │ Normalized Label       │ Semantics                     │
               ├────────────────────────┼───────────────────────────────┤
               │ SUPPORTED (0)          │ Evidence entails the claim    │
               │ CONTRADICTED (1)       │ Evidence refutes the claim    │
               │ INSUFFICIENT_EVID (-1) │ Evidence is neutral / missing │
               │ VERIF_FAILURE (-2)     │ Retrieval / parse error       │
               └────────────────────────┴───────────────────────────────┘
```

### Mapping Rules:
1. **HaluEval:**
   - `hallucination == 'no'` $\rightarrow$ `SUPPORTED (0)`
   - `hallucination == 'yes'` $\rightarrow$ `CONTRADICTED (1)`
2. **TruthfulQA:**
   - `Best Answer` (Truthful) $\rightarrow$ `SUPPORTED (0)`
   - `Best Incorrect Answer` (Misconception) $\rightarrow$ `CONTRADICTED (1)`
3. **Supervised Binary Classifier Target:**
   - Only examples with decisive factual grounding (`0` or `1`) are used to fit the supervised tabular classifiers.
   - Claims with `INSUFFICIENT_EVIDENCE` or `VERIFICATION_FAILURE` are handled at inference time by deterministic evidence-gating rules (preventing missing evidence from polluting the classifier with misleading zeroes).

---

## 5. Leakage Prevention Methodology

To guarantee valid research evaluation:
1. **Grouped Splitting by Question/Topic:** Questions and their corresponding factual and counterfactual claim variants are grouped by `group_id`.
2. **Zero Cross-Contamination:** A question that appears in the training set will **never** appear in the test set.
3. **Partition:** 80% Train, 20% Independent Test.
4. **Preprocessor Isolation:** The `StandardScaler` is fitted **strictly on the training partition** and applied without modification to the test partition and live inference pipeline.
