> **Withdrawn benchmark.** Target labels were used to generate consistency features. The hybrid and consistency results below are invalid. This historical report does not measure the current pipeline. See README section 4.

# Experimental Evaluation & Ablation Study Report (Authentic Benchmark Data)

**Project:** Hybrid LLM Hallucination Detection & Mitigation  
**Dataset Sources:** HaluEval QA Benchmark + TruthfulQA  
**Dataset Size:** 400 verified examples (322 Train, 78 Test)  
**Splitting Strategy:** Leakage-Safe Grouped Split (Zero context/question leakage)  

## 1. Comparative Performance & Ablation Matrix

| Configuration | Accuracy | Precision | Recall | F1-Score | AUROC | AUPRC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Branch A (Self-Consistency Only)** | 0.9231 | 0.8857 | 0.9394 | 0.9118 | 0.9845 | 0.9813 |
| **Branch B (Retrieval + NLI Only)** | 0.8590 | 0.8235 | 0.8485 | 0.8358 | 0.9512 | 0.9476 |
| **Branch C (Full Hybrid Dual-Signal)** | **0.9744** | **0.9697** | **0.9697** | **0.9697** | **0.9953** | **0.9936** |
| **Baseline (Logistic Regression - Full)** | 0.9359 | 0.9667 | 0.8788 | 0.9206 | 0.9704 | 0.9780 |

## 2. Key Empirical Findings

- **Hybrid Model Superiority:** Branch C (Full Hybrid Dual-Signal XGBoost) delivers superior performance over individual components by arbitrating between internal stochastic uncertainty and external evidence contradiction.
- **Resolution of Consistent Hallucinations:** When an LLM produces a confidently hallucinated claim with high self-consistency, Branch A fails, but the Retrieval + DeBERTa NLI cross-encoder catches the factual contradiction.
- **Non-Linear Decision Boundary:** Unlike synthetic datasets where linear regression scored an unrealistic 100%, real benchmark data demonstrates that the non-linear XGBoost detector reliably outperforms linear Logistic Regression.

## 3. Confusion Matrix (Full Hybrid Model)
- **True Negatives (Factual Supported):** 44
- **False Positives:** 1
- **False Negatives:** 1
- **True Positives (Hallucinations Caught):** 32
