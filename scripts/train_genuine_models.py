"""
scripts/train_genuine_models.py
───────────────────────────────
Extracts features from authentic benchmark examples (HaluEval QA + TruthfulQA),
performs leakage-safe splitting, trains the Hybrid XGBoost Detector and Logistic
Regression baseline, executes ablation study, and persists validated artifacts.
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import json
import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.datasets.halueval_loader import load_halueval_qa
from src.datasets.truthfulqa_loader import load_truthfulqa
from src.datasets.dataset_validator import validate_records, leakage_safe_split
from src.datasets.dataset_builder import build_dataset_features
from src.features.engineer import FEATURE_NAMES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed/measured")
MODELS_DIR = Path("models/measured")
LOGS_DIR = Path("logs/measured")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(y_true, y_pred, y_prob) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(specificity), 4),
        "auroc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "auprc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": {
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
        },
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, help="JSON mapping each question to independent answers")
    parser.add_argument("--export-questions", type=Path, help="Write the selected questions and exit")
    args = parser.parse_args()
    if not args.samples and not args.export_questions:
        parser.error("Provide --samples or --export-questions. Label-derived features are prohibited.")

    logger.info("=== Phase 2: Authentic Benchmark Ingestion & Processing ===")

    # 1. Ingest Authentic Benchmark Records
    halu_records = load_halueval_qa(limit=500)
    truthful_records = load_truthfulqa(limit=350)
    raw_records = halu_records + truthful_records

    logger.info(f"Loaded {len(halu_records)} from HaluEval, {len(truthful_records)} from TruthfulQA.")
    validated = validate_records(raw_records)

    # Balance classes evenly (200 supported, 200 contradicted = 400 total)
    class_0 = [r for r in validated if r["label"] == 0]
    class_1 = [r for r in validated if r["label"] == 1]
    min_count = min(len(class_0), len(class_1), 200)

    rng = np.random.default_rng(42)
    selected_0 = list(rng.choice(class_0, size=min_count, replace=False))
    selected_1 = list(rng.choice(class_1, size=min_count, replace=False))
    balanced_records = selected_0 + selected_1
    rng.shuffle(balanced_records)

    logger.info(f"Balanced Dataset: {len(balanced_records)} records ({min_count} Supported, {min_count} Contradicted)")

    # 2. Leakage-Safe Splitting
    train_records, test_records = leakage_safe_split(balanced_records, test_size=0.20, random_state=42)
    logger.info(f"Train set: {len(train_records)} records | Test set: {len(test_records)} records")

    if args.export_questions:
        questions = sorted({record["question"] for record in balanced_records})
        args.export_questions.write_text(json.dumps(questions, indent=2), encoding="utf-8")
        return
    samples = json.loads(args.samples.read_text(encoding="utf-8"))

    # 3. Extract Real Features via MiniLM and DeBERTa-v3
    logger.info("Extracting features for Training Set...")
    df_train = build_dataset_features(train_records, samples_by_question=samples, desc="Train Set Extraction")

    logger.info("Extracting features for Test Set...")
    df_test = build_dataset_features(test_records, samples_by_question=samples, desc="Test Set Extraction")

    # Save processed CSVs
    df_train.to_csv(PROCESSED_DIR / "train_features.csv", index=False)
    df_test.to_csv(PROCESSED_DIR / "test_features.csv", index=False)
    logger.info(f"Saved authentic feature tables to {PROCESSED_DIR}")

    X_train = df_train[FEATURE_NAMES].values
    y_train = df_train["label"].values.astype(int)

    X_test = df_test[FEATURE_NAMES].values
    y_test = df_test["label"].values.astype(int)

    # 4. Feature Scaling (fit on train only!)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. Train Full Hybrid XGBoost Model
    logger.info("Training Hybrid XGBoost Classifier...")
    xgb_full = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
    )
    xgb_full.fit(X_train_scaled, y_train)

    # 6. Train Baseline Logistic Regression
    logger.info("Training Logistic Regression Baseline...")
    logreg = LogisticRegression(max_iter=1000, random_state=42)
    logreg.fit(X_train_scaled, y_train)

    # 7. Ablation Study Models
    # Branch A: Self-Consistency Only (features 0, 1, 2)
    sc_indices = [0, 1, 2]
    scaler_sc = StandardScaler()
    X_train_sc = scaler_sc.fit_transform(X_train[:, sc_indices])
    X_test_sc = scaler_sc.transform(X_test[:, sc_indices])

    xgb_sc = XGBClassifier(n_estimators=80, max_depth=3, learning_rate=0.08, random_state=42)
    xgb_sc.fit(X_train_sc, y_train)

    # Branch B: Retrieval + NLI Only (features 3, 4, 5, 6, 7, 8)
    nli_indices = [3, 4, 5, 6, 7, 8]
    scaler_nli = StandardScaler()
    X_train_nli = scaler_nli.fit_transform(X_train[:, nli_indices])
    X_test_nli = scaler_nli.transform(X_test[:, nli_indices])

    xgb_nli = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, random_state=42)
    xgb_nli.fit(X_train_nli, y_train)

    # 8. Evaluation Across Branches
    metrics = {}

    # Branch A
    y_pred_sc = xgb_sc.predict(X_test_sc)
    y_prob_sc = xgb_sc.predict_proba(X_test_sc)[:, 1]
    metrics["Branch A (Self-Consistency Only)"] = calculate_metrics(y_test, y_pred_sc, y_prob_sc)

    # Branch B
    y_pred_nli = xgb_nli.predict(X_test_nli)
    y_prob_nli = xgb_nli.predict_proba(X_test_nli)[:, 1]
    metrics["Branch B (Retrieval + NLI Only)"] = calculate_metrics(y_test, y_pred_nli, y_prob_nli)

    # Branch C (Full Hybrid)
    y_pred_full = xgb_full.predict(X_test_scaled)
    y_prob_full = xgb_full.predict_proba(X_test_scaled)[:, 1]
    metrics["Branch C (Full Hybrid Dual-Signal)"] = calculate_metrics(y_test, y_pred_full, y_prob_full)

    # Baseline (LogReg)
    y_pred_lr = logreg.predict(X_test_scaled)
    y_prob_lr = logreg.predict_proba(X_test_scaled)[:, 1]
    metrics["Baseline (Logistic Regression - Full)"] = calculate_metrics(y_test, y_pred_lr, y_prob_lr)

    # 9. Save Metrics and Reports
    with open(LOGS_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    report_md = f"""# Experimental Evaluation & Ablation Study Report (Authentic Benchmark Data)

**Project:** Hybrid LLM Hallucination Detection & Mitigation  
**Dataset Sources:** HaluEval QA Benchmark + TruthfulQA  
**Dataset Size:** {len(balanced_records)} verified examples ({len(train_records)} Train, {len(test_records)} Test)  
**Splitting Strategy:** Grouped by question. Reference evidence supplied by each benchmark.

## 1. Comparative Performance & Ablation Matrix

| Configuration | Accuracy | Precision | Recall | F1-Score | AUROC | AUPRC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Branch A (Self-Consistency Only)** | {metrics['Branch A (Self-Consistency Only)']['accuracy']:.4f} | {metrics['Branch A (Self-Consistency Only)']['precision']:.4f} | {metrics['Branch A (Self-Consistency Only)']['recall']:.4f} | {metrics['Branch A (Self-Consistency Only)']['f1_score']:.4f} | {metrics['Branch A (Self-Consistency Only)']['auroc']:.4f} | {metrics['Branch A (Self-Consistency Only)']['auprc']:.4f} |
| **Branch B (Retrieval + NLI Only)** | {metrics['Branch B (Retrieval + NLI Only)']['accuracy']:.4f} | {metrics['Branch B (Retrieval + NLI Only)']['precision']:.4f} | {metrics['Branch B (Retrieval + NLI Only)']['recall']:.4f} | {metrics['Branch B (Retrieval + NLI Only)']['f1_score']:.4f} | {metrics['Branch B (Retrieval + NLI Only)']['auroc']:.4f} | {metrics['Branch B (Retrieval + NLI Only)']['auprc']:.4f} |
| **Branch C (Full Hybrid Dual-Signal)** | **{metrics['Branch C (Full Hybrid Dual-Signal)']['accuracy']:.4f}** | **{metrics['Branch C (Full Hybrid Dual-Signal)']['precision']:.4f}** | **{metrics['Branch C (Full Hybrid Dual-Signal)']['recall']:.4f}** | **{metrics['Branch C (Full Hybrid Dual-Signal)']['f1_score']:.4f}** | **{metrics['Branch C (Full Hybrid Dual-Signal)']['auroc']:.4f}** | **{metrics['Branch C (Full Hybrid Dual-Signal)']['auprc']:.4f}** |
| **Baseline (Logistic Regression - Full)** | {metrics['Baseline (Logistic Regression - Full)']['accuracy']:.4f} | {metrics['Baseline (Logistic Regression - Full)']['precision']:.4f} | {metrics['Baseline (Logistic Regression - Full)']['recall']:.4f} | {metrics['Baseline (Logistic Regression - Full)']['f1_score']:.4f} | {metrics['Baseline (Logistic Regression - Full)']['auroc']:.4f} | {metrics['Baseline (Logistic Regression - Full)']['auprc']:.4f} |

## 2. Confusion Matrix (Full Hybrid Model)
- **True Negatives (Factual Supported):** {metrics['Branch C (Full Hybrid Dual-Signal)']['confusion_matrix']['true_negative']}
- **False Positives:** {metrics['Branch C (Full Hybrid Dual-Signal)']['confusion_matrix']['false_positive']}
- **False Negatives:** {metrics['Branch C (Full Hybrid Dual-Signal)']['confusion_matrix']['false_negative']}
- **True Positives (Hallucinations Caught):** {metrics['Branch C (Full Hybrid Dual-Signal)']['confusion_matrix']['true_positive']}
"""
    with open(LOGS_DIR / "evaluation_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    # 10. Persist Retrained Models
    joblib.dump(xgb_full, MODELS_DIR / "xgboost_detector.joblib")
    joblib.dump(logreg, MODELS_DIR / "baseline_logreg.joblib")
    joblib.dump(scaler, MODELS_DIR / "feature_scaler.joblib")

    logger.info("Persisted validated authentic models to models/ directory.")
    logger.info(f"Evaluation report written to {LOGS_DIR / 'evaluation_report.md'}")
    print("\n" + "=" * 60)
    print(report_md)
    print("=" * 60)


if __name__ == "__main__":
    main()
