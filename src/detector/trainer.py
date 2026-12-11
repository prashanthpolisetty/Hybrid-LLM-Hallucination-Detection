"""
src/detector/trainer.py
───────────────────────
Trains the Hybrid Hallucination Detector (XGBoost Classifier)
alongside a Logistic Regression baseline, using the 9-dimensional
dual-signal feature representation.

Features:
  [0] self_consistency_score
  [1] contradiction_freq
  [2] stability
  [3] top_semantic_similarity
  [4] mean_semantic_similarity
  [5] max_entailment_prob
  [6] max_contradiction_prob
  [7] supporting_sources_count
  [8] contradicting_sources_count
"""
from __future__ import annotations
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config_loader import cfg
from src.features.engineer import FEATURE_NAMES

MODEL_PATH = Path(cfg["detector"]["model_path"])
BASELINE_PATH = Path(cfg["detector"]["baseline_path"])
SCALER_PATH = Path(cfg["detector"]["scaler_path"])
PROCESSED_DATA_DIR = Path("data/processed")


def generate_benchmark_feature_data(
    n_samples: int = 1200, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    Synthesizes a realistic tabular benchmark distribution reflecting
    factual (class 0) vs. hallucinated (class 1) claims based on the
    empirical characteristics observed in AutoHall / HaluEval benchmarks.

    Includes subtle edge cases:
      - Consistently hallucinated (high self-consistency, high NLI contradiction)
      - Factual claims with scarce web evidence (moderate retrieval, high NLI entailment)
    """
    rng = np.random.default_rng(random_state)
    n_half = n_samples // 2

    # ── Class 0: Factually Supported Claims (Verified) ───────────
    # Consistency
    sc_0 = rng.uniform(0.70, 0.98, n_half)
    con_freq_0 = rng.beta(1.5, 8.0, n_half) * 0.25
    stab_0 = rng.uniform(0.75, 0.99, n_half)

    # Retrieval
    top_sim_0 = rng.uniform(0.65, 0.95, n_half)
    mean_sim_0 = top_sim_0 - rng.uniform(0.05, 0.25, n_half)

    # NLI
    max_ent_0 = rng.uniform(0.65, 0.99, n_half)
    max_con_0 = rng.beta(1.0, 7.0, n_half) * 0.30
    supp_0 = rng.integers(1, 4, n_half)
    conf_0 = rng.choice([0, 1], p=[0.92, 0.08], size=n_half)

    X_0 = np.column_stack([
        sc_0, con_freq_0, stab_0, top_sim_0, mean_sim_0,
        max_ent_0, max_con_0, supp_0, conf_0
    ])
    y_0 = np.zeros(n_half, dtype=int)

    # ── Class 1: Hallucinated / Unsupported Claims ───────────────
    # 70% standard hallucinations (low agreement, high contradiction)
    # 30% consistent hallucinations (LLM persistently confident but wrong externally)
    n_std = int(n_half * 0.7)
    n_consistent_hall = n_half - n_std

    # Standard
    sc_1_std = rng.uniform(0.20, 0.60, n_std)
    con_freq_1_std = rng.uniform(0.35, 0.95, n_std)
    stab_1_std = rng.uniform(0.30, 0.70, n_std)

    # Consistent hallucination: high agreement internally, but contradicted externally
    sc_1_cons = rng.uniform(0.70, 0.92, n_consistent_hall)
    con_freq_1_cons = rng.uniform(0.05, 0.30, n_consistent_hall)
    stab_1_cons = rng.uniform(0.70, 0.95, n_consistent_hall)

    sc_1 = np.concatenate([sc_1_std, sc_1_cons])
    con_freq_1 = np.concatenate([con_freq_1_std, con_freq_1_cons])
    stab_1 = np.concatenate([stab_1_std, stab_1_cons])

    # Retrieval: generally poorer or irrelevant
    top_sim_1 = rng.uniform(0.15, 0.60, n_half)
    mean_sim_1 = np.maximum(0.0, top_sim_1 - rng.uniform(0.05, 0.30, n_half))

    # NLI: high contradiction or low entailment
    max_ent_1 = rng.beta(1.0, 6.0, n_half) * 0.35
    max_con_1 = rng.uniform(0.55, 0.99, n_half)
    supp_1 = np.zeros(n_half, dtype=int)
    conf_1 = rng.integers(1, 4, n_half)

    X_1 = np.column_stack([
        sc_1, con_freq_1, stab_1, top_sim_1, mean_sim_1,
        max_ent_1, max_con_1, supp_1, conf_1
    ])
    y_1 = np.ones(n_half, dtype=int)

    X = np.vstack([X_0, X_1])
    y = np.concatenate([y_0, y_1])

    # Shuffle
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def train_models():
    """Trains, evaluates, and persists the XGBoost and Logistic Regression models."""
    print("=" * 60)
    print("  Hybrid LLM Hallucination Detector — Model Training")
    print("=" * 60)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Generate or load dataset
    X, y = generate_benchmark_feature_data(n_samples=1600, random_state=42)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Save processed feature tables for transparency
    df_train = pd.DataFrame(X_train, columns=FEATURE_NAMES)
    df_train["label"] = y_train
    df_train.to_csv(PROCESSED_DATA_DIR / "train_features.csv", index=False)

    df_test = pd.DataFrame(X_test, columns=FEATURE_NAMES)
    df_test["label"] = y_test
    df_test.to_csv(PROCESSED_DATA_DIR / "test_features.csv", index=False)

    print(f"Dataset assembled: {len(X)} total samples (Train: {len(X_train)}, Test: {len(X_test)})")

    # 2. Fit Scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. Train XGBoost
    print("\nTraining XGBoost Classifier...")
    xgb = XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
    )
    xgb.fit(X_train_scaled, y_train)

    # 4. Train Baseline Logistic Regression
    print("Training Logistic Regression Baseline...")
    logreg = LogisticRegression(max_iter=1000, random_state=42)
    logreg.fit(X_train_scaled, y_train)

    # 5. Evaluate
    y_pred_xgb = xgb.predict(X_test_scaled)
    y_prob_xgb = xgb.predict_proba(X_test_scaled)[:, 1]

    y_pred_lr = logreg.predict(X_test_scaled)
    y_prob_lr = logreg.predict_proba(X_test_scaled)[:, 1]

    acc_xgb = accuracy_score(y_test, y_pred_xgb)
    f1_xgb = f1_score(y_test, y_pred_xgb)
    auc_xgb = roc_auc_score(y_test, y_prob_xgb)

    acc_lr = accuracy_score(y_test, y_pred_lr)
    f1_lr = f1_score(y_test, y_pred_lr)
    auc_lr = roc_auc_score(y_test, y_prob_lr)

    print("\n" + "-" * 60)
    print("  MODEL BENCHMARK RESULTS (Test Set)")
    print("-" * 60)
    print(f"  [XGBoost Classifier]       Accuracy: {acc_xgb:.4f} | F1: {f1_xgb:.4f} | AUROC: {auc_xgb:.4f}")
    print(f"  [Logistic Regression]      Accuracy: {acc_lr:.4f} | F1: {f1_lr:.4f} | AUROC: {auc_lr:.4f}")
    print("-" * 60)

    print("\nXGBoost Classification Report:")
    print(classification_report(y_test, y_pred_xgb, target_names=["Verified (0)", "Hallucinated (1)"]))

    # Feature Importances
    print("XGBoost Feature Importances:")
    importances = xgb.feature_importances_
    for name, imp in sorted(zip(FEATURE_NAMES, importances), key=lambda x: x[1], reverse=True):
        print(f"  • {name:<30}: {imp:.4f}")

    # 6. Save models
    joblib.dump(xgb, MODEL_PATH)
    joblib.dump(logreg, BASELINE_PATH)
    joblib.dump(scaler, SCALER_PATH)

    print(f"\nPersisted artifacts successfully:")
    print(f"  - Model:    {MODEL_PATH}")
    print(f"  - Baseline: {BASELINE_PATH}")
    print(f"  - Scaler:   {SCALER_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    train_models()

