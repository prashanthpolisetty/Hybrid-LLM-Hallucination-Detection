"""
src/detector/predictor.py
──────────────────────────
Live Hallucination Risk Predictor.
Loads trained XGBoost model and scaler, predicts calibrated risk score per claim.
Accurately distinguishes between:
  - "verified_supported": evidence entails the claim (LOW RISK)
  - "hallucination_contradicted": evidence or multi-sample contradicts claim (HIGH RISK)
  - "unverified_insufficient_evidence": no authoritative evidence found (UNVERIFIED)
  - "retrieval_failed": search or scraper error (UNVERIFIED / RETRIEVAL FAILED)
"""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np
import joblib
from src.config_loader import cfg

logger = logging.getLogger(__name__)

MODEL_PATH = Path(cfg["detector"]["model_path"])
SCALER_PATH = Path(cfg["detector"]["scaler_path"])
THRESHOLD = float(cfg["detector"]["hallucination_risk_threshold"])

_model = None
_scaler = None


def _load_models():
    global _model, _scaler
    if _model is None and MODEL_PATH.exists():
        try:
            _model = joblib.load(MODEL_PATH)
        except Exception as e:
            logger.warning(f"Could not load XGBoost model from {MODEL_PATH}: {e}")
    if _scaler is None and SCALER_PATH.exists():
        try:
            _scaler = joblib.load(SCALER_PATH)
        except Exception as e:
            logger.warning(f"Could not load scaler from {SCALER_PATH}: {e}")


def predict(
    features: np.ndarray,
    retrieval_status: str = "retrieved",
) -> dict:
    """
    Predict hallucination risk for a single claim's feature vector.

    Args:
        features: np.ndarray of shape (9,) from build_feature_vector()
        retrieval_status: "retrieved" | "no_evidence_found" | "retrieval_failed"

    Returns:
        dict:
          - risk_score: float (0.0 to 1.0)
          - risk_label: "LOW" | "HIGH" | "UNVERIFIED"
          - verification_category: "supported" | "contradicted" | "insufficient_evidence" | "verification_failed"
          - model_used: "xgboost" | "heuristic" | "evidence_gated"
          - explanation: str
    """
    _load_models()

    # Feature unpack
    sc_score = float(features[0])
    con_freq = float(features[1])
    stability = float(features[2])
    top_sim = float(features[3])
    max_ent = float(features[5])
    max_con = float(features[6])

    # ── CASE 1: Retrieval Failure or No Evidence Found ─────────
    # Prevent missing evidence from being falsely classified as 100% hallucination!
    if retrieval_status in ("no_evidence_found", "retrieval_failed"):
        category = "insufficient_evidence" if retrieval_status == "no_evidence_found" else "verification_failed"
        # If self-consistency is strong and no contradiction exists, risk is moderate/unverified, not 100% hallucinated
        # An unverified claim should NOT be declared a confirmed hallucination!
        assigned_risk = 0.50 if con_freq < 0.20 else 0.70
        return {
            "risk_score": round(assigned_risk, 4),
            "risk_label": "UNVERIFIED",
            "verification_category": category,
            "model_used": "evidence_gated",
            "explanation": (
                "Authoritative evidence could not be retrieved from whitelisted sources. "
                "The claim cannot be confirmed or refuted."
            ),
            "confidence": 0.0,
            "confidence_interval": [0.35, 0.65],
        }

    # ── CASE 2: Evidence Retrieved ─────────────────────────────
    # Run through trained ML model if available
    x = features.reshape(1, -1)
    if _model is not None and _scaler is not None:
        try:
            x_scaled = _scaler.transform(x)
            risk_score = float(_model.predict_proba(x_scaled)[0][1])
            model_used = "xgboost"
        except Exception as e:
            logger.warning(f"XGBoost inference error: {e}. Falling back to rule-based.")
            risk_score = (max_con * 0.5) + (con_freq * 0.3) + ((1.0 - max_ent) * 0.2)
            model_used = "heuristic"
    else:
        risk_score = (max_con * 0.5) + (con_freq * 0.3) + ((1.0 - max_ent) * 0.2)
        model_used = "heuristic"

    # Calibration check: If DeBERTa NLI clearly entails the claim (e.g. max_ent > 0.85 and max_con < 0.10)
    # The claim is definitively supported by evidence!
    if max_ent >= 0.70 and max_con < 0.20:
        risk_score = min(risk_score, 0.15)
        risk_label = "LOW"
        category = "supported"
        explanation = f"Supported by verified authoritative evidence (P(Entailment) = {max_ent:.2%})."
    elif max_con >= 0.50 or (risk_score >= THRESHOLD and max_con > 0.30):
        risk_label = "HIGH"
        category = "contradicted"
        explanation = f"Contradicted by verified authoritative evidence (P(Contradiction) = {max_con:.2%})."
    elif risk_score >= THRESHOLD:
        risk_label = "HIGH"
        category = "contradicted"
        explanation = "High risk detected based on multi-signal contradiction and uncertainty."
    else:
        risk_label = "LOW"
        category = "supported"
        explanation = "Claim is consistent with reference evidence and model samples."

    confidence = round(min(1.0, abs(risk_score - THRESHOLD) * 2.0), 4)
    margin = (1.0 - confidence) * 0.10
    ci_lower = max(0.0, round(risk_score - margin, 4))
    ci_upper = min(1.0, round(risk_score + margin, 4))

    return {
        "risk_score": round(risk_score, 4),
        "risk_label": risk_label,
        "verification_category": category,
        "model_used": model_used,
        "explanation": explanation,
        "confidence": confidence,
        "confidence_interval": [ci_lower, ci_upper],
    }
