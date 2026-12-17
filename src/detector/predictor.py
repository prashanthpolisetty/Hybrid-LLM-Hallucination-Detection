"""Conservative evidence gates and optional independently trained hybrid scoring."""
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
    def decision(label, category, explanation, score=None, engine="evidence_gated"):
        return dict(risk_label=label, verification_category=category, explanation=explanation,
                    risk_score=score, model_used=engine)

    if retrieval_status == "retrieval_failed":
        return decision("UNVERIFIED", "verification_failed", "Evidence retrieval failed.")
    if retrieval_status != "retrieved":
        return decision("UNVERIFIED", "insufficient_evidence", "No usable evidence was found.")
    if not np.isfinite(features).all():
        return decision("UNVERIFIED", "missing_signal", "Verification signals are incomplete.")

    ent, con = map(float, features[5:7])
    supported = ent >= cfg["features"]["entailment_threshold"]
    contradicted = con >= cfg["features"]["contradiction_threshold"]
    if supported and contradicted:
        return decision("UNVERIFIED", "conflicting_evidence", "Retrieved passages disagree.")
    if not supported and not contradicted:
        return decision("UNVERIFIED", "neutral", "Evidence neither confirms nor refutes this claim.")

    # Never load the legacy model trained with label-derived consistency features.
    _load_models()
    engine, score = "heuristic", None
    if _model is not None and _scaler is not None:
        try:
            x = _scaler.transform(features.reshape(1, -1))
            score = float(_model.predict_proba(x)[0][1])
            engine = "xgboost"
        except Exception:
            logger.warning("Hybrid prediction unavailable. Using conservative evidence rules.")
    if contradicted:
        return decision("HIGH", "contradicted", "Evidence contradicts this claim.", score, engine)
    if (score is not None and score >= THRESHOLD) or features[1] >= 0.5:
        return decision("UNVERIFIED", "conflicting_signals", "The verification signals disagree.", score, engine)
    return decision("LOW", "supported", "Evidence supports the claim and samples are aligned.", score, engine)
