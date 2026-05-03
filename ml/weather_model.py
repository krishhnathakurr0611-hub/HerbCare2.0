# ============================================================
# ml/weather_model.py — Random Forest Weather Stress Predictor
# Predicts plant stress level from 7-day weather statistics
# ============================================================

import os
import numpy as np
import pandas as pd
import joblib
from typing import Dict, Any, Optional, List

from utils.logger import logger
from config import settings

# Target stress labels
STRESS_LABELS = {0: "Low", 1: "Medium", 2: "High"}
STRESS_LABEL_TO_INT = {v: k for k, v in STRESS_LABELS.items()}

# Feature order must match training
FEATURE_NAMES = [
    "temp_avg",
    "temp_max",
    "humidity_avg",
    "rainfall_sum",
    "wind_speed_avg",
]

_rf_model = None  # Cached model instance


def load_model(model_path: Optional[str] = None):
    """
    Load the Random Forest model from disk.
    If not found, returns a fallback rule-based predictor.
    """
    global _rf_model
    if _rf_model is not None:
        return _rf_model

    path = model_path or settings.weather_model_path
    if os.path.exists(path):
        logger.info(f"Loading RF weather model from {path}")
        _rf_model = joblib.load(path)
        logger.info("RF weather model loaded.")
    else:
        logger.warning(
            f"RF model not found at {path}. "
            "Using rule-based fallback. Run ml/train_weather_model.py to train."
        )
        _rf_model = None  # Signals to use rule-based logic

    return _rf_model


def predict_stress(features: Dict[str, float]) -> Dict[str, Any]:
    """
    Predict plant stress level from weather statistics.

    Args:
        features: dict with keys matching FEATURE_NAMES

    Returns:
        {
            stress_level: str ("Low" / "Medium" / "High"),
            risk_score: float (0–100),
            probabilities: {Low: %, Medium: %, High: %},
            explanation: str,
            features_used: dict
        }
    """
    model = load_model()

    # Build feature vector in correct order
    feature_vector = np.array(
        [[features.get(f, 0.0) for f in FEATURE_NAMES]], dtype=np.float32
    )

    if model is not None:
        # --- ML-based prediction ---
        pred_class = int(model.predict(feature_vector)[0])
        proba = model.predict_proba(feature_vector)[0]
        stress_level = STRESS_LABELS[pred_class]
        # Risk score: weighted average of class probabilities
        risk_score = round(float(proba[1]) * 50 + float(proba[2]) * 100, 1)
        probabilities = {
            "Low": round(float(proba[0]) * 100, 1),
            "Medium": round(float(proba[1]) * 100, 1),
            "High": round(float(proba[2]) * 100, 1),
        }
    else:
        # --- Rule-based fallback ---
        from utils.helpers import calculate_risk_score, classify_risk_level
        risk_score = calculate_risk_score(
            temp_avg=features.get("temp_avg", 25),
            humidity_avg=features.get("humidity_avg", 60),
            rainfall_sum=features.get("rainfall_sum", 10),
            wind_speed_avg=features.get("wind_speed_avg", 3),
        )
        stress_level = classify_risk_level(risk_score)
        level_int = STRESS_LABEL_TO_INT[stress_level]
        # Assign approximate probabilities
        if level_int == 0:
            probabilities = {"Low": 80.0, "Medium": 15.0, "High": 5.0}
        elif level_int == 1:
            probabilities = {"Low": 20.0, "Medium": 60.0, "High": 20.0}
        else:
            probabilities = {"Low": 5.0, "Medium": 20.0, "High": 75.0}

    explanation = _generate_explanation(features, stress_level)

    logger.info(f"Stress prediction: {stress_level} | risk_score={risk_score}")

    return {
        "stress_level": stress_level,
        "risk_score": risk_score,
        "probabilities": probabilities,
        "explanation": explanation,
        "features_used": features,
    }


def _generate_explanation(features: Dict[str, float], stress_level: str) -> str:
    """
    Generate a human-readable explanation of why this stress level was predicted.
    This provides Explainable AI (XAI) output for the advisory engine.
    """
    reasons = []
    temp = features.get("temp_avg", 25)
    humidity = features.get("humidity_avg", 60)
    rainfall = features.get("rainfall_sum", 10)
    wind = features.get("wind_speed_avg", 3)

    # Temperature factors
    if temp > 38:
        reasons.append(f"extreme heat ({temp:.1f}°C, above 38°C threshold)")
    elif temp > 33:
        reasons.append(f"high temperature ({temp:.1f}°C)")
    elif temp < 5:
        reasons.append(f"frost risk ({temp:.1f}°C, below 5°C)")
    elif temp < 10:
        reasons.append(f"low temperature ({temp:.1f}°C)")

    # Humidity factors
    if humidity < 30:
        reasons.append(f"very low humidity ({humidity:.1f}%, drought stress risk)")
    elif humidity > 85:
        reasons.append(f"very high humidity ({humidity:.1f}%, fungal disease risk)")

    # Rainfall factors
    if rainfall > 80:
        reasons.append(f"heavy rainfall ({rainfall:.1f}mm, waterlogging risk)")
    elif rainfall < 5:
        reasons.append(f"very low rainfall ({rainfall:.1f}mm, irrigation needed)")

    # Wind factors
    if wind > 10:
        reasons.append(f"high wind speed ({wind:.1f} m/s, mechanical damage risk)")

    if not reasons:
        return "Conditions are within normal parameters for most plant species."

    prefix = {
        "Low": "Mild concern due to",
        "Medium": "Moderate stress risk due to",
        "High": "High stress risk due to",
    }[stress_level]

    return f"{prefix}: {'; '.join(reasons)}."
