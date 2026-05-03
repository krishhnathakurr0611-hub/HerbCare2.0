# ============================================================
# ml/lstm_model.py — LSTM Time-Series Stress Predictor
# Predicts plant stress from sequential 7-day weather data
# ============================================================

import os
import numpy as np
from typing import List, Dict, Any, Optional

from utils.logger import logger
from config import settings

_lstm_model = None


def _get_tf():
    import tensorflow as tf
    return tf


def build_lstm_model(
    sequence_length: int = 7,
    n_features: int = 5,
    n_classes: int = 3,
):
    """
    Build LSTM model for sequential weather stress prediction.

    Architecture:
      Input: (7, 5) — 7 days × 5 weather features
      LSTM(64, return_sequences=True) → Dropout(0.3)
      LSTM(32) → Dropout(0.3)
      Dense(32, ReLU) → Dense(3, Softmax)

    Args:
        sequence_length: Number of time steps (7 for 7-day forecast)
        n_features: Number of weather features per day
        n_classes: Number of stress classes (Low/Medium/High = 3)
    """
    tf = _get_tf()

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(sequence_length, n_features)),
        tf.keras.layers.LSTM(64, return_sequences=True),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.LSTM(32, return_sequences=False),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ], name="PlantStressLSTM")

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_lstm_model(model_path: Optional[str] = None):
    """Load the saved LSTM model from disk."""
    global _lstm_model
    if _lstm_model is not None:
        return _lstm_model

    path = model_path or os.path.join(settings.model_dir, "lstm_stress.h5")
    if os.path.exists(path):
        tf = _get_tf()
        _lstm_model = tf.keras.models.load_model(path)
        logger.info(f"LSTM model loaded from {path}")
    else:
        logger.warning("LSTM model not found, using built architecture (no weights).")
        _lstm_model = build_lstm_model()

    return _lstm_model


def prepare_sequence(forecast_days: List[Dict[str, float]]) -> np.ndarray:
    """
    Convert list of daily forecast dicts to LSTM input tensor.

    Feature order: [temp_avg, temp_max, humidity, rainfall, wind_speed]

    Args:
        forecast_days: List of forecast day dicts (at most 7 days used)

    Returns:
        np.ndarray of shape (1, 7, 5)
    """
    feature_keys = ["temp_avg", "temp_max", "humidity", "rainfall", "wind_speed"]
    days_to_use = forecast_days[:7]

    # Pad if fewer than 7 days
    while len(days_to_use) < 7:
        days_to_use.append({k: 0.0 for k in feature_keys})

    sequence = []
    for day in days_to_use:
        row = [float(day.get(k, 0.0)) for k in feature_keys]
        sequence.append(row)

    return np.array([sequence], dtype=np.float32)  # Shape: (1, 7, 5)


def predict_stress_sequence(forecast_days: List[Dict[str, float]]) -> Dict[str, Any]:
    """
    Predict stress from a 7-day forecast sequence using LSTM.

    Returns:
        {
            stress_level: str,
            risk_score: float,
            probabilities: dict,
            day_by_day_risk: list of floats (one per day)
        }
    """
    STRESS_LABELS = {0: "Low", 1: "Medium", 2: "High"}
    model = load_lstm_model()

    sequence = prepare_sequence(forecast_days)
    proba = model.predict(sequence, verbose=0)[0]

    pred_class = int(np.argmax(proba))
    stress_level = STRESS_LABELS[pred_class]
    risk_score = round(float(proba[1]) * 50 + float(proba[2]) * 100, 1)

    # Day-by-day simplified risk scores using rule-based helpers
    from utils.helpers import calculate_risk_score
    day_by_day_risk = []
    for day in forecast_days[:7]:
        day_risk = calculate_risk_score(
            temp_avg=day.get("temp_avg", 25),
            humidity_avg=day.get("humidity", 60),
            rainfall_sum=day.get("rainfall", 5),
            wind_speed_avg=day.get("wind_speed", 3),
        )
        day_by_day_risk.append(day_risk)

    return {
        "stress_level": stress_level,
        "risk_score": risk_score,
        "probabilities": {
            "Low": round(float(proba[0]) * 100, 1),
            "Medium": round(float(proba[1]) * 100, 1),
            "High": round(float(proba[2]) * 100, 1),
        },
        "day_by_day_risk": day_by_day_risk,
        "model_used": "LSTM",
    }
