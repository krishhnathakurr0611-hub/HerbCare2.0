# ============================================================
# utils/helpers.py — Shared Utility Functions
# ============================================================

import base64
import io
from typing import List, Dict, Any
from PIL import Image
import numpy as np


def encode_image_base64(image: Image.Image, fmt: str = "PNG") -> str:
    """
    Convert a PIL Image to a base64-encoded data URI string.
    Used for sending images in API responses without file upload.
    """
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/{fmt.lower()};base64,{b64}"


def decode_base64_image(data_uri: str) -> Image.Image:
    """
    Decode a base64 data URI back to a PIL Image.
    """
    # Strip header if present (e.g. "data:image/png;base64,")
    if "," in data_uri:
        data_uri = data_uri.split(",", 1)[1]
    img_bytes = base64.b64decode(data_uri)
    return Image.open(io.BytesIO(img_bytes))


def calculate_risk_score(
    temp_avg: float,
    humidity_avg: float,
    rainfall_sum: float,
    wind_speed_avg: float,
) -> float:
    """
    Calculate a weather-based plant stress risk score (0–100).

    Scoring logic (rule-based component):
    - Extreme temperatures (>38°C or <5°C) add high risk
    - Very low humidity (<30%) increases risk
    - Very high humidity (>90%) increases disease risk
    - Heavy rainfall (>50mm total over 7 days) raises risk
    - High wind speed (>10 m/s) raises mechanical stress risk
    """
    score = 0.0

    # Temperature risk (max contribution: 40 points)
    if temp_avg > 38:
        score += 40
    elif temp_avg > 33:
        score += 25
    elif temp_avg > 28:
        score += 10
    elif temp_avg < 5:
        score += 35
    elif temp_avg < 10:
        score += 15

    # Humidity risk (max contribution: 25 points)
    if humidity_avg < 20:
        score += 25
    elif humidity_avg < 30:
        score += 15
    elif humidity_avg > 90:
        score += 20
    elif humidity_avg > 80:
        score += 10

    # Rainfall risk (max contribution: 20 points)
    if rainfall_sum > 100:
        score += 20
    elif rainfall_sum > 50:
        score += 10
    elif rainfall_sum < 5:
        score += 8   # Drought risk

    # Wind speed risk (max contribution: 15 points)
    if wind_speed_avg > 15:
        score += 15
    elif wind_speed_avg > 10:
        score += 8
    elif wind_speed_avg > 7:
        score += 3

    return min(round(score, 1), 100.0)  # Cap at 100


def classify_risk_level(risk_score: float) -> str:
    """
    Convert numeric risk score to human-readable stress level.
    Returns: 'Low', 'Medium', or 'High'
    """
    if risk_score >= 70:
        return "High"
    elif risk_score >= 40:
        return "Medium"
    return "Low"


def format_forecast_summary(forecast_days: List[Dict[str, Any]]) -> str:
    """
    Generate a human-readable text summary of the 7-day forecast.
    """
    if not forecast_days:
        return "No forecast data available."

    temps = [d.get("temp_max", 0) for d in forecast_days]
    humidities = [d.get("humidity", 0) for d in forecast_days]
    rainfalls = [d.get("rainfall", 0) for d in forecast_days]

    avg_temp = round(sum(temps) / len(temps), 1)
    avg_humidity = round(sum(humidities) / len(humidities), 1)
    total_rain = round(sum(rainfalls), 1)

    return (
        f"7-day outlook: avg temp {avg_temp}°C, "
        f"avg humidity {avg_humidity}%, "
        f"total rainfall {total_rain}mm."
    )


def extract_forecast_stats(forecast_days: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Extract aggregated statistics from forecast day list.
    Returns dict with temp_avg, temp_max, humidity_avg, rainfall_sum, wind_speed_avg.
    """
    if not forecast_days:
        return {}

    temps = [d.get("temp_avg", d.get("temp_max", 20)) for d in forecast_days]
    humidities = [d.get("humidity", 50) for d in forecast_days]
    rainfalls = [d.get("rainfall", 0) for d in forecast_days]
    winds = [d.get("wind_speed", 0) for d in forecast_days]

    return {
        "temp_avg": round(sum(temps) / len(temps), 2),
        "temp_max": round(max(temps), 2),
        "temp_min": round(min(temps), 2),
        "humidity_avg": round(sum(humidities) / len(humidities), 2),
        "rainfall_sum": round(sum(rainfalls), 2),
        "wind_speed_avg": round(sum(winds) / len(winds), 2),
        "days": len(forecast_days),
    }
