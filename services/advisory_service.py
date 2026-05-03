# ============================================================
# services/advisory_service.py — Smart Advisory Engine
# Hybrid system: rule-based logic + ML stress prediction
# ============================================================

from typing import Dict, Any, List, Optional
from utils.logger import logger
from utils.helpers import calculate_risk_score, classify_risk_level


class AdvisoryService:
    """
    Generates personalized plant care recommendations based on:
    1. CNN disease detection result
    2. 7-day weather forecast
    3. ML stress prediction (Random Forest)

    Output includes: watering advice, fertilizer advice,
    disease prevention, and general recommendations.
    """

    def generate_full_advisory(
        self,
        plant_result: Optional[Dict[str, Any]],
        forecast_result: Optional[Dict[str, Any]],
        stress_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Combine disease detection + weather + stress prediction
        into a comprehensive advisory report.

        Args:
            plant_result: Output from image_service.classify_plant()
            forecast_result: Output from weather_service.get_forecast()
            stress_result: Output from weather_model.predict_stress()

        Returns:
            Full advisory dict with watering, fertilizer, disease,
            general advice, risk level, and alert status.
        """
        # Extract weather stats
        weather_stats = {}
        forecast_days = []
        if forecast_result:
            weather_stats = forecast_result.get("stats", {})
            forecast_days = forecast_result.get("forecast_days", [])
            if not stress_result:
                stress_result = forecast_result.get("stress_prediction", {})

        # Compute or use stress prediction
        if not stress_result and weather_stats:
            from ml import weather_model
            stress_result = weather_model.predict_stress(weather_stats)
        elif not stress_result:
            stress_result = {"stress_level": "Unknown", "risk_score": 0, "explanation": ""}

        risk_score = stress_result.get("risk_score", 0)
        stress_level = stress_result.get("stress_level", "Unknown")
        is_alert = risk_score >= 80

        # Generate category-specific advice
        watering_advice = self._watering_advice(weather_stats, plant_result)
        fertilizer_advice = self._fertilizer_advice(weather_stats, plant_result)
        disease_advice = self._disease_prevention_advice(weather_stats, plant_result)
        general_tips = self._general_tips(weather_stats, stress_level, forecast_days)

        # Disease-specific overrides
        disease_hints = []
        if plant_result:
            disease_hints = plant_result.get("advice_hints", [])

        advisory = {
            "risk_score": risk_score,
            "stress_level": stress_level,
            "is_alert": is_alert,
            "alert_message": (
                f"⚠️ CRITICAL: Risk score {risk_score}/100. "
                "Immediate plant intervention required!"
            ) if is_alert else None,
            "stress_explanation": stress_result.get("explanation", ""),
            "categories": {
                "watering": watering_advice,
                "fertilizer": fertilizer_advice,
                "disease_prevention": disease_advice,
                "general": general_tips,
                "disease_specific": disease_hints,
            },
            "summary": self._generate_summary(
                stress_level, risk_score,
                plant_result.get("disease_name") if plant_result else None,
                plant_result.get("is_healthy") if plant_result else None,
            ),
            "forecast_context": {
                "temp_avg": weather_stats.get("temp_avg"),
                "humidity_avg": weather_stats.get("humidity_avg"),
                "rainfall_sum": weather_stats.get("rainfall_sum"),
                "wind_speed_avg": weather_stats.get("wind_speed_avg"),
            },
        }

        logger.info(
            f"Advisory generated: risk={risk_score}, stress={stress_level}, "
            f"alert={is_alert}"
        )
        return advisory

    # ----------------------------------------------------------------
    # Watering Advice
    # ----------------------------------------------------------------
    def _watering_advice(
        self, stats: Dict, plant_result: Optional[Dict]
    ) -> List[str]:
        advice = []
        temp = stats.get("temp_avg", 25)
        humidity = stats.get("humidity_avg", 60)
        rainfall = stats.get("rainfall_sum", 10)

        if rainfall > 60:
            advice.append(
                "Heavy rainfall expected — reduce or skip irrigation to prevent waterlogging."
            )
            advice.append("Ensure drainage channels are clear.")
        elif rainfall > 30:
            advice.append("Moderate rainfall expected — reduce irrigation by 50%.")
        elif rainfall < 5 and temp > 30:
            advice.append(
                "🌵 Drought + heat conditions: Water deeply every 2 days, "
                "preferably in early morning."
            )
            advice.append("Use mulch to retain soil moisture.")
        elif rainfall < 10:
            advice.append("Low rainfall — irrigate regularly, check soil moisture daily.")

        if humidity < 30:
            advice.append(
                "Very low humidity: Consider misting leaves daily "
                "or using drip irrigation."
            )
        if temp > 38:
            advice.append(
                "Extreme heat: Increase watering frequency. "
                "Water-stressed plants at peak heat (12–4 PM)."
            )

        if not advice:
            advice.append(
                "Water when the top 2–3 cm of soil is dry. "
                "Consistent moisture is key for healthy growth."
            )
        return advice

    # ----------------------------------------------------------------
    # Fertilizer Advice
    # ----------------------------------------------------------------
    def _fertilizer_advice(
        self, stats: Dict, plant_result: Optional[Dict]
    ) -> List[str]:
        advice = []
        temp = stats.get("temp_avg", 25)
        rainfall = stats.get("rainfall_sum", 10)

        if temp > 38:
            advice.append(
                "Avoid heavy fertilization in extreme heat — risk of fertilizer burn. "
                "Pause nitrogen-heavy fertilizers."
            )
        elif temp < 10:
            advice.append(
                "Cold temperatures slow nutrient uptake. "
                "Reduce fertilizer application and use slow-release formulas."
            )
        else:
            advice.append(
                "Apply balanced NPK fertilizer (10-10-10) once every 2 weeks "
                "during the growing season."
            )

        if rainfall > 60:
            advice.append(
                "Heavy rains will leach nutrients — "
                "apply a light liquid fertilizer post-rain."
            )

        if plant_result and not plant_result.get("is_healthy", True):
            advice.append(
                "Diseased plants have reduced nutrient uptake. "
                "Focus on disease treatment before heavy fertilization."
            )
            advice.append("Add potassium (K) to strengthen disease resistance.")

        if not advice:
            advice.append(
                "Fertilize with balanced NPK during active growth. "
                "Test soil pH (6.0–7.0 ideal for most plants)."
            )
        return advice

    # ----------------------------------------------------------------
    # Disease Prevention Advice
    # ----------------------------------------------------------------
    def _disease_prevention_advice(
        self, stats: Dict, plant_result: Optional[Dict]
    ) -> List[str]:
        advice = []
        humidity = stats.get("humidity_avg", 60)
        rainfall = stats.get("rainfall_sum", 10)
        temp = stats.get("temp_avg", 25)

        # High humidity + warm = fungal disease risk
        if humidity > 80 and temp > 20:
            advice.append(
                "🍄 High fungal disease risk: Apply preventative copper fungicide "
                "and ensure good air circulation."
            )
            advice.append(
                "Avoid overhead irrigation. Remove fallen leaves from base of plant."
            )

        if rainfall > 50:
            advice.append(
                "Frequent rain can spread bacterial and fungal diseases. "
                "Inspect plants daily and remove infected material."
            )

        if temp > 35 and humidity < 40:
            advice.append(
                "Hot, dry conditions favor spider mites and powdery mildew. "
                "Apply neem oil spray weekly as prevention."
            )

        if plant_result and not plant_result.get("is_healthy", True):
            disease = plant_result.get("disease_name", "unknown disease")
            advice.append(
                f"Active infection detected ({disease}). "
                "Quarantine affected plants and begin targeted treatment."
            )
            advice.append(
                "Sanitize all tools before and after use to prevent cross-contamination."
            )

        if not advice:
            advice.append(
                "Inspect plants weekly for early signs of disease or pests. "
                "Apply neem oil as a preventative measure monthly."
            )
        return advice

    # ----------------------------------------------------------------
    # General Tips
    # ----------------------------------------------------------------
    def _general_tips(
        self, stats: Dict, stress_level: str, forecast_days: List
    ) -> List[str]:
        tips = []
        temp_max = stats.get("temp_max", 30)
        wind = stats.get("wind_speed_avg", 3)

        if stress_level == "High":
            tips.append(
                "🚨 HIGH STRESS WEEK AHEAD: Monitor plants every 12 hours. "
                "Have emergency irrigation ready."
            )
        elif stress_level == "Medium":
            tips.append(
                "⚠️ Moderate stress expected: Check soil moisture daily and "
                "prune any damaged or diseased growth."
            )
        else:
            tips.append("✅ Favorable conditions this week. Focus on routine maintenance.")

        if temp_max > 38:
            tips.append("Provide temporary shade cloth (30–50% shade) during peak afternoon hours.")

        if wind > 10:
            tips.append(
                "High winds expected: Stake tall plants and tie climbing plants to supports."
            )

        # Check for rain-free windows
        dry_days = sum(1 for d in forecast_days if d.get("rainfall", 0) < 1)
        if len(forecast_days) > 0 and dry_days > 4:
            tips.append(
                f"{dry_days} dry days expected — a good window for pesticide/fungicide application."
            )

        return tips

    def _generate_summary(
        self, stress_level: str, risk_score: float,
        disease_name: Optional[str], is_healthy: Optional[bool]
    ) -> str:
        """Generate a concise one-paragraph summary for the dashboard."""
        plant_status = ""
        if is_healthy is not None:
            if is_healthy:
                plant_status = "The plant appears healthy."
            else:
                plant_status = f"Disease detected: **{disease_name}** — immediate treatment advised."

        stress_msg = {
            "Low": "Weather conditions are favorable for plant growth this week.",
            "Medium": "Moderate weather stress expected — proactive care is recommended.",
            "High": f"CRITICAL: High plant stress risk (score {risk_score}/100). Immediate intervention required.",
            "Unknown": "Weather data unavailable for stress assessment.",
        }.get(stress_level, "")

        return f"{plant_status} {stress_msg}".strip()


# Singleton
advisory_service = AdvisoryService()
