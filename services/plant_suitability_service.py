# ============================================================
# services/plant_suitability_service.py — Plant Recommendation
# Recommends top plants based on the 7-day weather forecast
# ============================================================

from typing import Dict, Any, List
from utils.logger import logger
from config import PLANT_SUITABILITY_DB


class PlantSuitabilityService:
    """
    Recommends suitable plants based on forecasted weather conditions.
    Computes a compatibility score (0–100%) for each plant in the DB.
    """

    def recommend_plants(
        self, forecast_stats: Dict[str, float], top_n: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Score each plant against the forecast and return top N recommendations.

        Scoring algorithm:
        - 3 sub-scores are computed: temperature, humidity, rainfall compatibility
        - Each is in [0, 1] — 1.0 = perfectly within ideal range
        - Final score = weighted average (temp 40%, humidity 35%, rainfall 25%)
        - Score is then mapped to a 0–100 suitability percentage

        Args:
            forecast_stats: Output of extract_forecast_stats() — includes
                            temp_avg, humidity_avg, rainfall_sum
            top_n: Number of plants to return (default 3)

        Returns:
            List of dicts: [{name, suitability_pct, score, description, conditions, reasons}]
        """
        temp_avg = forecast_stats.get("temp_avg", 25.0)
        humidity_avg = forecast_stats.get("humidity_avg", 60.0)
        # rainfall_sum is mm over 7 days; annualize to mm/year for comparison
        rainfall_sum = forecast_stats.get("rainfall_sum", 10.0)
        rainfall_annual_est = rainfall_sum * 52   # Rough weekly → annual estimate

        results = []
        for plant_name, conditions in PLANT_SUITABILITY_DB.items():
            temp_score = self._range_score(
                temp_avg,
                conditions["temp_min"],
                conditions["temp_max"]
            )
            humidity_score = self._range_score(
                humidity_avg,
                conditions["humidity_min"],
                conditions["humidity_max"]
            )
            rainfall_score = self._range_score(
                rainfall_annual_est,
                conditions["rainfall_min"],
                conditions["rainfall_max"]
            )

            # Weighted composite score
            composite = (
                temp_score * 0.40 +
                humidity_score * 0.35 +
                rainfall_score * 0.25
            )
            suitability_pct = round(composite * 100, 1)

            # Human-readable reasons for this score
            reasons = self._explain_score(
                plant_name, temp_avg, humidity_avg, rainfall_annual_est,
                temp_score, humidity_score, rainfall_score, conditions
            )

            results.append({
                "name": plant_name,
                "suitability_pct": suitability_pct,
                "score": round(composite, 4),
                "description": conditions["description"],
                "ideal_conditions": {
                    "temp_range": f"{conditions['temp_min']}–{conditions['temp_max']}°C",
                    "humidity_range": f"{conditions['humidity_min']}–{conditions['humidity_max']}%",
                    "rainfall_range": f"{conditions['rainfall_min']}–{conditions['rainfall_max']} mm/yr",
                },
                "current_conditions": {
                    "temp_avg": temp_avg,
                    "humidity_avg": humidity_avg,
                    "rainfall_annual_est": round(rainfall_annual_est, 0),
                },
                "sub_scores": {
                    "temperature": round(temp_score * 100, 1),
                    "humidity": round(humidity_score * 100, 1),
                    "rainfall": round(rainfall_score * 100, 1),
                },
                "reasons": reasons,
                "suitability_label": self._label(suitability_pct),
            })

        # Sort by suitability descending
        results.sort(key=lambda x: x["score"], reverse=True)
        top = results[:top_n]
        logger.info(
            f"Plant suitability computed. Top: {[r['name'] for r in top]}"
        )
        return top

    def _range_score(self, value: float, low: float, high: float) -> float:
        """
        Compute how well a value fits within [low, high].

        - Perfectly within range → 1.0
        - At boundary → 1.0
        - Outside by up to half the range width → decays to 0
        - Beyond half range width outside → 0.0

        Uses a piecewise linear decay for smooth scoring.
        """
        if low <= value <= high:
            return 1.0

        margin = (high - low) / 2 if high > low else 10.0

        if value < low:
            deficit = low - value
        else:
            deficit = value - high

        score = max(0.0, 1.0 - (deficit / margin))
        return round(score, 4)

    def _explain_score(
        self, name, temp, humidity, rainfall,
        ts, hs, rs, conditions
    ) -> List[str]:
        """Generate human-readable reasons for the suitability score."""
        reasons = []
        if ts >= 0.9:
            reasons.append(f"✅ Temperature ({temp}°C) is ideal for {name}.")
        elif ts < 0.5:
            if temp < conditions["temp_min"]:
                reasons.append(f"❄️ Temperature ({temp}°C) is too cold for {name} (min {conditions['temp_min']}°C).")
            else:
                reasons.append(f"🔥 Temperature ({temp}°C) is too hot for {name} (max {conditions['temp_max']}°C).")

        if hs >= 0.9:
            reasons.append(f"✅ Humidity ({humidity}%) matches {name}'s needs.")
        elif hs < 0.5:
            reasons.append(f"💧 Humidity ({humidity}%) is outside optimal range ({conditions['humidity_min']}–{conditions['humidity_max']}%).")

        if rs >= 0.9:
            reasons.append(f"✅ Estimated rainfall suits {name}.")
        elif rs < 0.5:
            reasons.append(f"🌧️ Rainfall (~{rainfall:.0f} mm/yr) may not meet {name}'s needs.")

        return reasons

    def _label(self, pct: float) -> str:
        """Convert percentage to a qualitative label."""
        if pct >= 80:
            return "Excellent"
        elif pct >= 60:
            return "Good"
        elif pct >= 40:
            return "Fair"
        elif pct >= 20:
            return "Poor"
        return "Not Recommended"


# Singleton
plant_suitability_service = PlantSuitabilityService()
