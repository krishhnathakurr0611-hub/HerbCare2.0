# ============================================================
# services/weather_service.py — OpenWeatherMap API Client
# Fetches current weather and 7-day forecast data
# ============================================================

from datetime import datetime
from typing import Dict, Any, List, Optional

import httpx
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc

from config import settings
from models.weather import WeatherRecord, AlertRecord
from utils.logger import logger
from utils.helpers import extract_forecast_stats, calculate_risk_score, classify_risk_level
from utils.alert_system import fire_alert, should_alert


class WeatherService:
    """
    Handles all interactions with the OpenWeatherMap API.
    Fetches current weather and 7-day forecasts, persists to DB.
    """

    BASE_URL = settings.openweather_base_url

    async def get_current_weather(
        self, city: str, db: Optional[AsyncSession] = None
    ) -> Dict[str, Any]:
        """
        Fetch current weather for a city from OpenWeatherMap.

        Args:
            city: City name (e.g., "London", "Mumbai")
            db: Optional database session to persist the result

        Returns:
            Structured weather dictionary
        """
        if not settings.openweather_api_key:
            logger.warning("No API key set. Returning mock weather data.")
            return self._mock_weather(city)

        params = {
            "q": city,
            "appid": settings.openweather_api_key,
            "units": "metric",  # Celsius
        }

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{self.BASE_URL}/weather", params=params)
                response.raise_for_status()
                data = response.json()

            return self._parse_current_weather(data, city)

        except httpx.HTTPStatusError as e:
            logger.error(f"Weather API error: {e.response.status_code} for city={city}")
            raise ValueError(f"City '{city}' not found or API error: {e.response.status_code}")
        except httpx.RequestError as e:
            logger.error(f"Network error fetching weather: {e}")
            raise ConnectionError("Unable to reach weather API. Check your internet connection.")

    async def get_forecast(
        self, city: str, db: Optional[AsyncSession] = None
    ) -> Dict[str, Any]:
        """
        Fetch 7-day (5-day/3-hour) weather forecast from OpenWeatherMap.
        Aggregates 3-hour intervals into daily summaries.

        Args:
            city: City name
            db: Optional session to persist data and trigger alerts

        Returns:
            {
                city: str,
                country: str,
                forecast_days: list of daily summaries,
                stats: aggregated stats,
                stress_prediction: from weather_model,
            }
        """
        if not settings.openweather_api_key:
            logger.warning("No API key. Returning mock forecast data.")
            return self._mock_forecast(city)

        params = {
            "q": city,
            "appid": settings.openweather_api_key,
            "units": "metric",
            "cnt": 40,  # Max 5 days × 8 intervals/day
        }

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{self.BASE_URL}/forecast", params=params)
                response.raise_for_status()
                data = response.json()

            parsed = self._parse_forecast(data, city)

            # Compute stress prediction from ML model
            from ml import weather_model
            stats = parsed["stats"]
            stress_result = weather_model.predict_stress(stats)
            parsed["stress_prediction"] = stress_result

            # Persist to database and fire alert if needed
            if db:
                await self._save_weather_record(db, city, data, parsed, stress_result)

            return parsed

        except httpx.HTTPStatusError as e:
            logger.error(f"Forecast API error: {e.response.status_code}")
            raise ValueError(f"City '{city}' not found or API error: {e.response.status_code}")
        except httpx.RequestError as e:
            logger.error(f"Network error: {e}")
            raise ConnectionError("Unable to reach weather API.")

    def _parse_current_weather(self, data: dict, city: str) -> Dict[str, Any]:
        """Extract structured fields from OpenWeatherMap /weather JSON."""
        main = data.get("main", {})
        wind = data.get("wind", {})
        rain = data.get("rain", {})
        weather_list = data.get("weather", [{}])
        sys_info = data.get("sys", {})

        return {
            "city": data.get("name", city),
            "country": sys_info.get("country", ""),
            "latitude": data.get("coord", {}).get("lat"),
            "longitude": data.get("coord", {}).get("lon"),
            "temperature": main.get("temp"),
            "feels_like": main.get("feels_like"),
            "temp_min": main.get("temp_min"),
            "temp_max": main.get("temp_max"),
            "humidity": main.get("humidity"),
            "rainfall": rain.get("1h", 0),
            "wind_speed": wind.get("speed"),
            "weather_description": weather_list[0].get("description", ""),
            "weather_icon": weather_list[0].get("icon", ""),
            "sunrise": datetime.fromtimestamp(sys_info.get("sunrise", 0)).isoformat(),
            "sunset": datetime.fromtimestamp(sys_info.get("sunset", 0)).isoformat(),
            "fetched_at": datetime.utcnow().isoformat(),
        }

    def _parse_forecast(self, data: dict, city: str) -> Dict[str, Any]:
        """
        Parse the 5-day/3-hour forecast into daily aggregated summaries.
        Groups intervals by date and computes min/max/avg per day.
        """
        city_info = data.get("city", {})
        items = data.get("list", [])

        # Group by date
        daily: Dict[str, List] = {}
        for item in items:
            date_str = item["dt_txt"].split(" ")[0]
            if date_str not in daily:
                daily[date_str] = []
            daily[date_str].append(item)

        forecast_days = []
        for date_str, intervals in sorted(daily.items())[:7]:
            temps = [i["main"]["temp"] for i in intervals]
            humidities = [i["main"]["humidity"] for i in intervals]
            rainfalls = [i.get("rain", {}).get("3h", 0) for i in intervals]
            winds = [i["wind"]["speed"] for i in intervals]
            descriptions = [i["weather"][0]["description"] for i in intervals]
            icons = [i["weather"][0]["icon"] for i in intervals]

            forecast_days.append({
                "date": date_str,
                "temp_min": round(min(temps), 1),
                "temp_max": round(max(temps), 1),
                "temp_avg": round(sum(temps) / len(temps), 1),
                "humidity": round(sum(humidities) / len(humidities), 1),
                "rainfall": round(sum(rainfalls), 2),
                "wind_speed": round(sum(winds) / len(winds), 1),
                "description": descriptions[len(descriptions) // 2],  # Midday description
                "icon": icons[len(icons) // 2],
            })

        stats = extract_forecast_stats(forecast_days)

        return {
            "city": city_info.get("name", city),
            "country": city_info.get("country", ""),
            "timezone": city_info.get("timezone", 0),
            "forecast_days": forecast_days,
            "stats": stats,
            "fetched_at": datetime.utcnow().isoformat(),
        }

    async def _save_weather_record(
        self, db: AsyncSession, city: str,
        raw_data: dict, parsed: dict, stress_result: dict
    ):
        """Save the fetched forecast to the DB and fire alert if needed."""
        stats = parsed["stats"]
        record = WeatherRecord(
            city=parsed["city"],
            country=parsed.get("country", ""),
            temperature=stats.get("temp_avg"),
            humidity=stats.get("humidity_avg"),
            rainfall=stats.get("rainfall_sum"),
            wind_speed=stats.get("wind_speed_avg"),
            weather_description=parsed["forecast_days"][0].get("description", "") if parsed["forecast_days"] else "",
            stress_level=stress_result.get("stress_level"),
            risk_score=stress_result.get("risk_score"),
            forecast_json=parsed,
        )
        db.add(record)

        # Fire alert if risk is high
        risk_score = stress_result.get("risk_score", 0)
        if should_alert(risk_score):
            advisory_text = stress_result.get("explanation", "")
            alert = fire_alert(
                city=parsed["city"],
                risk_score=risk_score,
                stress_level=stress_result.get("stress_level", ""),
                advisory=advisory_text,
            )
            # Persist alert to DB
            alert_record = AlertRecord(
                city=parsed["city"],
                risk_score=risk_score,
                stress_level=stress_result.get("stress_level", ""),
                alert_message=alert["alert_message"],
                advisory_summary=advisory_text,
            )
            db.add(alert_record)

        await db.commit()
        logger.info(f"Weather record saved for {city}.")

    async def get_weather_history(
        self, db: AsyncSession, city: Optional[str] = None, limit: int = 20
    ) -> List[Dict]:
        """Retrieve persisted weather records from DB."""
        query = select(WeatherRecord).order_by(desc(WeatherRecord.fetched_at)).limit(limit)
        if city:
            query = query.where(WeatherRecord.city.ilike(f"%{city}%"))
        result = await db.execute(query)
        return [r.to_dict() for r in result.scalars().all()]

    # ----------------------------------------------------------
    # Mock data for no-API-key development/demo mode
    # City-specific variation using a hash of the city name
    # ----------------------------------------------------------

    # Known city presets: (base_temp_C, humidity_pct, rainfall_mm, country, desc)
    _CITY_PRESETS = {
        "mumbai":     (30, 82, 12, "IN", "humid and partly cloudy"),
        "delhi":      (22, 55, 2,  "IN", "clear sky"),
        "london":     (10, 78, 18, "GB", "overcast clouds"),
        "new york":   (8,  70, 10, "US", "light rain"),
        "tokyo":      (14, 68, 8,  "JP", "few clouds"),
        "paris":      (11, 74, 15, "FR", "light drizzle"),
        "sydney":     (26, 60, 3,  "AU", "sunny"),
        "dubai":      (36, 35, 0,  "AE", "clear sky and hot"),
        "bangalore":  (26, 65, 5,  "IN", "partly cloudy"),
        "kolkata":    (28, 80, 8,  "IN", "hazy"),
        "chicago":    (5,  72, 12, "US", "moderate rain"),
        "toronto":    (3,  68, 9,  "CA", "light snow"),
        "singapore":  (32, 85, 20, "SG", "thunderstorm"),
        "berlin":     (9,  75, 14, "DE", "overcast clouds"),
        "moscow":     (0,  80, 5,  "RU", "snow"),
    }

    def _city_profile(self, city: str):
        """Return (base_temp, humidity, rainfall, country, description) for a city."""
        key = city.strip().lower()
        if key in self._CITY_PRESETS:
            return self._CITY_PRESETS[key]
        # Fallback: deterministic variation from city name hash
        h = sum(ord(c) for c in key)
        base_temp = 15 + (h % 28)          # 15–42 °C
        humidity  = 40 + (h % 50)          # 40–89 %
        rainfall  = (h % 20)               # 0–19 mm
        country   = "XX"
        descs = ["partly cloudy", "clear sky", "light rain", "overcast clouds",
                 "scattered showers", "sunny intervals"]
        desc = descs[h % len(descs)]
        return base_temp, humidity, rainfall, country, desc

    def _mock_weather(self, city: str) -> Dict[str, Any]:
        t, hum, rain, country, desc = self._city_profile(city)
        return {
            "city": city.title(), "country": country,
            "temperature": float(t), "feels_like": float(t + 2),
            "temp_min": float(t - 3), "temp_max": float(t + 4),
            "humidity": hum, "rainfall": rain / 7, "wind_speed": 3.5,
            "weather_description": desc,
            "weather_icon": "02d", "fetched_at": datetime.utcnow().isoformat(),
        }

    def _mock_forecast(self, city: str) -> Dict[str, Any]:
        from utils.helpers import extract_forecast_stats
        import math
        t, hum, total_rain, country, desc = self._city_profile(city)

        # Build 7-day forecast with realistic sinusoidal temp variation
        from datetime import date, timedelta
        today = date.today()
        days = []
        daily_rains = [0, total_rain * 0.3, total_rain * 0.5,
                       0, total_rain * 0.1, total_rain * 0.2, 0]
        humidities = [hum + int(5 * math.sin(i)) for i in range(7)]
        descs = [desc] * 4 + ["partly cloudy", desc, "clear sky"]

        for i in range(7):
            day_dt = today + timedelta(days=i)
            daily_t = t + round(3 * math.sin(i * 0.9), 1)  # slight variation
            days.append({
                "date": day_dt.isoformat(),
                "temp_min": round(daily_t - 3, 1),
                "temp_max": round(daily_t + 4, 1),
                "temp_avg": round(daily_t, 1),
                "humidity": humidities[i],
                "rainfall": round(daily_rains[i], 1),
                "wind_speed": round(3.0 + i * 0.3, 1),
                "description": descs[i],
                "icon": "02d",
            })

        stats = extract_forecast_stats(days)
        from ml import weather_model
        stress = weather_model.predict_stress(stats)
        return {
            "city": city.title(), "country": country, "timezone": 19800,
            "forecast_days": days, "stats": stats,
            "stress_prediction": stress,
            "fetched_at": datetime.utcnow().isoformat(),
        }


# Singleton service instance
weather_service = WeatherService()
