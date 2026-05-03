# ============================================================
# models/weather.py — Weather Data ORM Model
# ============================================================

from datetime import datetime
from sqlalchemy import String, Float, DateTime, JSON, func
from sqlalchemy.orm import Mapped, mapped_column
from database import Base


class WeatherRecord(Base):
    """
    Persists fetched weather data from OpenWeatherMap.
    Used for historical trend analysis and caching.
    """
    __tablename__ = "weather_records"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)

    # Location
    city: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    country: Mapped[str] = mapped_column(String(10), nullable=True)
    latitude: Mapped[float] = mapped_column(Float, nullable=True)
    longitude: Mapped[float] = mapped_column(Float, nullable=True)

    # Current weather snapshot
    temperature: Mapped[float] = mapped_column(Float, nullable=True)    # Celsius
    feels_like: Mapped[float] = mapped_column(Float, nullable=True)
    temp_min: Mapped[float] = mapped_column(Float, nullable=True)
    temp_max: Mapped[float] = mapped_column(Float, nullable=True)
    humidity: Mapped[float] = mapped_column(Float, nullable=True)       # %
    rainfall: Mapped[float] = mapped_column(Float, nullable=True)       # mm/h
    wind_speed: Mapped[float] = mapped_column(Float, nullable=True)     # m/s
    weather_description: Mapped[str] = mapped_column(String(200), nullable=True)

    # Computed stress info
    stress_level: Mapped[str] = mapped_column(String(20), nullable=True)
    risk_score: Mapped[float] = mapped_column(Float, nullable=True)

    # Full 7-day forecast stored as JSON blob
    forecast_json: Mapped[dict] = mapped_column(JSON, nullable=True)

    # Timestamp when data was fetched
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "city": self.city,
            "country": self.country,
            "coordinates": {"lat": self.latitude, "lon": self.longitude},
            "current": {
                "temperature": self.temperature,
                "feels_like": self.feels_like,
                "temp_min": self.temp_min,
                "temp_max": self.temp_max,
                "humidity": self.humidity,
                "rainfall": self.rainfall,
                "wind_speed": self.wind_speed,
                "description": self.weather_description,
            },
            "stress_level": self.stress_level,
            "risk_score": self.risk_score,
            "fetched_at": self.fetched_at.isoformat() if self.fetched_at else None,
        }


class AlertRecord(Base):
    """
    Stores high-risk weather alerts fired by the alert system.
    """
    __tablename__ = "alert_records"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    city: Mapped[str] = mapped_column(String(100), nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    stress_level: Mapped[str] = mapped_column(String(20), nullable=False)
    alert_message: Mapped[str] = mapped_column(String(500), nullable=False)
    advisory_summary: Mapped[str] = mapped_column(String(1000), nullable=True)
    triggered_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "city": self.city,
            "risk_score": self.risk_score,
            "stress_level": self.stress_level,
            "alert_message": self.alert_message,
            "advisory_summary": self.advisory_summary,
            "triggered_at": self.triggered_at.isoformat() if self.triggered_at else None,
        }
