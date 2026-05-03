# ============================================================
# models/prediction.py — Image Prediction History ORM Model
# ============================================================

from datetime import datetime
from sqlalchemy import String, Float, Boolean, Text, DateTime, Integer, func
from sqlalchemy.orm import Mapped, mapped_column
from database import Base


class Prediction(Base):
    """
    Stores each plant image classification result.
    Provides historical data for analytics and trend analysis.
    """
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)

    # Image info
    image_filename: Mapped[str] = mapped_column(String(255), nullable=True)

    # Classification results from CNN
    plant_type: Mapped[str] = mapped_column(String(100), nullable=False)
    disease_name: Mapped[str] = mapped_column(String(200), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    is_healthy: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    # Raw class label from model
    predicted_class: Mapped[str] = mapped_column(String(200), nullable=True)

    # Grad-CAM explanation image (base64 encoded)
    explanation_image: Mapped[str] = mapped_column(Text, nullable=True)

    # Weather context at time of prediction
    city: Mapped[str] = mapped_column(String(100), nullable=True)
    temperature: Mapped[float] = mapped_column(Float, nullable=True)
    humidity: Mapped[float] = mapped_column(Float, nullable=True)

    # Stress prediction from RF model
    stress_level: Mapped[str] = mapped_column(String(20), nullable=True)  # Low/Medium/High
    risk_score: Mapped[float] = mapped_column(Float, nullable=True)

    # Advisory generated
    advisory_summary: Mapped[str] = mapped_column(Text, nullable=True)

    # Timestamp
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "image_filename": self.image_filename,
            "plant_type": self.plant_type,
            "disease_name": self.disease_name,
            "confidence": round(self.confidence * 100, 2),
            "is_healthy": self.is_healthy,
            "predicted_class": self.predicted_class,
            "city": self.city,
            "temperature": self.temperature,
            "humidity": self.humidity,
            "stress_level": self.stress_level,
            "risk_score": self.risk_score,
            "advisory_summary": self.advisory_summary,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
