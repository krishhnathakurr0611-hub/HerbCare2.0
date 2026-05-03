# ============================================================
# models/plant.py — Plant Species ORM Model
# ============================================================

from datetime import datetime
from sqlalchemy import String, Text, DateTime, func
from sqlalchemy.orm import Mapped, mapped_column
from database import Base


class Plant(Base):
    """
    Represents a known plant species in the system.
    Used as a reference table for predictions and advisory.
    """
    __tablename__ = "plants"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    family: Mapped[str] = mapped_column(String(100), nullable=True)
    description: Mapped[str] = mapped_column(Text, nullable=True)
    ideal_temp_min: Mapped[float] = mapped_column(nullable=True)
    ideal_temp_max: Mapped[float] = mapped_column(nullable=True)
    ideal_humidity_min: Mapped[float] = mapped_column(nullable=True)
    ideal_humidity_max: Mapped[float] = mapped_column(nullable=True)
    ideal_rainfall_min: Mapped[float] = mapped_column(nullable=True)
    ideal_rainfall_max: Mapped[float] = mapped_column(nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "family": self.family,
            "description": self.description,
            "ideal_conditions": {
                "temp_min": self.ideal_temp_min,
                "temp_max": self.ideal_temp_max,
                "humidity_min": self.ideal_humidity_min,
                "humidity_max": self.ideal_humidity_max,
                "rainfall_min": self.ideal_rainfall_min,
                "rainfall_max": self.ideal_rainfall_max,
            },
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
