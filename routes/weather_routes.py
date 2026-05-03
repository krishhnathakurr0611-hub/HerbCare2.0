# ============================================================
# routes/weather_routes.py — Weather API Endpoints
# ============================================================

from fastapi import APIRouter, Depends, Query, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from services.weather_service import weather_service
from utils.logger import logger

router = APIRouter(prefix="/api/weather", tags=["Weather"])


@router.get("/current")
async def get_current_weather(
    city: str = Query(..., description="City name, e.g. 'London', 'Mumbai'"),
    db: AsyncSession = Depends(get_db),
):
    """
    **Fetch current weather conditions for a city.**

    Returns temperature, humidity, wind speed, rainfall, and weather description.
    """
    try:
        data = await weather_service.get_current_weather(city=city, db=db)
        return {"status": "success", "data": data}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.get("/forecast")
async def get_forecast(
    city: str = Query(..., description="City name"),
    db: AsyncSession = Depends(get_db),
):
    """
    **Fetch 7-day weather forecast for a city.**

    Returns daily aggregated forecasts plus:
    - Aggregated statistics (temp avg, humidity avg, total rainfall)
    - ML-based stress prediction (Low/Medium/High) with explanation
    """
    try:
        data = await weather_service.get_forecast(city=city, db=db)
        return {"status": "success", "data": data}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.get("/history")
async def get_weather_history(
    city: str = Query(None, description="Optional city filter"),
    limit: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    """Retrieve stored historical weather records from the database."""
    records = await weather_service.get_weather_history(db=db, city=city, limit=limit)
    return {"status": "success", "count": len(records), "data": records}


@router.get("/stress")
async def calculate_stress(
    temp_avg: float = Query(..., description="Average temperature (°C)"),
    humidity_avg: float = Query(..., description="Average humidity (%)"),
    rainfall_sum: float = Query(10.0, description="Total rainfall (mm)"),
    wind_speed_avg: float = Query(3.0, description="Average wind speed (m/s)"),
):
    """
    **Calculate plant stress directly from weather parameters.**

    Useful for testing the stress model without fetching live weather data.
    """
    from ml import weather_model
    features = {
        "temp_avg": temp_avg,
        "temp_max": temp_avg + 3,
        "humidity_avg": humidity_avg,
        "rainfall_sum": rainfall_sum,
        "wind_speed_avg": wind_speed_avg,
    }
    result = weather_model.predict_stress(features)
    return {"status": "success", "data": result}
