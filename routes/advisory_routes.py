# ============================================================
# routes/advisory_routes.py — Advisory + Suitability Endpoints
# ============================================================

from fastapi import APIRouter, Depends, Query, HTTPException, UploadFile, File, Form
from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from services.advisory_service import advisory_service
from services.plant_suitability_service import plant_suitability_service
from services.weather_service import weather_service
from services.image_service import image_service
from utils.logger import logger

router = APIRouter(prefix="/api/advisory", tags=["Advisory"])


@router.post("/generate")
async def generate_advisory(
    city: str = Form(..., description="City name for weather context"),
    file: Optional[UploadFile] = File(None, description="Optional plant image"),
    db: AsyncSession = Depends(get_db),
):
    """
    **Generate a full advisory report.**

    Combines:
    1. (Optional) Plant image classification
    2. 7-day weather forecast
    3. ML stress prediction
    4. Smart advisory engine (watering, fertilizer, disease prevention)

    Returns a comprehensive care plan ready for dashboard display.
    """
    plant_result = None
    forecast_result = None

    # Step 1: Classify plant image if provided
    if file and file.filename:
        try:
            content = await file.read()
            plant_result = await image_service.classify_plant(
                file_bytes=content,
                filename=file.filename,
                include_explanation=True,
                db=db,
            )
            logger.info(f"Image classified: {plant_result.get('plant_type')} / {plant_result.get('disease_name')}")
        except Exception as e:
            logger.warning(f"Image classification skipped: {e}")

    # Step 2: Fetch weather forecast
    try:
        forecast_result = await weather_service.get_forecast(city=city, db=db)
    except Exception as e:
        logger.error(f"Weather fetch failed for {city}: {e}")
        raise HTTPException(status_code=503, detail=f"Weather data unavailable: {e}")

    # Step 3: Generate advisory
    stress_result = forecast_result.get("stress_prediction")
    advisory = advisory_service.generate_full_advisory(
        plant_result=plant_result,
        forecast_result=forecast_result,
        stress_result=stress_result,
    )

    # Step 4: Plant suitability recommendations
    stats = forecast_result.get("stats", {})
    suitability = []
    if stats:
        suitability = plant_suitability_service.recommend_plants(stats, top_n=3)

    return {
        "status": "success",
        "data": {
            "city": city,
            "plant_classification": plant_result,
            "forecast": {
                "days": forecast_result.get("forecast_days", []),
                "stats": forecast_result.get("stats", {}),
            },
            "stress_prediction": stress_result,
            "advisory": advisory,
            "plant_recommendations": suitability,
        },
    }


@router.get("/suitability")
async def get_plant_suitability(
    city: str = Query(..., description="City name for forecast"),
    top_n: int = Query(3, ge=1, le=10, description="Number of plants to recommend"),
    db: AsyncSession = Depends(get_db),
):
    """
    **Recommend suitable plants based on the forecast.**

    Fetches 7-day forecast for the city and scores each plant
    in the suitability database. Returns the top N matches.
    """
    try:
        forecast = await weather_service.get_forecast(city=city, db=db)
        stats = forecast.get("stats", {})
        recommendations = plant_suitability_service.recommend_plants(stats, top_n=top_n)
        return {
            "status": "success",
            "city": city,
            "forecast_stats": stats,
            "recommendations": recommendations,
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.get("/alerts")
async def get_alerts(limit: int = Query(20, ge=1, le=100)):
    """Retrieve recent high-risk alert log entries."""
    from utils.alert_system import get_recent_alerts
    alerts = get_recent_alerts(limit=limit)
    return {"status": "success", "count": len(alerts), "data": alerts}
