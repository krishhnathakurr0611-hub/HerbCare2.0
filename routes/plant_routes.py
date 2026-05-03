# ============================================================
# routes/plant_routes.py — Plant Classification API Endpoints
# ============================================================

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from services.image_service import image_service
from utils.logger import logger

router = APIRouter(prefix="/api/plant", tags=["Plant Classification"])


@router.post("/classify")
async def classify_plant_image(
    file: UploadFile = File(..., description="Plant leaf image (JPG/PNG, max 10MB)"),
    include_explanation: bool = Query(True, description="Include Grad-CAM heatmap"),
    db: AsyncSession = Depends(get_db),
):
    """
    **Classify a plant image for disease detection.**

    Upload a plant leaf photo and receive:
    - Plant type and disease name (if any)
    - Confidence percentage
    - Healthy/Unhealthy status
    - Top-3 predictions
    - Grad-CAM explanation heatmap (optional)
    - Disease-specific care hints
    """
    logger.info(f"Classify request: file={file.filename}, size={file.size}")

    if file.size and file.size > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Maximum 10MB.")

    content = await file.read()

    try:
        result = await image_service.classify_plant(
            file_bytes=content,
            filename=file.filename or "upload.jpg",
            include_explanation=include_explanation,
            db=db,
        )
        return {
            "status": "success",
            "data": result,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Classification error: {e}")
        raise HTTPException(status_code=500, detail=f"Classification failed: {e}")


@router.get("/history")
async def get_prediction_history(
    limit: int = Query(20, ge=1, le=100, description="Number of records to return"),
    db: AsyncSession = Depends(get_db),
):
    """Retrieve past plant classification predictions."""
    history = await image_service.get_prediction_history(db=db, limit=limit)
    return {"status": "success", "count": len(history), "data": history}


@router.get("/plants")
async def list_known_plants():
    """List all plant species in the suitability database."""
    from config import PLANT_SUITABILITY_DB
    plants = [
        {
            "name": name,
            "description": data["description"],
            "ideal_temp": f"{data['temp_min']}–{data['temp_max']}°C",
            "ideal_humidity": f"{data['humidity_min']}–{data['humidity_max']}%",
        }
        for name, data in PLANT_SUITABILITY_DB.items()
    ]
    return {"status": "success", "count": len(plants), "data": plants}


@router.get("/disease-classes")
async def list_disease_classes():
    """Return all 38 PlantVillage disease class labels."""
    from config import PLANT_DISEASE_CLASSES
    return {
        "status": "success",
        "count": len(PLANT_DISEASE_CLASSES),
        "classes": PLANT_DISEASE_CLASSES,
    }
