# ============================================================
# main.py — FastAPI Application Entry Point
# ============================================================

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from config import settings
from database import init_db
from utils.logger import logger, setup_logger

# Initialize structured logger
setup_logger(log_level=settings.log_level, log_file=settings.log_file)

# Import all routers
from routes.plant_routes import router as plant_router
from routes.weather_routes import router as weather_router
from routes.advisory_routes import router as advisory_router
from routes.analytics_routes import router as analytics_router
from routes.chatbot_routes import router as chatbot_router


# ============================================================
# Application Lifespan (startup / shutdown hooks)
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Async context manager for FastAPI lifespan events.
    - Startup: Initialize database tables, pre-warm ML models
    - Shutdown: Cleanup resources
    """
    # --- STARTUP ---
    logger.info("🌱 Plant Advisory System starting up...")

    # Create SQLite tables
    await init_db()
    logger.info("✅ Database initialized.")

    # Ensure required directories exist
    os.makedirs("logs", exist_ok=True)
    os.makedirs(settings.model_dir, exist_ok=True)

    # Pre-warm ML models (load into memory)
    try:
        from ml.weather_model import load_model as load_weather_model
        load_weather_model()
        logger.info("✅ Weather RF model ready.")
    except Exception as e:
        logger.warning(f"Weather model pre-warm skipped: {e}")

    logger.info(f"🚀 Server running at http://{settings.app_host}:{settings.app_port}")

    yield  # Application runs here

    # --- SHUTDOWN ---
    logger.info("👋 Plant Advisory System shutting down...")


# ============================================================
# Create FastAPI App
# ============================================================

app = FastAPI(
    title="🌿 Plant Advisory System",
    description=(
        "AI-powered system for plant disease detection, "
        "weather-based stress prediction, and smart care advisory."
    ),
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",       # Swagger UI
    redoc_url="/redoc",     # ReDoc UI
)

# ============================================================
# CORS Middleware
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# Register API Routers
# ============================================================

app.include_router(plant_router)
app.include_router(weather_router)
app.include_router(advisory_router)
app.include_router(analytics_router)
app.include_router(chatbot_router)

# ============================================================
# Health Check Endpoint
# ============================================================

@app.get("/api/health", tags=["System"])
async def health_check():
    """System health check — confirm the API is running."""
    return {
        "status": "healthy",
        "version": settings.app_version,
        "app": settings.app_name,
        "weather_api_configured": bool(settings.openweather_api_key),
    }


# ============================================================
# Serve Frontend Static Files
# ============================================================

# Serve frontend HTML/CSS/JS from the /frontend directory
if os.path.exists("frontend"):
    app.mount("/static", StaticFiles(directory="frontend"), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_dashboard():
        """Serve the main dashboard HTML page."""
        return FileResponse("frontend/index.html")

    @app.get("/analytics", include_in_schema=False)
    async def serve_analytics():
        """Serve the analytics page."""
        return FileResponse("frontend/analytics.html")


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )

# Force reload to pick up updated alpha class names
