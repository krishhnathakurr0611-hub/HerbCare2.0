# ============================================================
# config.py — Application Configuration
# Uses Pydantic Settings to load from .env file
# ============================================================

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """
    Centralized application configuration.
    All values can be overridden via environment variables or .env file.
    """

    # --- Application ---
    app_name: str = "HERBCARE"
    app_version: str = "1.0.0"
    app_host: str = Field(default="0.0.0.0", env="APP_HOST")
    app_port: int = Field(default=8000, env="APP_PORT")
    debug: bool = Field(default=True, env="DEBUG")

    # --- Database ---
    database_url: str = Field(
        default="sqlite+aiosqlite:///./plant_advisor.db",
        env="DATABASE_URL"
    )

    # --- OpenWeather API ---
    openweather_api_key: str = Field(default="", env="OPENWEATHER_API_KEY")
    openweather_base_url: str = Field(
        default="https://api.openweathermap.org/data/2.5",
        env="OPENWEATHER_BASE_URL"
    )

    # --- Gemini API ---
    gemini_api_key: str = Field(default="", env="GEMINI_API_KEY")

    # --- ML Model Paths ---
    model_dir: str = Field(default="data/saved_models", env="MODEL_DIR")
    cnn_model_file: str = Field(default="cnn_plant_disease.keras", env="CNN_MODEL_FILE")
    weather_model_file: str = Field(default="weather_stress_rf.pkl", env="WEATHER_MODEL_FILE")

    # --- Alerting ---
    alert_threshold: float = Field(default=80.0, env="ALERT_THRESHOLD")

    # --- Logging ---
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    log_file: str = Field(default="logs/app.log", env="LOG_FILE")

    @property
    def cnn_model_path(self) -> str:
        """Full path to the CNN model file."""
        return os.path.join(self.model_dir, self.cnn_model_file)

    @property
    def weather_model_path(self) -> str:
        """Full path to the weather RF model file."""
        return os.path.join(self.model_dir, self.weather_model_file)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Singleton settings instance — import this across the app
settings = Settings()

# ============================================================
# PlantVillage Disease Classes (38 classes)
# These are the output labels for the CNN classifier
# ============================================================

PLANT_DISEASE_CLASSES = [
    "AloeVera___healthy",
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Hibiscus___healthy",
    "Moringa___healthy",
    "Neem___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
    "Tulsi___bad_quality",
    "Tulsi___healthy",
    "Tulsi___medicinal_healthy",
]

# Lookup: class name → (plant_type, disease_name, is_healthy)
def parse_disease_class(class_name: str) -> dict:
    """Parse a PlantVillage class label into structured fields."""
    parts = class_name.split("___")
    plant = parts[0].replace("_", " ").replace("(including sour)", "").strip()
    disease = parts[1].replace("_", " ").strip() if len(parts) > 1 else "Unknown"
    is_healthy = "healthy" in disease.lower()
    disease_clean = "None (Healthy)" if is_healthy else disease
    return {
        "plant_type": plant,
        "disease_name": disease_clean,
        "is_healthy": is_healthy,
    }


# ============================================================
# Plant Suitability Database
# Defines ideal conditions per plant species
# ============================================================

PLANT_SUITABILITY_DB = {
    "Tomato": {
        "temp_min": 18, "temp_max": 30,
        "humidity_min": 50, "humidity_max": 80,
        "rainfall_min": 400, "rainfall_max": 1200,
        "description": "Warm-season crop, sensitive to frost and extreme heat"
    },
    "Wheat": {
        "temp_min": 12, "temp_max": 25,
        "humidity_min": 40, "humidity_max": 70,
        "rainfall_min": 300, "rainfall_max": 900,
        "description": "Cool-season grain, drought-tolerant"
    },
    "Rice": {
        "temp_min": 20, "temp_max": 35,
        "humidity_min": 60, "humidity_max": 90,
        "rainfall_min": 1000, "rainfall_max": 2000,
        "description": "Tropical grain, requires high humidity and water"
    },
    "Maize (Corn)": {
        "temp_min": 18, "temp_max": 32,
        "humidity_min": 50, "humidity_max": 80,
        "rainfall_min": 500, "rainfall_max": 1200,
        "description": "Warm-season crop, moderate water needs"
    },
    "Potato": {
        "temp_min": 10, "temp_max": 22,
        "humidity_min": 60, "humidity_max": 85,
        "rainfall_min": 400, "rainfall_max": 700,
        "description": "Cool-season tuber crop, sensitive to heat"
    },
    "Pepper": {
        "temp_min": 20, "temp_max": 32,
        "humidity_min": 50, "humidity_max": 75,
        "rainfall_min": 600, "rainfall_max": 1200,
        "description": "Warm-season crop, good heat tolerance"
    },
    "Soybean": {
        "temp_min": 20, "temp_max": 30,
        "humidity_min": 55, "humidity_max": 80,
        "rainfall_min": 450, "rainfall_max": 1100,
        "description": "Legume, nitrogen-fixing, moderate water needs"
    },
    "Sunflower": {
        "temp_min": 18, "temp_max": 35,
        "humidity_min": 35, "humidity_max": 65,
        "rainfall_min": 300, "rainfall_max": 700,
        "description": "Drought-tolerant, thrives in warm sunny conditions"
    },
    "Grapes": {
        "temp_min": 15, "temp_max": 30,
        "humidity_min": 40, "humidity_max": 70,
        "rainfall_min": 400, "rainfall_max": 800,
        "description": "Mediterranean climate preferred, drought-tolerant"
    },
    "Apple": {
        "temp_min": 5, "temp_max": 22,
        "humidity_min": 45, "humidity_max": 75,
        "rainfall_min": 600, "rainfall_max": 1100,
        "description": "Cool temperate fruit, requires chilling hours"
    },
    # --- New: Medicinal Plants (Mendeley Dataset) ---
    "Tulsi": {
        "temp_min": 20, "temp_max": 35,
        "humidity_min": 60, "humidity_max": 90,
        "rainfall_min": 700, "rainfall_max": 1500,
        "description": "Tropical medicinal herb (Holy Basil), thrives in warm, humid conditions"
    },
    "AloeVera": {
        "temp_min": 15, "temp_max": 35,
        "humidity_min": 30, "humidity_max": 50,
        "rainfall_min": 250, "rainfall_max": 500,
        "description": "Drought-tolerant succulent, prefers warm and dry conditions"
    },
    "Hibiscus": {
        "temp_min": 15, "temp_max": 32,
        "humidity_min": 50, "humidity_max": 80,
        "rainfall_min": 800, "rainfall_max": 1500,
        "description": "Tropical shrub, requires consistent moisture and warmth"
    },
    "Moringa": {
        "temp_min": 25, "temp_max": 35,
        "humidity_min": 40, "humidity_max": 70,
        "rainfall_min": 250, "rainfall_max": 1500,
        "description": "Highly drought-tolerant tropical tree, adaptable to various soils"
    },
    "Neem": {
        "temp_min": 20, "temp_max": 38,
        "humidity_min": 30, "humidity_max": 60,
        "rainfall_min": 400, "rainfall_max": 1200,
        "description": "Hardy tropical tree, drought-tolerant and disease-resistant"
    },
}
