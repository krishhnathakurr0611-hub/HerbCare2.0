# ============================================================
# utils/__init__.py
# ============================================================
from .logger import logger, setup_logger
from .helpers import (
    encode_image_base64,
    calculate_risk_score,
    classify_risk_level,
    format_forecast_summary,
    extract_forecast_stats,
)
from .alert_system import fire_alert, get_recent_alerts, should_alert

__all__ = [
    "logger", "setup_logger",
    "encode_image_base64", "calculate_risk_score", "classify_risk_level",
    "format_forecast_summary", "extract_forecast_stats",
    "fire_alert", "get_recent_alerts", "should_alert",
]
