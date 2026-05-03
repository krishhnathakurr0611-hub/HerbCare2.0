# ============================================================
# utils/alert_system.py — High-Risk Alert System
# Fires alerts when plant stress risk score exceeds threshold
# ============================================================

from datetime import datetime
from typing import List, Dict, Any
from utils.logger import logger
from config import settings


# In-memory alert log (also persisted to DB via weather routes)
_alert_log: List[Dict[str, Any]] = []


def fire_alert(
    city: str,
    risk_score: float,
    stress_level: str,
    advisory: str,
) -> Dict[str, Any]:
    """
    Triggered when risk_score exceeds the ALERT_THRESHOLD.
    Creates an alert record and logs it.

    In production, this can be extended to:
    - Send email via SMTP
    - Push SMS via Twilio
    - Post to Slack webhook
    - Trigger PagerDuty incident
    """
    alert = {
        "city": city,
        "risk_score": risk_score,
        "stress_level": stress_level,
        "alert_message": (
            f"🚨 HIGH RISK ALERT: Plant stress risk score {risk_score}/100 "
            f"detected in {city}. Immediate action required!"
        ),
        "advisory_summary": advisory,
        "triggered_at": datetime.utcnow().isoformat(),
    }

    # Append to in-memory log
    _alert_log.append(alert)

    # Log to file/console
    logger.warning(
        f"ALERT FIRED | city={city} | risk={risk_score} | level={stress_level}"
    )

    # TODO: Add real notification integrations here
    # e.g., send_email(alert), send_sms(alert), post_to_slack(alert)

    return alert


def get_recent_alerts(limit: int = 20) -> List[Dict[str, Any]]:
    """
    Return the most recent N alerts from the in-memory log.
    """
    return list(reversed(_alert_log[-limit:]))


def clear_alerts() -> None:
    """Clear the in-memory alert log (for testing)."""
    global _alert_log
    _alert_log = []
    logger.info("Alert log cleared.")


def should_alert(risk_score: float) -> bool:
    """Returns True if the risk_score exceeds the configured threshold."""
    return risk_score >= settings.alert_threshold
