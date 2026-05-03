# ============================================================
# utils/logger.py — Structured Logging Setup
# Uses loguru for rich, rotating log output
# ============================================================

import sys
import os
from loguru import logger


def setup_logger(log_level: str = "INFO", log_file: str = "logs/app.log") -> None:
    """
    Configure loguru logger with console + rotating file handlers.
    Call once during app startup.
    """
    # Ensure logs directory exists
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # Configure stdout to handle emojis in Windows terminal
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    # Remove default handler
    logger.remove()

    # Console handler with color formatting
    logger.add(
        sys.stdout,
        level=log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    # File handler with JSON-structured output for production log parsing
    logger.add(
        log_file,
        level=log_level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}",
        rotation="10 MB",    # Rotate after 10MB
        retention="30 days", # Keep logs for 30 days
        compression="zip",   # Compress old logs
        serialize=False,     # Set True for JSON output
        encoding="utf-8",    # Handle emojis/unicode
    )

    logger.info(f"Logger initialized — level={log_level}, file={log_file}")


# Re-export the logger instance for use across the app
__all__ = ["logger", "setup_logger"]
