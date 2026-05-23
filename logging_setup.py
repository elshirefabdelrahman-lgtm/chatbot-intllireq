"""
IntelliReq AI — utils/logging_setup.py

Centralized logging system for:
- FastAPI
- RAG pipeline
- Upload processing
- Vector database
- AI inference
- WebSocket events
"""

from __future__ import annotations

import logging
import sys
from typing import Optional


# ═══════════════════════════════════════════════════════════════
# Global Logging Setup
# ═══════════════════════════════════════════════════════════════

def setup_logging(
    debug: bool = False,
) -> None:
    """
    Configure global application logging.

    Safe to call multiple times.
    """

    root_logger = logging.getLogger()

    # Prevent duplicate handlers
    if root_logger.handlers:
        return

    level = logging.DEBUG if debug else logging.INFO

    log_format = (
        "%(asctime)s | "
        "%(levelname)-8s | "
        "%(name)-32s | "
        "%(message)s"
    )

    formatter = logging.Formatter(
        fmt=log_format,
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    root_logger.setLevel(level)
    root_logger.addHandler(console_handler)

    # ═══════════════════════════════════════════════════════════
    # Quiet noisy libraries
    # ═══════════════════════════════════════════════════════════

    noisy_loggers = (
        "httpx",
        "httpcore",
        "urllib3",
        "transformers",
        "sentence_transformers",
        "faiss",
        "asyncio",
        "multipart",
    )

    for noisy in noisy_loggers:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Uvicorn tuning
    logging.getLogger("uvicorn").setLevel(logging.INFO)
    logging.getLogger("uvicorn.error").setLevel(logging.INFO)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

    logging.info("IntelliReq logging system initialized")


# ═══════════════════════════════════════════════════════════════
# Named Logger Factory
# ═══════════════════════════════════════════════════════════════

def setup_logger(
    name: Optional[str] = None,
) -> logging.Logger:
    """
    Return configured named logger.

    Example:
        log = setup_logger("upload_routes")
    """

    setup_logging()

    return logging.getLogger(
        name if name else "intellireq"
    )