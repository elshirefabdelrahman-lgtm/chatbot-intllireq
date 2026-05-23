"""
════════════════════════════════════════════════════════════
IntelliReq AI — core/config.py
Centralized backend configuration
Production-safe + backward compatible
════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

# ─────────────────────────────────────────────────────────
# Environment Loading
# ─────────────────────────────────────────────────────────

try:
    from dotenv import load_dotenv

    ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)

except ImportError:
    # dotenv optional
    pass


# ─────────────────────────────────────────────────────────
# Base Directories
# ─────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = BASE_DIR / "uploads"
TEMP_DIR = UPLOAD_DIR / "temp"

VECTOR_DB_DIR = BASE_DIR / "vector_db"

HF_MODELS_DIR = BASE_DIR / "hf_models"

LOGS_DIR = BASE_DIR / "logs"

STATIC_DIR = BASE_DIR / "static"

# Create required directories automatically
for _dir in [
    UPLOAD_DIR,
    TEMP_DIR,
    VECTOR_DB_DIR,
    HF_MODELS_DIR,
    LOGS_DIR,
    STATIC_DIR,
]:
    _dir.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────
# Environment / Runtime
# ─────────────────────────────────────────────────────────

ENVIRONMENT = os.getenv("ENVIRONMENT", "development")

DEBUG_MODE = os.getenv("DEBUG", "false").lower() == "true"

IS_WINDOWS = sys.platform.startswith("win")

APP_NAME = "IntelliReq AI"

APP_VERSION = "2.0.0"


# ─────────────────────────────────────────────────────────
# API / Server
# ─────────────────────────────────────────────────────────

API_HOST = os.getenv("API_HOST", "0.0.0.0")

API_PORT = int(os.getenv("API_PORT", "8000"))

API_PREFIX = "/api"

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "*"
    ).split(",")
]


# ─────────────────────────────────────────────────────────
# Upload Configuration
# ─────────────────────────────────────────────────────────

MAX_UPLOAD_SIZE_MB = int(
    os.getenv("MAX_UPLOAD_SIZE_MB", "50")
)

# Backward compatibility alias
MAX_UPLOAD_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024

SUPPORTED_FILE_TYPES = {
    ".pdf",
    ".docx",
    ".doc",
    ".txt",
    ".md",
}

ALLOWED_EXTENSIONS = SUPPORTED_FILE_TYPES


# ─────────────────────────────────────────────────────────
# Embedding Models
# ─────────────────────────────────────────────────────────

_raw_embed_path = os.getenv(
    "EMBEDDING_MODEL_PATH",
    ""
)

EMBEDDING_MODEL_PATH: Path = (
    Path(_raw_embed_path)
    if _raw_embed_path
    else HF_MODELS_DIR / "all-MiniLM-L6-v2"
)

EMBEDDING_MODEL_HUB = os.getenv(
    "EMBEDDING_MODEL_HUB",
    "sentence-transformers/all-MiniLM-L6-v2"
)

EMBEDDING_DIM = int(
    os.getenv("EMBEDDING_DIM", "384")
)

EMBEDDING_BATCH_SIZE = int(
    os.getenv("EMBEDDING_BATCH_SIZE", "32")
)

EMBEDDING_DEVICE = os.getenv(
    "EMBEDDING_DEVICE",
    "cpu"
)


# ─────────────────────────────────────────────────────────
# FAISS / Vector Store
# ─────────────────────────────────────────────────────────

FAISS_INDEX_FILE = VECTOR_DB_DIR / "faiss.index"

FAISS_META_FILE = VECTOR_DB_DIR / "chunks_meta.pkl"

DOC_REGISTRY_FILE = VECTOR_DB_DIR / "doc_registry.json"

VECTOR_CACHE_DIR = VECTOR_DB_DIR / "cache"


# ─────────────────────────────────────────────────────────
# RAG Configuration
# ─────────────────────────────────────────────────────────

CHUNK_SIZE = int(
    os.getenv("CHUNK_SIZE", "512")
)

CHUNK_OVERLAP = int(
    os.getenv("CHUNK_OVERLAP", "64")
)

RETRIEVAL_TOP_K = int(
    os.getenv("RETRIEVAL_TOP_K", "8")
)

RERANK_TOP_K = int(
    os.getenv("RERANK_TOP_K", "5")
)

MAX_CONTEXT_CHUNKS = int(
    os.getenv("MAX_CONTEXT_CHUNKS", "12")
)


# ─────────────────────────────────────────────────────────
# Groq Configuration
# ─────────────────────────────────────────────────────────

GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY",
    ""
)

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "qwen/qwen3-32b"
)

GROQ_MAX_TOKENS = int(
    os.getenv("GROQ_MAX_TOKENS", "2048")
)

GROQ_TEMPERATURE = float(
    os.getenv("GROQ_TEMPERATURE", "0.1")
)

GROQ_TIMEOUT_SEC = int(
    os.getenv("GROQ_TIMEOUT_SEC", "90")
)


# ─────────────────────────────────────────────────────────
# OpenAI Configuration
# ─────────────────────────────────────────────────────────

OPENAI_API_KEY = os.getenv(
    "OPENAI_API_KEY",
    ""
)

OPENAI_MODEL = os.getenv(
    "OPENAI_MODEL",
    "gpt-4o"
)

OPENAI_TIMEOUT_SEC = int(
    os.getenv("OPENAI_TIMEOUT_SEC", "90")
)


# ─────────────────────────────────────────────────────────
# WebSocket
# ─────────────────────────────────────────────────────────

WS_HEARTBEAT_INTERVAL = int(
    os.getenv("WS_HEARTBEAT_INTERVAL", "30")
)

WS_MAX_CONNECTIONS = int(
    os.getenv("WS_MAX_CONNECTIONS", "100")
)


# ─────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────

LOG_LEVEL = os.getenv(
    "LOG_LEVEL",
    "INFO"
)

LOG_FILE = LOGS_DIR / "backend.log"


# ─────────────────────────────────────────────────────────
# Helper Utilities
# ─────────────────────────────────────────────────────────

def _resolve_posix(path: Path) -> str:
    """
    Convert Path to absolute POSIX string.
    Windows-safe.
    """
    return path.resolve().as_posix()


EMBEDDING_MODEL_POSIX = _resolve_posix(
    EMBEDDING_MODEL_PATH
)

UPLOAD_DIR_POSIX = _resolve_posix(
    UPLOAD_DIR
)

VECTOR_DB_POSIX = _resolve_posix(
    VECTOR_DB_DIR
)


# ─────────────────────────────────────────────────────────
# Startup Diagnostics
# ─────────────────────────────────────────────────────────

def validate_config() -> None:
    """
    Basic startup validation.
    """

    if CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError(
            "CHUNK_OVERLAP must be smaller than CHUNK_SIZE"
        )

    if EMBEDDING_DIM <= 0:
        raise ValueError(
            "EMBEDDING_DIM must be positive"
        )

    if RETRIEVAL_TOP_K <= 0:
        raise ValueError(
            "RETRIEVAL_TOP_K must be positive"
        )


validate_config()