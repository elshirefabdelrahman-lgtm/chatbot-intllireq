"""
IntelliReq AI — rag/embedding_service.py

Production-grade embedding + rerank pipeline.

Features:
✔ SentenceTransformer embeddings
✔ HuggingFace fallback support
✔ Windows-safe Pillow patch
✔ FAISS-ready normalized vectors
✔ CrossEncoder reranking
✔ Async initialization
✔ Robust failure handling
✔ Pydantic/FastAPI compatible
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from core.config import (
    EMBEDDING_MODEL_PATH,
    EMBEDDING_MODEL_HUB,
    EMBEDDING_DIM,
)

log = logging.getLogger("intellireq.embedding")


# ═══════════════════════════════════════════════════════════════
# PIL SAFE PATCH
# ═══════════════════════════════════════════════════════════════

def _patch_pillow_if_needed() -> bool:
    """
    Fixes broken Pillow installs on Windows
    causing SentenceTransformer crashes.
    """

    try:
        import PIL._imaging  # noqa

        return False

    except ImportError:

        log.warning(
            "Broken Pillow installation detected → applying compatibility shim"
        )

        import types

        stub = types.ModuleType("PIL._imaging")
        stub.__file__ = "<shim>"

        sys.modules["PIL._imaging"] = stub

        extra_modules = (
            "PIL._imagingft",
            "PIL._imagingcms",
            "PIL._webp",
        )

        for module_name in extra_modules:

            if module_name not in sys.modules:

                shim = types.ModuleType(module_name)
                shim.__file__ = "<shim>"

                sys.modules[module_name] = shim

        return True


# ═══════════════════════════════════════════════════════════════
# Embedding Service
# ═══════════════════════════════════════════════════════════════

class EmbeddingService:
    """
    Central embedding engine.

    Responsibilities:
    - load embedding model
    - encode text
    - normalize embeddings
    - expose model status
    """

    def __init__(self) -> None:

        self._model = None

        self._dim = EMBEDDING_DIM

        self._ready = False

        self._status = "starting"

        self._error: Optional[str] = None

        self._model_source = "unknown"

    # ═══════════════════════════════════════════════════════════
    # Properties
    # ═══════════════════════════════════════════════════════════

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def status(self) -> str:
        return self._status

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def error(self) -> Optional[str]:
        return self._error

    @property
    def source(self) -> str:
        return self._model_source

    # ═══════════════════════════════════════════════════════════
    # Initialization
    # ═══════════════════════════════════════════════════════════

    async def initialize(self) -> None:

        loop = asyncio.get_event_loop()

        await loop.run_in_executor(
            None,
            self._load_model,
        )

    # ═══════════════════════════════════════════════════════════
    # Encoding
    # ═══════════════════════════════════════════════════════════

    def encode(
        self,
        texts: List[str],
    ) -> np.ndarray:

        if not self._ready or self._model is None:

            raise RuntimeError(
                f"EmbeddingService unavailable: {self._error}"
            )

        if not texts:

            return np.empty(
                (0, self._dim),
                dtype="float32",
            )

        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )

        return vectors.astype("float32")

    def encode_single(
        self,
        text: str,
    ) -> np.ndarray:

        return self.encode([text])[0]

    # ═══════════════════════════════════════════════════════════
    # Internal Loader
    # ═══════════════════════════════════════════════════════════

    def _load_model(self) -> None:

        _patch_pillow_if_needed()

        try:

            from sentence_transformers import SentenceTransformer

            local_path = Path(
                EMBEDDING_MODEL_PATH
            ).resolve()

            local_exists = (
                local_path / "config.json"
            ).is_file()

            # ───────────────────────────────────────────────
            # Local model
            # ───────────────────────────────────────────────

            if local_exists:

                log.info(
                    f"Loading LOCAL embedding model: {local_path}"
                )

                self._model = SentenceTransformer(
                    str(local_path),
                    device="cpu",
                )

                self._model_source = "LOCAL"

            # ───────────────────────────────────────────────
            # HuggingFace fallback
            # ───────────────────────────────────────────────

            else:

                log.warning(
                    "Local model missing → using HuggingFace Hub fallback"
                )

                self._model = SentenceTransformer(
                    EMBEDDING_MODEL_HUB,
                    device="cpu",
                )

                self._model_source = "HF_HUB"

            self._dim = (
                self._model.get_sentence_embedding_dimension()
            )

            self._ready = True
            self._status = "online"
            self._error = None

            log.info(
                "EmbeddingService READY | "
                f"source={self._model_source} | "
                f"dim={self._dim}"
            )

        except Exception as e:

            self._ready = False
            self._status = "degraded"

            self._error = (
                f"{type(e).__name__}: {e}"
            )

            log.error(
                f"EmbeddingService failed: {self._error}",
                exc_info=True,
            )


# ═══════════════════════════════════════════════════════════════
# Rerank Service
# ═══════════════════════════════════════════════════════════════

class RerankService:
    """
    CrossEncoder reranking layer.
    """

    def __init__(self) -> None:

        self._model = None

        self._ready = False

        self._error: Optional[str] = None

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def error(self) -> Optional[str]:
        return self._error

    async def initialize(self) -> None:

        loop = asyncio.get_event_loop()

        await loop.run_in_executor(
            None,
            self._load_model,
        )

    def rerank(
        self,
        query: str,
        passages: List[str],
        top_k: int = 5,
    ) -> List[int]:

        if not passages:
            return []

        if not self._model:

            return list(
                range(min(top_k, len(passages)))
            )

        try:

            scores = self._model.predict(
                [(query, p) for p in passages]
            )

            ranked_indices = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True,
            )

            return ranked_indices[:top_k]

        except Exception as e:

            log.warning(
                f"Reranking skipped: {e}"
            )

            return list(
                range(min(top_k, len(passages)))
            )

    # ═══════════════════════════════════════════════════════════
    # Internal Loader
    # ═══════════════════════════════════════════════════════════

    def _load_model(self) -> None:

        _patch_pillow_if_needed()

        try:

            from sentence_transformers.cross_encoder import (
                CrossEncoder,
            )

            self._model = CrossEncoder(
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
                device="cpu",
            )

            self._ready = True
            self._error = None

            log.info(
                "RerankService READY"
            )

        except Exception as e:

            self._ready = False

            self._error = (
                f"{type(e).__name__}: {e}"
            )

            log.warning(
                f"RerankService unavailable: {self._error}"
            )