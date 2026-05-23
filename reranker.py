"""IntelliReq AI — rag/reranker.py"""
from __future__ import annotations
import asyncio, logging, os
from pathlib import Path
from typing import List, Optional

log = logging.getLogger("intellireq.reranker")


class RerankService:
    def __init__(self) -> None:
        self._model = None
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    async def initialize(self) -> None:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load)

    def rerank(self, query: str, passages: List[str], top_k: int = 5) -> List[int]:
        if not self._model or not passages:
            return list(range(min(top_k, len(passages))))
        try:
            scores = self._model.predict([(query, p) for p in passages])
            return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        except Exception as e:
            log.warning(f"Rerank failed, using original order: {e}")
            return list(range(min(top_k, len(passages))))

    def _load(self) -> None:
        from core.config import EMBEDDING_MODEL_PATH
        try:
            from sentence_transformers.cross_encoder import CrossEncoder
            rr_dir = EMBEDDING_MODEL_PATH.parent / "ms-marco-MiniLM-L-6-v2"
            if (rr_dir / "config.json").is_file():
                src = rr_dir.resolve().as_posix()
            else:
                os.environ.pop("TRANSFORMERS_OFFLINE", None)
                src = "cross-encoder/ms-marco-MiniLM-L-6-v2"
            self._model = CrossEncoder(src)
            self._ready = True
            log.info(f"✅ RerankService ready: {src}")
        except Exception as e:
            log.info(f"RerankService not loaded (optional): {e}")