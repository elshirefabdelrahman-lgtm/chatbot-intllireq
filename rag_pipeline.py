"""
IntelliReq AI — rag/rag_pipeline.py

Full RAG orchestration:
  INGEST:  file → extract → chunk → embed → FAISS
  CHAT:    query → analyze intent → embed → FAISS → rerank → LLM
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Callable, Dict, List, Optional

from core.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    RETRIEVAL_TOP_K,
    RERANK_TOP_K,
)

log = logging.getLogger("intellireq.pipeline")


class RAGPipeline:
    """
    Wires EmbeddingService + VectorStore + RerankService + LLMService.
    """

    def __init__(
        self,
        embed_svc,
        vector_store,
        reranker=None,
    ) -> None:

        self._embed = embed_svc
        self._store = vector_store
        self._reranker = reranker

    # ════════════════════════════════════════════════════════
    # INGEST
    # ════════════════════════════════════════════════════════
    async def ingest_document(
        self,
        file_path: str,
        document_id: str,
        on_progress: Optional[Callable[[str, float], Any]] = None,
    ) -> Dict[str, Any]:

        if not self._embed.is_ready:
            raise RuntimeError(
                f"Cannot ingest: EmbeddingService not ready. {self._embed.error}"
            )

        if not self._store.is_ready:
            raise RuntimeError("Cannot ingest: VectorStore not ready")

        loop = asyncio.get_event_loop()

        async def prog(stage: str, pct: float) -> None:

            log.info(f"[{document_id}] {stage} {int(pct * 100)}%")

            if on_progress:
                await on_progress(stage, pct)

        # 1. Extract
        await prog("extracting", 0.10)

        from utils.file_parser import extract_text, clean_text
        from pathlib import Path

        raw = await loop.run_in_executor(
            None,
            extract_text,
            file_path,
        )

        text = clean_text(raw)

        if not text.strip():
            raise ValueError(
                f"No text extracted from {Path(file_path).name}"
            )

        log.info(f"[{document_id}] {len(text):,} chars extracted")

        # 2. Chunk
        await prog("chunking", 0.28)

        from utils.chunker import chunk_text

        chunks = chunk_text(
            text,
            document_id=document_id,
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP,
        )

        if not chunks:
            raise ValueError(
                f"No chunks produced for {document_id}"
            )

        log.info(f"[{document_id}] {len(chunks)} chunks")

        # 3. Embed
        await prog("embedding", 0.55)

        texts = [c.text for c in chunks]

        vecs = await loop.run_in_executor(
            None,
            self._embed.encode,
            texts,
        )

        log.info(f"[{document_id}] Embeddings shape: {vecs.shape}")

        # 4. Store in FAISS
        await prog("indexing", 0.80)

        metadata = [
            {
                "chunk_id": c.chunk_id,
                "text": c.text,
                "document_id": c.document_id,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
            }
            for c in chunks
        ]

        self._store.add_chunks(
            vecs,
            metadata,
        )

        await prog("complete", 1.0)

        result = {
            "chunks": len(chunks),
            "chars": len(text),
            "document_id": document_id,
        }

        log.info(f"Ingest complete: {result}")

        return result

    # ════════════════════════════════════════════════════════
    # RETRIEVE
    # Compatibility layer for old chat_routes.py
    # ════════════════════════════════════════════════════════
    async def retrieve(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:

        if not self._embed.is_ready:
            raise RuntimeError(
                f"EmbeddingService not ready: {self._embed.error}"
            )

        if getattr(self._store, "total_vectors", 0) <= 0:
            log.warning("FAISS index empty")
            return []

        loop = asyncio.get_event_loop()

        query_vector = await loop.run_in_executor(
            None,
            self._embed.encode_single,
            query,
        )

        retrieval_k = top_k or RETRIEVAL_TOP_K

        fetch_k = (
            retrieval_k * 2
            if (self._reranker and self._reranker.is_ready)
            else retrieval_k
        )

        candidates = self._store.search(
            query_vector,
            top_k=fetch_k,
            document_ids=document_ids,
        )

        if not candidates:
            return []

        # ─────────────────────────────────────────────
        # RERANK
        # ─────────────────────────────────────────────
        if self._reranker and self._reranker.is_ready:

            metas = [m for m, _ in candidates]
            scores = [s for _, s in candidates]
            texts = [m["text"] for m in metas]

            ranked_idxs = await loop.run_in_executor(
                None,
                self._reranker.rerank,
                query,
                texts,
                retrieval_k,
            )

            final_chunks = [
                {
                    **metas[i],
                    "score": float(scores[i]),
                }
                for i in ranked_idxs
            ]

        else:

            sorted_chunks = sorted(
                candidates,
                key=lambda x: x[1],
                reverse=True,
            )

            final_chunks = [
                {
                    **meta,
                    "score": float(score),
                }
                for meta, score in sorted_chunks[:retrieval_k]
            ]

        log.info(
            f"Retrieved {len(final_chunks)} chunk(s)"
        )

        return final_chunks

    # ════════════════════════════════════════════════════════
    # GENERATE
    # Compatibility layer for old chat_routes.py
    # ════════════════════════════════════════════════════════
    async def generate(
        self,
        query: str,
        context_chunks: Optional[List[Dict[str, Any]]] = None,
        intent: str = "general",
    ) -> str:

        from services.llm_service import generate

        response = await generate(
            query=query,
            context_chunks=context_chunks or [],
            intent=intent,
        )

        return response

    # ════════════════════════════════════════════════════════
    # CHAT
    # ════════════════════════════════════════════════════════
    async def chat(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        top_k_override: Optional[int] = None,
    ) -> Dict[str, Any]:

        if not self._embed.is_ready:
            raise RuntimeError(
                f"EmbeddingService not ready: {self._embed.error}"
            )

        # 1. Intent Analysis
        from rag.intent_analyzer import analyze_query

        analysis = analyze_query(query)

        log.info(
            f"Query intent: {analysis.intent_label}"
        )

        top_k = (
            top_k_override
            or analysis.retrieval_top_k
        )

        # 2. Retrieve
        chunks = await self.retrieve(
            query=analysis.expanded_query,
            document_ids=document_ids,
            top_k=top_k,
        )

        # 3. Confidence
        if chunks:

            avg_score = (
                sum(c["score"] for c in chunks)
                / len(chunks)
            )

            confidence = round(
                min(max(float(avg_score), 0.0), 1.0),
                4,
            )

        else:
            confidence = 0.0

        # 4. Generate using LLM
        answer = await self.generate(
            query=query,
            context_chunks=chunks,
            intent=analysis.intent_label,
        )

        # 5. Extract requirement refs
        ref_ids = list(
            set(
                re.findall(
                    r"\bREQ-\d{3,6}\b",
                    answer,
                )
            )
        )

        # 6. Reasoning
        if chunks:

            doc_ids = list(
                {
                    c.get("document_id", "?")
                    for c in chunks
                }
            )

            reasoning = (
                f"Retrieved {len(chunks)} relevant chunk(s) "
                f"from {doc_ids}. "
                f"Intent={analysis.intent_label}. "
                f"Confidence={confidence:.3f}"
            )

        else:

            reasoning = (
                "No relevant chunks retrieved from vector database."
            )

        return {
            "intent": analysis.intent_label,
            "final_answer": answer,
            "confidence_score": confidence,
            "chunks": chunks,
            "referenced_requirements": ref_ids,
            "reasoning_summary": reasoning,
            "retrieval_count": len(chunks),
        }