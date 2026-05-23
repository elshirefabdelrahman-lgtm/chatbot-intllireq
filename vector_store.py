"""IntelliReq AI — services/vector_store.py"""
from __future__ import annotations
import asyncio, logging, pickle
from typing import Dict, List, Optional, Tuple
import numpy as np
from core.config import FAISS_INDEX_FILE, FAISS_META_FILE, VECTOR_DB_DIR, EMBEDDING_DIM

log = logging.getLogger("intellireq.vectorstore")


class VectorStore:
    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self._dim   = dim
        self._index = None
        self._meta: List[Dict] = []
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready and self._index is not None

    @property
    def total_vectors(self) -> int:
        return int(self._index.ntotal) if self._index else 0

    async def initialize(self) -> None:
        VECTOR_DB_DIR.mkdir(exist_ok=True)
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_or_create)

    def add_chunks(self, embeddings: np.ndarray, metadata: List[Dict]) -> None:
        if not self.is_ready:
            raise RuntimeError("VectorStore not ready")
        emb = np.asarray(embeddings, dtype="float32")
        if emb.ndim != 2 or emb.shape[1] != self._dim:
            raise ValueError(f"Shape mismatch: got {emb.shape}, expected (N,{self._dim})")
        if len(metadata) != len(emb):
            raise ValueError("embeddings/metadata length mismatch")
        self._index.add(emb)
        self._meta.extend(metadata)
        self._persist()
        log.info(f"VectorStore +{len(emb)} → total={self.total_vectors}")

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 8,
        document_ids: Optional[List[str]] = None,
    ) -> List[Tuple[Dict, float]]:
        if not self.is_ready:
            raise RuntimeError("VectorStore not ready")
        if self.total_vectors == 0:
            log.warning("FAISS index is empty — no documents indexed yet")
            return []
        q = np.asarray(query_vec, dtype="float32").reshape(1, -1)
        fetch = min(top_k * 3, self.total_vectors)
        scores, indices = self._index.search(q, fetch)
        results = []
        for raw_idx, score in zip(indices[0], scores[0]):
            idx = int(raw_idx)
            if idx < 0 or idx >= len(self._meta):
                continue
            meta = self._meta[idx]
            if document_ids and meta.get("document_id") not in document_ids:
                continue
            results.append((meta, float(score)))
            if len(results) >= top_k:
                break
        log.info(f"FAISS search → {len(results)} results (top={results[0][1]:.4f if results else 0:.4f})")
        return results

    def delete_document(self, document_id: str) -> int:
        if not self.is_ready:
            return 0
        import faiss
        keep = [i for i, m in enumerate(self._meta) if m.get("document_id") != document_id]
        removed = len(self._meta) - len(keep)
        if removed == 0:
            return 0
        kept_vecs = (
            np.vstack([self._index.reconstruct(i) for i in keep]).astype("float32")
            if keep else np.empty((0, self._dim), dtype="float32")
        )
        self._index = faiss.IndexFlatIP(self._dim)
        if len(kept_vecs):
            self._index.add(kept_vecs)
        self._meta = [self._meta[i] for i in keep]
        self._persist()
        log.info(f"Deleted {removed} vectors for [{document_id}]")
        return removed

    def get_stats(self) -> Dict:
        return {
            "total_vectors": self.total_vectors,
            "documents_indexed": len({m.get("document_id") for m in self._meta}),
            "dimension": self._dim,
            "ready": self._ready,
        }

    def _load_or_create(self) -> None:
        try:
            import faiss
            if FAISS_INDEX_FILE.is_file() and FAISS_META_FILE.is_file():
                self._index = faiss.read_index(str(FAISS_INDEX_FILE))
                with open(FAISS_META_FILE, "rb") as f:
                    self._meta = pickle.load(f)
                self._dim = self._index.d
                log.info(f"✅ FAISS loaded: {self._index.ntotal} vectors, dim={self._dim}")
            else:
                self._index = faiss.IndexFlatIP(self._dim)
                log.info(f"✅ FAISS created (empty), dim={self._dim}")
            self._ready = True
        except ImportError:
            log.error("faiss-cpu not installed. Run: pip install faiss-cpu")
        except Exception as e:
            log.error(f"VectorStore init failed: {e}", exc_info=True)

    def _persist(self) -> None:
        try:
            import faiss
            faiss.write_index(self._index, str(FAISS_INDEX_FILE))
            with open(FAISS_META_FILE, "wb") as f:
                pickle.dump(self._meta, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            log.error(f"FAISS persist FAILED: {e}")