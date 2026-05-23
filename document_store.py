"""
IntelliReq AI — services/document_store.py
Persistent JSON-backed registry for:
- uploaded documents
- extracted requirements
- analytics
- traceability metadata

Safe for FastAPI + Pydantic v2
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional, Any

from core.config import (
    DOC_REGISTRY_FILE,
    VECTOR_DB_DIR,
)

log = logging.getLogger("intellireq.document_store")


# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ═══════════════════════════════════════════════════════════════
# Document Store
# ═══════════════════════════════════════════════════════════════

class DocumentStore:
    """
    Central registry for all uploaded documents and requirements.

    Features:
    - persistent JSON storage
    - thread-safe writes
    - analytics aggregation
    - requirement indexing
    - FastAPI singleton-compatible
    """

    def __init__(self) -> None:
        self._docs: Dict[str, dict] = {}
        self._reqs: Dict[str, List[dict]] = {}

        self._lock = Lock()

        self._load()

    # ═══════════════════════════════════════════════════════════
    # Documents
    # ═══════════════════════════════════════════════════════════

    def register_document(
        self,
        file_name: str,
        file_path: str,
        file_size: int,
    ) -> str:

        doc_id = str(uuid.uuid4())[:8]

        file_ext = Path(file_name).suffix.lstrip(".").upper()

        with self._lock:

            self._docs[doc_id] = {
                "id": doc_id,
                "file_name": file_name,
                "original_name": file_name,
                "file_path": str(file_path),
                "file_size": file_size,
                "file_type": file_ext,

                "status": "processing",

                "upload_progress": 1.0,
                "processing_progress": 0.0,

                "requirements_found": 0,
                "chunks_indexed": 0,

                "vectorized": False,
                "indexed": False,

                "error_message": None,

                "upload_time": _now(),
                "created_at": _now(),
                "updated_at": _now(),
            }

            self._save()

        log.info(f"Registered document [{doc_id}] -> {file_name}")

        return doc_id

    def update_document(
        self,
        doc_id: str,
        **kwargs,
    ) -> bool:

        with self._lock:

            if doc_id not in self._docs:
                return False

            kwargs["updated_at"] = _now()

            self._docs[doc_id].update(kwargs)

            self._save()

        return True

    def get_document(self, doc_id: str) -> Optional[dict]:
        return self._docs.get(doc_id)

    def all_documents(self) -> List[dict]:
        return list(self._docs.values())

    def total_documents(self) -> int:
        return len(self._docs)

    def delete_document(self, doc_id: str) -> bool:

        with self._lock:

            removed = bool(self._docs.pop(doc_id, None))

            self._reqs.pop(doc_id, None)

            if removed:
                self._save()
                log.info(f"Deleted document [{doc_id}]")

        return removed

    # ═══════════════════════════════════════════════════════════
    # Requirements
    # ═══════════════════════════════════════════════════════════

    def save_requirements(
        self,
        doc_id: str,
        reqs: list,
    ) -> None:

        serialized: List[dict] = []

        for r in reqs:

            try:
                if hasattr(r, "model_dump"):
                    serialized.append(r.model_dump(mode="json"))

                elif isinstance(r, dict):
                    serialized.append(r)

            except Exception as e:
                log.warning(f"Requirement serialization failed: {e}")

        with self._lock:

            self._reqs[doc_id] = serialized

            if doc_id in self._docs:
                self._docs[doc_id]["requirements_found"] = len(serialized)
                self._docs[doc_id]["updated_at"] = _now()

            self._save()

        log.info(
            f"Saved {len(serialized)} requirements for document [{doc_id}]"
        )

    def get_requirements(
        self,
        doc_id: Optional[str] = None,
        category: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 200,
        offset: int = 0,
    ) -> List[dict]:

        if doc_id:
            all_r = list(self._reqs.get(doc_id, []))
        else:
            all_r = [
                r
                for bucket in self._reqs.values()
                for r in bucket
            ]

        # category filter
        if category and category not in ("All", ""):
            all_r = [
                r for r in all_r
                if r.get("category") == category
            ]

        # status filter
        if status and status not in ("All", ""):
            all_r = [
                r for r in all_r
                if r.get("status") == status
            ]

        return all_r[offset: offset + limit]

    def total_requirements(self) -> int:
        return sum(len(v) for v in self._reqs.values())

    def get_requirement_by_id(
        self,
        req_id: str,
    ) -> Optional[dict]:

        for bucket in self._reqs.values():

            for req in bucket:

                if req.get("id") == req_id:
                    return req

        return None

    # ═══════════════════════════════════════════════════════════
    # Analytics
    # ═══════════════════════════════════════════════════════════

    def analytics_summary(self) -> dict:

        all_r = self.get_requirements(limit=999999)

        total = len(all_r)

        category_map: Dict[str, int] = {}
        priority_map: Dict[str, int] = {}

        for r in all_r:

            category = r.get("category", "Unknown")
            priority = r.get("priority", "Unknown")

            category_map[category] = (
                category_map.get(category, 0) + 1
            )

            priority_map[priority] = (
                priority_map.get(priority, 0) + 1
            )

        avg_conf = round(
            sum(r.get("ai_confidence", 0) for r in all_r)
            / max(total, 1),
            3,
        )

        return {
            "total_requirements": total,

            "approved_requirements":
                sum(
                    1 for r in all_r
                    if r.get("status") == "Approved"
                ),

            "pending_requirements":
                sum(
                    1 for r in all_r
                    if r.get("status") == "Pending"
                ),

            "conflicts_detected":
                sum(
                    1 for r in all_r
                    if r.get("has_conflict")
                ),

            "ambiguities_detected":
                sum(
                    1 for r in all_r
                    if r.get("is_ambiguous")
                ),

            "missing_info_count":
                sum(
                    1 for r in all_r
                    if r.get("is_missing_info")
                ),

            "documents_count":
                len(self._docs),

            "average_confidence":
                avg_conf,

            "category_breakdown":
                category_map,

            "priority_breakdown":
                priority_map,
        }

    # ═══════════════════════════════════════════════════════════
    # Persistence
    # ═══════════════════════════════════════════════════════════

    def _save(self) -> None:

        try:
            VECTOR_DB_DIR.mkdir(
                parents=True,
                exist_ok=True,
            )

            payload = {
                "documents": self._docs,
                "requirements": self._reqs,
            }

            DOC_REGISTRY_FILE.write_text(
                json.dumps(
                    payload,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                ),
                encoding="utf-8",
            )

        except Exception as e:
            log.error(f"DocumentStore save failed: {e}")

    def _load(self) -> None:

        try:

            if not DOC_REGISTRY_FILE.is_file():
                return

            data = json.loads(
                DOC_REGISTRY_FILE.read_text(
                    encoding="utf-8"
                )
            )

            self._docs = data.get("documents", {})
            self._reqs = data.get("requirements", {})

            log.info(
                "DocumentStore loaded | "
                f"docs={len(self._docs)} | "
                f"requirements={self.total_requirements()}"
            )

        except Exception as e:
            log.warning(
                f"DocumentStore load failed (fresh start): {e}"
            )


# ═══════════════════════════════════════════════════════════════
# Global Singleton
# ═══════════════════════════════════════════════════════════════

document_store = DocumentStore()