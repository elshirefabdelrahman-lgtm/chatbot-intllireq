"""
IntelliReq AI — models/schemas.py
Production-grade Pydantic v2 schemas
Fully aligned with:
- FastAPI routes
- Upload pipeline
- RAG system
- Analytics engine
- Traceability engine
- Health monitoring
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class IntelliReqBaseModel(BaseModel):
    """
    Shared base model for all schemas.
    Fixes:
    - Pydantic v2 protected namespace warnings
    - safer serialization
    - compatibility with FastAPI response_model
    """

    model_config = ConfigDict(
        protected_namespaces=(),
        populate_by_name=True,
        arbitrary_types_allowed=True,
        validate_assignment=True,
        extra="ignore",
    )


# ═══════════════════════════════════════════════════════════════
# Chat
# ═══════════════════════════════════════════════════════════════

class ChatRequest(IntelliReqBaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Engineer's question",
    )

    session_id: Optional[str] = Field(
        default=None,
        description="Conversation session ID",
    )

    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Restrict retrieval to these document IDs",
    )

    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=30,
        description="Override retrieval top-k",
    )


class RetrievedChunk(IntelliReqBaseModel):
    document_id: str
    chunk_index: int
    text_preview: str
    score: float


class ChatResponse(IntelliReqBaseModel):
    id: str
    query: str
    intent: str
    final_answer: str
    confidence_score: float

    retrieved_chunks: List[RetrievedChunk] = []

    referenced_requirements: List[str] = []

    reasoning_summary: str

    model_used: str

    retrieval_count: int

    processing_time_ms: int

    timestamp: str = Field(default_factory=_now)


# ═══════════════════════════════════════════════════════════════
# Upload
# ═══════════════════════════════════════════════════════════════

class UploadedDocument(IntelliReqBaseModel):
    """
    Main uploaded document entity.
    REQUIRED by upload_routes.py
    """

    id: str

    file_name: str

    original_name: Optional[str] = None

    file_path: str

    file_type: str

    file_size: int

    status: str = "uploaded"

    upload_progress: float = 1.0

    processing_progress: float = 0.0

    requirements_found: int = 0

    chunks_indexed: int = 0

    vectorized: bool = False

    indexed: bool = False

    uploaded_by: Optional[str] = None

    error_message: Optional[str] = None

    created_at: str = Field(default_factory=_now)

    updated_at: str = Field(default_factory=_now)


class UploadResponse(IntelliReqBaseModel):
    id: str

    file_name: str

    file_size: int

    file_type: str

    status: str

    upload_progress: float = 1.0

    processing_progress: float = 0.0

    requirements_found: int = 0

    chunks_indexed: int = 0

    error_message: Optional[str] = None

    upload_time: str = Field(default_factory=_now)


class UploadStatusResponse(IntelliReqBaseModel):
    id: str

    status: str

    processing_progress: float

    requirements_found: int

    chunks_indexed: int

    error_message: Optional[str] = None


# ═══════════════════════════════════════════════════════════════
# Health
# ═══════════════════════════════════════════════════════════════

class SubsystemStatus(IntelliReqBaseModel):
    ready: bool
    detail: str


class HealthResponse(IntelliReqBaseModel):
    status: str

    version: str = "1.0.0"

    timestamp: str = Field(default_factory=_now)

    subsystems: Dict[str, SubsystemStatus]

    startup_log: List[str]


class AIStatusResponse(IntelliReqBaseModel):
    service: str = "IntelliReq AI"

    status: str

    timestamp: str = Field(default_factory=_now)

    embedding_ready: bool

    embedding_dim: int

    faiss_vectors: int

    faiss_documents: int

    reranker_ready: bool

    groq_configured: bool

    groq_model: str

    total_requirements: int

    total_documents: int


# ═══════════════════════════════════════════════════════════════
# Requirements
# ═══════════════════════════════════════════════════════════════

class RequirementOut(IntelliReqBaseModel):
    id: str

    title: str

    description: str

    category: str

    status: str

    priority: str

    ai_confidence: float

    has_conflict: bool = False

    is_ambiguous: bool = False

    is_missing_info: bool = False

    source_document: str

    linked_test_ids: List[str] = []

    conflicting_req_ids: List[str] = []

    rewrite_suggestion: Optional[str] = None

    created_at: str = Field(default_factory=_now)

    updated_at: str = Field(default_factory=_now)


class RequirementsListResponse(IntelliReqBaseModel):
    items: List[RequirementOut]

    total: int

    offset: int

    limit: int


# ═══════════════════════════════════════════════════════════════
# Requirement AI Actions
# ═══════════════════════════════════════════════════════════════

class AnalyzeRequest(IntelliReqBaseModel):
    document_id: str


class AnalyzeResponse(IntelliReqBaseModel):
    document_id: str

    status: str

    requirements_found: int

    conflicts_detected: int

    ambiguities_detected: int

    test_cases_generated: int

    ai_confidence: float

    processing_time_ms: int

    requirements: List[RequirementOut]


class RewriteRequest(IntelliReqBaseModel):
    requirement_id: str

    text: str


class RewriteResponse(IntelliReqBaseModel):
    requirement_id: str

    original: str

    suggestion: str

    improvement_notes: List[str]

    confidence: float


# ═══════════════════════════════════════════════════════════════
# Test Cases
# ═══════════════════════════════════════════════════════════════

class TestCase(IntelliReqBaseModel):
    id: str

    title: str

    description: str

    expected_result: str

    priority: str = "Medium"

    requirement_id: Optional[str] = None

    created_at: str = Field(default_factory=_now)


class TestCaseRequest(IntelliReqBaseModel):
    requirement_id: str

    requirement_text: str

    count: int = Field(default=3, ge=1, le=20)


# ═══════════════════════════════════════════════════════════════
# Traceability
# ═══════════════════════════════════════════════════════════════

class TraceabilityNode(IntelliReqBaseModel):
    requirement_id: str

    test_case_ids: List[str] = []

    child_requirement_ids: List[str] = []

    parent_requirement_ids: List[str] = []

    verification_status: str = "Pending"

    coverage_percent: float = 0.0


class TraceabilityResponse(IntelliReqBaseModel):
    nodes: List[TraceabilityNode]

    total_requirements: int

    coverage_percent: float

    verified_count: int

    pending_count: int


# ═══════════════════════════════════════════════════════════════
# Analytics
# ═══════════════════════════════════════════════════════════════

class AnalyticsResponse(IntelliReqBaseModel):
    total_requirements: int

    approved_requirements: int

    pending_requirements: int

    conflicts_detected: int

    ambiguities_detected: int

    missing_info_count: int

    average_confidence: float

    quality_score: float

    category_breakdown: Dict[str, int]

    priority_breakdown: Dict[str, int]

    compliance_scores: Dict[str, float]


# ═══════════════════════════════════════════════════════════════
# Generic API Responses
# ═══════════════════════════════════════════════════════════════

class SuccessResponse(IntelliReqBaseModel):
    success: bool = True

    message: str

    timestamp: str = Field(default_factory=_now)


class ErrorResponse(IntelliReqBaseModel):
    success: bool = False

    error: str

    detail: Optional[str] = None

    timestamp: str = Field(default_factory=_now)