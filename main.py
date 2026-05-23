"""
══════════════════════════════════════════════════════════════
IntelliReq AI — main.py
Production-Grade FastAPI Backend Entry Point
══════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# ─────────────────────────────────────────────────────────────
# ENV
# ─────────────────────────────────────────────────────────────
load_dotenv()

# ─────────────────────────────────────────────────────────────
# CORE CONFIG
# ─────────────────────────────────────────────────────────────
from core.config import (
    API_HOST,
    API_PORT,
    DEBUG_MODE,
    UPLOAD_DIR,
    VECTOR_DB_DIR,
)

# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────
from utils.logging_setup import (
    setup_logging,
    setup_logger,
)

# Initialize global logging system
setup_logging(DEBUG_MODE)

# Create named logger
logger = setup_logger("intellireq.main")

# ─────────────────────────────────────────────────────────────
# ROUTERS
# ─────────────────────────────────────────────────────────────
from api.routes.chat_routes import router as chat_router
from api.routes.upload_routes import router as upload_router
from api.routes.analytics_routes import router as analytics_router
from api.routes.requirements_routes import router as requirements_router
from api.routes.traceability_routes import router as traceability_router
from api.routes.health_routes import router as health_router

# ─────────────────────────────────────────────────────────────
# SERVICES
# ─────────────────────────────────────────────────────────────
from rag.embedding_service import EmbeddingService
from rag.reranker import RerankService
from rag.rag_pipeline import RAGPipeline

from services.vector_store import VectorStore
from services.document_store import DocumentStore
from services.websocket_manager import websocket_manager

# ─────────────────────────────────────────────────────────────
# CREATE STORAGE DIRECTORIES
# ─────────────────────────────────────────────────────────────
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# WEBSOCKET HEARTBEAT
# ─────────────────────────────────────────────────────────────
async def websocket_heartbeat():

    """
    Broadcast backend heartbeat every 30 seconds
    to all connected clients.
    """

    while True:

        try:
            await asyncio.sleep(30)

            await websocket_manager.broadcast({
                "type": "heartbeat",
                "payload": {
                    "service": "IntelliReq AI",
                    "status": "online",
                }
            })

        except asyncio.CancelledError:
            logger.info("🛑 WebSocket heartbeat stopped")
            break

        except Exception as e:
            logger.error(
                f"Heartbeat error: {e}",
                exc_info=True
            )

# ─────────────────────────────────────────────────────────────
# FASTAPI LIFESPAN
# ─────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("🚀 IntelliReq AI Backend starting...")

    app.state.system_status = "starting"

    heartbeat_task = None

    try:

        # ════════════════════════════════════════════════════
        # 1. EMBEDDING SERVICE
        # ════════════════════════════════════════════════════
        logger.info("Loading embedding service...")

        embedding_service = EmbeddingService()
        await embedding_service.initialize()

        app.state.embedding_service = embedding_service

        logger.info("✅ Embedding service initialized")

        # ════════════════════════════════════════════════════
        # 2. VECTOR STORE
        # ════════════════════════════════════════════════════
        logger.info("Initializing vector store...")

        vector_store = VectorStore()
        await vector_store.initialize()

        app.state.vector_store = vector_store

        logger.info(
            f"✅ Vector store ready "
            f"({vector_store.total_vectors} vectors)"
        )

        # ════════════════════════════════════════════════════
        # 3. RERANKER
        # ════════════════════════════════════════════════════
        logger.info("Loading reranker...")

        reranker = None

        try:

            reranker = RerankService()
            await reranker.initialize()

            logger.info("✅ Reranker initialized")

        except Exception as rerank_error:

            logger.warning(
                f"⚠️ Reranker unavailable: {rerank_error}"
            )

            reranker = None

        app.state.reranker = reranker

        # ════════════════════════════════════════════════════
        # 4. DOCUMENT STORE
        # ════════════════════════════════════════════════════
        logger.info("Initializing document store...")

        document_store = DocumentStore()

        app.state.document_store = document_store

        logger.info("✅ Document store initialized")

        # ════════════════════════════════════════════════════
        # 5. RAG PIPELINE
        # ════════════════════════════════════════════════════
        logger.info("Building RAG pipeline...")

        rag_pipeline = RAGPipeline(
            embed_svc=embedding_service,
            vector_store=vector_store,
            reranker=reranker,
        )

        app.state.rag_pipeline = rag_pipeline

        logger.info("✅ RAG pipeline initialized")

        # ════════════════════════════════════════════════════
        # 6. WEBSOCKET MANAGER
        # ════════════════════════════════════════════════════
        app.state.websocket_manager = websocket_manager

        logger.info("✅ WebSocket manager initialized")

        # ════════════════════════════════════════════════════
        # SYSTEM READY
        # ════════════════════════════════════════════════════
        app.state.system_status = "online"

        logger.info("══════════════════════════════════════")
        logger.info("✅ IntelliReq AI Backend READY")
        logger.info("══════════════════════════════════════")

        # ── Start heartbeat ────────────────────────────────
        heartbeat_task = asyncio.create_task(
            websocket_heartbeat()
        )

    except Exception as e:

        logger.error(
            f"❌ Backend startup failed: {e}",
            exc_info=True
        )

        app.state.system_status = "degraded"

    # ───────────────────────────────────────────────────────
    # APP RUNNING
    # ───────────────────────────────────────────────────────
    try:
        yield

    finally:

        logger.info("🛑 IntelliReq AI shutting down...")

        if heartbeat_task:

            heartbeat_task.cancel()

            try:
                await heartbeat_task

            except asyncio.CancelledError:
                pass

        logger.info("✅ Shutdown complete")

# ─────────────────────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="IntelliReq AI Backend",
    version="1.0.0",
    lifespan=lifespan,
)

# ─────────────────────────────────────────────────────────────
# CORS
# ─────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────
# STATIC FILES
# ─────────────────────────────────────────────────────────────
app.mount(
    "/uploads",
    StaticFiles(directory=str(UPLOAD_DIR)),
    name="uploads",
)

# ─────────────────────────────────────────────────────────────
# ROUTERS
# ─────────────────────────────────────────────────────────────
app.include_router(health_router)
app.include_router(upload_router)
app.include_router(chat_router)
app.include_router(analytics_router)
app.include_router(requirements_router)
app.include_router(traceability_router)

# ─────────────────────────────────────────────────────────────
# ROOT
# ─────────────────────────────────────────────────────────────
@app.get("/")
async def root():

    return {
        "service": "IntelliReq AI Backend",
        "status": getattr(app.state, "system_status", "unknown"),
        "docs": "/docs",
        "websocket": "/ws/live",
    }

# ─────────────────────────────────────────────────────────────
# WEBSOCKET ENDPOINT
# ─────────────────────────────────────────────────────────────
@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket):

    logger.info("⚡ Incoming WebSocket connection")

    try:

        await websocket_manager.handle(websocket)

    except Exception as e:

        logger.error(
            f"WebSocket error: {e}",
            exc_info=True
        )

    finally:

        logger.info("❌ WebSocket disconnected")

# ─────────────────────────────────────────────────────────────
# HEALTH CHECK
# ─────────────────────────────────────────────────────────────
@app.get("/healthz")
async def healthz():

    vector_store = getattr(app.state, "vector_store", None)

    return {
        "status": getattr(app.state, "system_status", "unknown"),

        "embedding_service": bool(
            getattr(app.state, "embedding_service", None)
        ),

        "vector_store": bool(vector_store),

        "reranker": bool(
            getattr(app.state, "reranker", None)
        ),

        "rag_pipeline": bool(
            getattr(app.state, "rag_pipeline", None)
        ),

        "documents_indexed": (
            vector_store.total_vectors
            if vector_store else 0
        ),
    }

# ─────────────────────────────────────────────────────────────
# LOCAL RUN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "main:app",
        host=API_HOST,
        port=API_PORT,
        reload=DEBUG_MODE,
        log_level="info",
    )