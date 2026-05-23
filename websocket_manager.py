"""
IntelliReq AI — services/websocket_manager.py

Production-grade realtime WebSocket manager.

Features:
✔ Stable FastAPI websocket lifecycle
✔ Flutter reconnect-safe handshake
✔ Thread-safe connection storage
✔ Broadcast support
✔ Upload progress events
✔ AI engine heartbeat
✔ Graceful disconnect handling
✔ Singleton export for main.py
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional

from fastapi import WebSocket, WebSocketDisconnect

log = logging.getLogger("intellireq.websocket")


# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ═══════════════════════════════════════════════════════════════
# WebSocket Manager
# ═══════════════════════════════════════════════════════════════

class WebSocketManager:
    """
    Central realtime communication manager.
    """

    def __init__(self) -> None:

        self._connections: Dict[str, WebSocket] = {}

        self._metadata: Dict[str, dict] = {}

        self._lock = asyncio.Lock()

    # ═══════════════════════════════════════════════════════════
    # Properties
    # ═══════════════════════════════════════════════════════════

    @property
    def connected_count(self) -> int:
        return len(self._connections)

    @property
    def active_connections(self) -> Dict[str, WebSocket]:
        return self._connections

    # ═══════════════════════════════════════════════════════════
    # Main Handler
    # ═══════════════════════════════════════════════════════════

    async def handle(
        self,
        websocket: WebSocket,
    ) -> None:
        """
        Main websocket lifecycle handler.
        """

        connection_id = await self._connect(websocket)

        try:

            while True:

                raw = await websocket.receive_text()

                try:
                    payload = json.loads(raw)

                except Exception:
                    payload = {"type": "raw"}

                event_type = payload.get("type")

                # ───────────────────────────────────────────
                # Ping / Pong
                # ───────────────────────────────────────────

                if event_type == "ping":

                    await self._send_json(
                        websocket,
                        {
                            "type": "pong",
                            "timestamp": _now(),
                        },
                    )

                # ───────────────────────────────────────────
                # Heartbeat request
                # ───────────────────────────────────────────

                elif event_type == "heartbeat":

                    await self.heartbeat()

                await asyncio.sleep(0)

        except WebSocketDisconnect:

            log.info(
                f"WebSocket disconnected normally: {connection_id}"
            )

        except Exception as e:

            log.warning(
                f"WebSocket [{connection_id}] closed unexpectedly: "
                f"{type(e).__name__}: {e}"
            )

        finally:

            await self._disconnect(connection_id)

    # ═══════════════════════════════════════════════════════════
    # Connection Management
    # ═══════════════════════════════════════════════════════════

    async def _connect(
        self,
        websocket: WebSocket,
    ) -> str:

        await websocket.accept()

        connection_id = f"ws_{id(websocket)}"

        async with self._lock:

            self._connections[connection_id] = websocket

            self._metadata[connection_id] = {
                "connected_at": _now(),
            }

        log.info(
            f"WebSocket connected: {connection_id} "
            f"[total={len(self._connections)}]"
        )

        # Important for Flutter realtime stability
        await self._send_json(
            websocket,
            {
                "type": "aiEngineStatus",
                "payload": {
                    "online": True,
                    "connection_id": connection_id,
                },
                "message": "IntelliReq AI engine connected",
                "timestamp": _now(),
            },
        )

        return connection_id

    async def _disconnect(
        self,
        connection_id: str,
    ) -> None:

        async with self._lock:

            self._connections.pop(connection_id, None)

            self._metadata.pop(connection_id, None)

        log.info(
            f"WebSocket removed: {connection_id} "
            f"[remaining={len(self._connections)}]"
        )

    # ═══════════════════════════════════════════════════════════
    # Send Helpers
    # ═══════════════════════════════════════════════════════════

    async def _send_json(
        self,
        websocket: WebSocket,
        payload: dict,
    ) -> None:

        try:

            await websocket.send_json(payload)

        except Exception as e:

            log.warning(
                f"send_json failed: {e}"
            )

    async def send_to_connection(
        self,
        connection_id: str,
        payload: dict,
    ) -> bool:

        websocket = self._connections.get(connection_id)

        if websocket is None:
            return False

        try:

            await websocket.send_json(payload)

            return True

        except Exception as e:

            log.warning(
                f"send_to_connection failed [{connection_id}]: {e}"
            )

            return False

    # ═══════════════════════════════════════════════════════════
    # Broadcast
    # ═══════════════════════════════════════════════════════════

    async def broadcast(
        self,
        payload: dict,
    ) -> None:

        if not self._connections:
            return

        dead_connections: List[str] = []

        for connection_id, websocket in list(
            self._connections.items()
        ):

            try:

                await websocket.send_json(payload)

            except Exception:

                dead_connections.append(connection_id)

        if dead_connections:

            async with self._lock:

                for connection_id in dead_connections:

                    self._connections.pop(connection_id, None)

                    self._metadata.pop(connection_id, None)

    # ═══════════════════════════════════════════════════════════
    # AI / Upload Events
    # ═══════════════════════════════════════════════════════════

    async def broadcast_progress(
        self,
        event_type: str,
        document_id: str,
        progress: float,
        message: str,
    ) -> None:

        await self.broadcast(
            {
                "type": event_type,
                "document_id": document_id,
                "progress": round(progress, 4),
                "message": message,
                "timestamp": _now(),
            }
        )

    async def broadcast_analysis_complete(
        self,
        document_id: str,
        file_name: str,
        req_count: int,
    ) -> None:

        await self.broadcast(
            {
                "type": "analysisComplete",
                "document_id": document_id,
                "progress": 1.0,
                "message": (
                    f"{file_name} — "
                    f"{req_count} requirements extracted"
                ),
                "timestamp": _now(),
            }
        )

    async def broadcast_notification(
        self,
        action: str,
        detail: str,
        level: str = "info",
    ) -> None:

        await self.broadcast(
            {
                "type": "notification",
                "payload": {
                    "action": action,
                    "detail": detail,
                    "level": level,
                },
                "message": detail,
                "timestamp": _now(),
            }
        )

    async def heartbeat(self) -> None:

        await self.broadcast(
            {
                "type": "aiEngineStatus",
                "payload": {
                    "online": True,
                    "clients": len(self._connections),
                },
                "message": "AI Engine heartbeat",
                "timestamp": _now(),
            }
        )

    # ═══════════════════════════════════════════════════════════
    # Shutdown
    # ═══════════════════════════════════════════════════════════

    async def shutdown(self) -> None:

        async with self._lock:

            self._connections.clear()

            self._metadata.clear()

        log.info(
            "WebSocketManager shutdown complete"
        )


# ═══════════════════════════════════════════════════════════════
# Global Singleton Export
# ═══════════════════════════════════════════════════════════════

websocket_manager = WebSocketManager()