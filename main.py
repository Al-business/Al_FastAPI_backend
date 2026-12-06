import json
import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent import AgentConfig, approve_and_execute, run_agent_turn
from db import SessionStore
from tools import build_default_registry

app = FastAPI(
    title="AL Business Guc Agenti API",
    version="1.0.0",
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "*").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=allowed_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

store = SessionStore(os.getenv("AGENT_DB_PATH", "agent.db"))
registry = build_default_registry()


class AgentRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field(..., min_length=1, max_length=120)


class ApprovalRequest(BaseModel):
    approval_id: str = Field(..., min_length=1, max_length=120)
    approved: bool


def _load_config() -> AgentConfig:
    return AgentConfig.from_env()


@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "service": "al-business-guc-agenti"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy"}


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "messages": store.get_messages(session_id),
    }


@app.post("/api/agent")
async def run_agent(payload: AgentRequest) -> dict[str, Any]:
    text = payload.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Mesaj boş ola bilməz.")

    try:
        config = _load_config()
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    events: list[dict[str, Any]] = []
    async for event in run_agent_turn(
        session_id=payload.session_id,
        user_message=text,
        store=store,
        registry=registry,
        config=config,
    ):
        events.append(event)

    final_event = next((e for e in reversed(events) if e["type"] in {"final", "approval_required"}), None)
    return {
        "session_id": payload.session_id,
        "result": final_event,
        "events": events,
    }


@app.post("/api/agent/stream")
async def stream_agent(payload: AgentRequest) -> StreamingResponse:
    text = payload.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Mesaj boş ola bilməz.")

    try:
        config = _load_config()
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    async def event_stream():
        try:
            async for event in run_agent_turn(
                session_id=payload.session_id,
                user_message=text,
                store=store,
                registry=registry,
                config=config,
            ):
                yield f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:  # noqa: BLE001
            err = {"type": "error", "detail": str(exc)}
            yield f"event: error\ndata: {json.dumps(err, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/agent/approve")
async def handle_approval(payload: ApprovalRequest) -> dict[str, Any]:
    outcome = approve_and_execute(
        approval_id=payload.approval_id,
        approved=payload.approved,
        store=store,
        registry=registry,
    )
    if outcome is None:
        raise HTTPException(status_code=404, detail="Təsdiq sorğusu tapılmadı və ya artıq icra olunub.")
    return outcome
