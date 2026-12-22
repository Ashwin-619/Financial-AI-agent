"""FastAPI server exposing SSE streaming `/analyze` and HITL `/resume` endpoints."""

from __future__ import annotations

import json
import os
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field

from graph import DEFAULT_CHECKPOINT_DB, compile_graph
from nodes import resolve_llm_config

load_dotenv()

STREAMED_NODES = {
    "router",
    "hitl_clarify",
    "planner",
    "quant_subgraph",
    "news_subgraph",
    "synthesizer",
    "auditor",
}


class AnalyzeRequest(BaseModel):
    query: str = Field(..., min_length=1, examples=["Analyze Apple as of 2025-02-15"])
    thread_id: Optional[str] = Field(default=None, description="Optional thread ID for checkpointing.")
    as_of_date: Optional[str] = Field(default=None, description="Optional YYYY-MM-DD anti-lookahead cutoff.")
    llm_provider: Optional[str] = Field(default=None, description="Optional override: 'gemini' or 'openai'.")
    llm_model: Optional[str] = Field(default=None, description="Optional model override (e.g., gemini-2.5-flash).")


class ResumeRequest(BaseModel):
    thread_id: str = Field(..., min_length=1)
    clarification: str = Field(..., min_length=1, examples=["AAPL as of 2025-02-15"])


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


async def _stream_graph_run(
    graph,
    graph_input: dict[str, Any] | None,
    thread_id: str,
) -> AsyncGenerator[str, None]:
    config = {"configurable": {"thread_id": thread_id}}
    yield _sse("start", {"thread_id": thread_id})

    try:
        async for ev in graph.astream_events(graph_input, config=config, version="v2"):
            kind = ev.get("event")
            name = ev.get("name")
            if name in STREAMED_NODES and kind in {"on_chain_start", "on_chain_end"}:
                yield _sse(
                    "node",
                    {
                        "thread_id": thread_id,
                        "node": name,
                        "phase": "start" if kind == "on_chain_start" else "end",
                    },
                )

        snapshot = await graph.aget_state(config)
        values = snapshot.values or {}

        if snapshot.next and "hitl_clarify" in snapshot.next:
            yield _sse(
                "interrupt",
                {
                    "thread_id": thread_id,
                    "next": list(snapshot.next),
                    "clarification_question": values.get("clarification_question"),
                    "status": values.get("status", "awaiting_clarification"),
                },
            )
        else:
            yield _sse(
                "final",
                {
                    "thread_id": thread_id,
                    "ticker": values.get("ticker"),
                    "as_of_date": values.get("as_of_date"),
                    "status": values.get("status"),
                    "audit_passed": values.get("audit_passed"),
                    "audit_issues": values.get("audit_issues", []),
                    "retry_count": values.get("retry_count", 0),
                    "answer": values.get("final_answer") or values.get("draft_answer", ""),
                    "citations": values.get("citations", []),
                },
            )
    except Exception as exc:
        yield _sse("error", {"thread_id": thread_id, "error": str(exc)})
    finally:
        yield _sse("done", {"thread_id": thread_id})


@asynccontextmanager
async def lifespan(app: FastAPI):
    db_path = os.getenv("CHECKPOINT_DB", DEFAULT_CHECKPOINT_DB)
    # AsyncSqliteSaver shares the same checkpoints.db format as SqliteSaver
    # while supporting async FastAPI astream_events().
    async with AsyncSqliteSaver.from_conn_string(db_path) as checkpointer:
        app.state.graph = compile_graph(checkpointer)
        yield


app = FastAPI(
    title="Financial Data Analysis Agent",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, Any]:
    provider, model = resolve_llm_config()
    return {
        "status": "ok",
        "llm_provider": provider,
        "llm_model": model,
        "data_mode": os.getenv("DATA_MODE", "mock"),
        "checkpoint_db": os.getenv("CHECKPOINT_DB", DEFAULT_CHECKPOINT_DB),
    }


@app.post("/analyze")
async def analyze(payload: AnalyzeRequest, request: Request) -> StreamingResponse:
    thread_id = payload.thread_id or str(uuid.uuid4())
    initial_state: dict[str, Any] = {
        "query": payload.query,
        "quant_findings": [],
        "news_findings": [],
        "citations": [],
        "retry_count": 0,
    }
    if payload.as_of_date:
        initial_state["as_of_date"] = payload.as_of_date
    if payload.llm_provider:
        initial_state["llm_provider"] = payload.llm_provider
    if payload.llm_model:
        initial_state["llm_model"] = payload.llm_model

    return StreamingResponse(
        _stream_graph_run(request.app.state.graph, initial_state, thread_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/resume")
async def resume(payload: ResumeRequest, request: Request) -> StreamingResponse:
    graph = request.app.state.graph
    config = {"configurable": {"thread_id": payload.thread_id}}
    snapshot = await graph.aget_state(config)

    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Unknown thread_id: {payload.thread_id}")
    if not snapshot.next or "hitl_clarify" not in snapshot.next:
        raise HTTPException(
            status_code=409,
            detail=f"Thread {payload.thread_id} is not paused at hitl_clarify (next={snapshot.next}).",
        )

    await graph.aupdate_state(config, {"user_clarification": payload.clarification})

    return StreamingResponse(
        _stream_graph_run(graph, None, payload.thread_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
