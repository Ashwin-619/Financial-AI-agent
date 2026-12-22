"""LangGraph wiring for the Financial Data Analysis Agent.

Topology:
    START -> router -> (hitl_clarify | planner)
          -> Send() fan-out to [quant_subgraph, news_subgraph]
          -> synthesizer -> auditor -> (targeted retry | END)

Compiled with SQLite checkpointing (`checkpoints.db`) and
`interrupt_before=["hitl_clarify"]`.
"""

from __future__ import annotations

import os
import sqlite3
from typing import Literal

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from nodes import (
    auditor_node,
    hitl_clarify_node,
    planner_node,
    router_node,
    synthesizer_node,
)
from state import AgentState
from subgraphs import news_subgraph, quant_subgraph

DEFAULT_CHECKPOINT_DB = os.getenv("CHECKPOINT_DB", "checkpoints.db")


def _route_after_router(state: AgentState) -> Literal["hitl_clarify", "planner"]:
    if state.get("clarification_needed"):
        return "hitl_clarify"
    return "planner"


def _fanout_from_planner(state: AgentState) -> list[Send]:
    sends: list[Send] = []
    for task in state.get("subtasks", []):
        target = "quant_subgraph" if task["task_type"] == "quant" else "news_subgraph"
        sends.append(
            Send(
                target,
                {
                    "task_id": task["task_id"],
                    "ticker": task["ticker"],
                    "as_of_date": task["as_of_date"],
                    "retry_feedback": task.get("retry_feedback", ""),
                },
            )
        )
    return sends


def _route_after_auditor(state: AgentState) -> str | list[Send]:
    if state.get("audit_passed") or state.get("status") in {"completed", "completed_with_warnings"}:
        return END

    targets = state.get("retry_targets", [])
    feedback = "; ".join(state.get("audit_issues", []))
    ticker = (state.get("ticker") or "").upper()
    as_of_date = state.get("as_of_date") or ""

    subgraph_sends: list[Send] = []
    if "quant" in targets:
        subgraph_sends.append(
            Send(
                "quant_subgraph",
                {
                    "task_id": f"quant-retry-{state.get('retry_count', 1)}",
                    "ticker": ticker,
                    "as_of_date": as_of_date,
                    "retry_feedback": feedback,
                },
            )
        )
    if "news" in targets:
        subgraph_sends.append(
            Send(
                "news_subgraph",
                {
                    "task_id": f"news-retry-{state.get('retry_count', 1)}",
                    "ticker": ticker,
                    "as_of_date": as_of_date,
                    "retry_feedback": feedback,
                },
            )
        )

    if subgraph_sends:
        return subgraph_sends
    return "synthesizer"


def build_graph_builder() -> StateGraph:
    """Build the uncompiled StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("router", router_node)
    builder.add_node("hitl_clarify", hitl_clarify_node)
    builder.add_node("planner", planner_node)
    builder.add_node("quant_subgraph", quant_subgraph)
    builder.add_node("news_subgraph", news_subgraph)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("auditor", auditor_node)

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        _route_after_router,
        ["hitl_clarify", "planner"],
    )
    builder.add_edge("hitl_clarify", "router")
    builder.add_conditional_edges(
        "planner",
        _fanout_from_planner,
        ["quant_subgraph", "news_subgraph"],
    )
    builder.add_edge("quant_subgraph", "synthesizer")
    builder.add_edge("news_subgraph", "synthesizer")
    builder.add_edge("synthesizer", "auditor")
    builder.add_conditional_edges(
        "auditor",
        _route_after_auditor,
        ["quant_subgraph", "news_subgraph", "synthesizer", END],
    )
    return builder


def compile_graph(checkpointer):
    """Compile the graph with checkpointing and HITL interrupt."""
    return build_graph_builder().compile(
        checkpointer=checkpointer,
        interrupt_before=["hitl_clarify"],
    )


def get_sync_graph(db_path: str = DEFAULT_CHECKPOINT_DB):
    """Create a sync-compiled graph backed by SqliteSaver (`checkpoints.db`)."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return compile_graph(checkpointer)
