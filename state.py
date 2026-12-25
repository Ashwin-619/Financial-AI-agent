"""Shared state schemas and reducers for the Financial Data Analysis Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional, TypedDict


def _keep_latest(current: Optional[str], update: Optional[str]) -> Optional[str]:
    return update if update is not None else current

class Citation(TypedDict):
    """Atomic evidence citation produced by quant or news subgraphs."""

    source_id: str
    source_type: Literal["quant", "news"]
    metric_or_title: str
    value: str
    as_of_date: str
    published_date: str
    snippet: str


class SubTask(TypedDict):
    """Work item dispatched via LangGraph Send() to a specialized subgraph."""

    task_id: str
    task_type: Literal["quant", "news"]
    ticker: str
    as_of_date: str
    instruction: str
    retry_feedback: str


class AgentState(TypedDict, total=False):
    """Top-level graph state.

    `quant_findings`, `news_findings`, and `citations` use `operator.add`
    reducers so parallel subgraph outputs merge cleanly without clobbering.
    """

    query: str
    ticker: Annotated[Optional[str], _keep_latest]
    as_of_date: Annotated[str, _keep_latest]
    llm_provider: Optional[str]
    llm_model: Optional[str]

    # Human-in-the-loop clarification fields
    clarification_needed: bool
    clarification_question: Optional[str]
    user_clarification: Optional[str]

    # Planning & parallel dispatch
    subtasks: list[SubTask]

    # Parallel subgraph outputs (append-only via operator.add)
    quant_findings: Annotated[list[dict], operator.add]
    news_findings: Annotated[list[dict], operator.add]
    citations: Annotated[list[dict], operator.add]

    # Synthesis & self-audit loop
    draft_answer: str
    audit_passed: bool
    audit_issues: list[str]
    retry_targets: list[str]
    retry_count: int

    # Output & execution status
    final_answer: str
    status: str
