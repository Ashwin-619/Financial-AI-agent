"""Standalone Streamlit frontend for the Financial Data Analysis Agent.

Talks to the FastAPI backend (`main.py`) over:
  - GET  /health
  - POST /analyze  (SSE stream)
  - POST /resume   (SSE stream for HITL clarification)
"""

from __future__ import annotations

import json
import os
import re
from datetime import date
from typing import Any, Iterator

import pandas as pd
import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

MODEL_OPTIONS: dict[str, list[str]] = {
    "gemini": ["gemini-3.5-flash-lite"],
    "openai": ["gpt-4o-mini", "gpt-4.1-mini"],
}

EXAMPLE_QUERIES = [
    "Analyze Apple as of 2025-02-15",
    "Give me NVDA margins and revenue growth as of 2025-03-31",
    "Analyze revenue growth",  # Ambiguous -> triggers HITL interrupt
    "Compare Apple and Microsoft",  # Multi-ticker -> triggers HITL interrupt
]


# ---------------------------------------------------------------------------
# State & API helpers
# ---------------------------------------------------------------------------

def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "api_url": DEFAULT_API_URL,
        "query_input": EXAMPLE_QUERIES[0],
        "pending_thread_id": None,
        "clarification_question": None,
        "last_result": None,
        "last_error": None,
        "node_events": [],
        "history": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_session() -> None:
    st.session_state.pending_thread_id = None
    st.session_state.clarification_question = None
    st.session_state.last_result = None
    st.session_state.last_error = None
    st.session_state.node_events = []


def check_health(api_url: str) -> tuple[bool, str]:
    try:
        resp = requests.get(f"{api_url}/health", timeout=5)
        resp.raise_for_status()
        data = resp.json()
        return (
            True,
            f"Connected (llm={data.get('llm_provider')}:{data.get('llm_model')}, "
            f"data_source={data.get('data_source')})",
        )
    except requests.RequestException as exc:
        return False, f"Unreachable: {exc}"


def iter_sse(response: requests.Response) -> Iterator[tuple[str, dict[str, Any]]]:
    """Parse Server-Sent Events from a streaming requests.Response."""
    event_name = "message"
    data_lines: list[str] = []

    for raw_line in response.iter_lines(decode_unicode=True):
        if raw_line is None:
            continue
        line = raw_line.strip()
        if not line:
            if data_lines:
                yield event_name, _decode_payload("\n".join(data_lines))
                event_name = "message"
                data_lines = []
            continue
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())

    if data_lines:
        yield event_name, _decode_payload("\n".join(data_lines))


def _decode_payload(raw_data: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw_data)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"raw": raw_data}


def stream_analysis(url: str, body: dict[str, Any], query_label: str) -> None:
    """POST to `/analyze` or `/resume` and stream progress into the UI."""
    st.session_state.last_error = None
    st.session_state.node_events = []

    with st.status("Executing LangGraph workflow...", expanded=True) as status_box:
        try:
            with requests.post(url, json=body, stream=True, timeout=180) as resp:
                if not resp.ok:
                    st.session_state.last_error = f"HTTP {resp.status_code}: {resp.text}"
                    status_box.update(label="Request failed", state="error")
                    return

                for event_name, payload in iter_sse(resp):
                    if event_name == "node":
                        entry = {
                            "node": payload.get("node"),
                            "phase": payload.get("phase"),
                            "thread_id": payload.get("thread_id"),
                        }
                        st.session_state.node_events.append(entry)
                        icon = "▶️" if entry["phase"] == "start" else "✅"
                        st.write(f"{icon} `{entry['node']}` ({entry['phase']})")

                    elif event_name == "interrupt":
                        st.session_state.pending_thread_id = payload.get("thread_id")
                        st.session_state.clarification_question = payload.get(
                            "clarification_question", "Please clarify your request."
                        )
                        st.session_state.last_result = None
                        status_box.update(label="Paused for HITL clarification", state="complete")

                    elif event_name == "final":
                        st.session_state.pending_thread_id = None
                        st.session_state.clarification_question = None
                        payload["_query"] = query_label
                        payload["_trace"] = list(st.session_state.node_events)
                        st.session_state.last_result = payload
                        st.session_state.history.insert(0, payload)
                        st.session_state.history = st.session_state.history[:10]

                        passed = bool(payload.get("audit_passed"))
                        status_box.update(
                            label=f"Completed ({payload.get('status', 'done')})",
                            state="complete" if passed else "error",
                        )

                    elif event_name == "error":
                        st.session_state.last_error = payload.get("error", "Unknown server error")
                        status_box.update(label="Workflow error", state="error")

        except requests.RequestException as exc:
            st.session_state.last_error = f"Could not reach backend at {url}: {exc}"
            status_box.update(label="Connection error", state="error")


# ---------------------------------------------------------------------------
# UI components
# ---------------------------------------------------------------------------

def render_sidebar() -> tuple[str, date | None, str | None, str | None]:
    with st.sidebar:
        st.header("Configuration")
        api_url = st.text_input("Backend API URL", key="api_url").rstrip("/")

        if st.button("Check backend health", use_container_width=True):
            ok, msg = check_health(api_url)
            (st.success if ok else st.error)(msg)

        st.divider()
        st.subheader("LLM Model")
        provider_choice = st.selectbox(
            "Provider",
            options=["Default (.env)", "gemini", "openai"],
            index=0,
        )
        llm_provider: str | None = None if provider_choice == "Default (.env)" else provider_choice
        llm_model: str | None = None
        if llm_provider is not None:
            llm_model = st.selectbox("Model", options=MODEL_OPTIONS[llm_provider], index=0)

        st.divider()
        st.subheader("Anti-lookahead Cutoff")
        use_cutoff = st.checkbox("Override as_of_date", value=False)
        cutoff_date = (
            st.date_input("As of date", value=date(2025, 2, 15)) if use_cutoff else None
        )

        st.divider()
        st.subheader("Example Queries")
        for example in EXAMPLE_QUERIES:
            if st.button(example, key=f"ex_{example}", use_container_width=True):
                st.session_state.query_input = example
                st.rerun()

        if st.session_state.history:
            st.divider()
            st.subheader("Recent Runs")
            for idx, item in enumerate(st.session_state.history):
                label = f"{item.get('ticker') or '?'} · {item.get('as_of_date') or ''}"
                if st.button(label, key=f"hist_{idx}", use_container_width=True):
                    st.session_state.last_result = item
                    st.session_state.pending_thread_id = None
                    st.session_state.clarification_question = None
                    st.rerun()

        st.divider()
        if st.button("Reset session", use_container_width=True):
            reset_session()
            st.rerun()

    return api_url, cutoff_date, llm_provider, llm_model


def render_query_form(
    api_url: str,
    cutoff_date: date | None,
    llm_provider: str | None,
    llm_model: str | None,
) -> None:
    with st.form("query_form"):
        query = st.text_area(
            "Financial analysis query",
            key="query_input",
            height=90,
            placeholder="e.g., Analyze AAPL as of 2025-02-15",
        )
        submitted = st.form_submit_button("Run Analysis", type="primary", use_container_width=True)

    if submitted:
        cleaned = query.strip()
        if not cleaned:
            st.warning("Please enter a query.")
            return
        body: dict[str, Any] = {"query": cleaned}
        if cutoff_date is not None:
            body["as_of_date"] = cutoff_date.isoformat()
        if llm_provider:
            body["llm_provider"] = llm_provider
        if llm_model:
            body["llm_model"] = llm_model
        stream_analysis(f"{api_url}/analyze", body, query_label=cleaned)


def render_hitl_panel(api_url: str) -> None:
    thread_id = st.session_state.pending_thread_id
    if not thread_id:
        return

    st.info(
        f"**Clarification needed** (thread `{thread_id}`)\n\n"
        f"{st.session_state.clarification_question}"
    )
    with st.form("hitl_resume_form"):
        clarification = st.text_input(
            "Clarification",
            placeholder="e.g., AAPL as of 2025-02-15",
        )
        resumed = st.form_submit_button("Resume Workflow", type="primary", use_container_width=True)

    if resumed:
        cleaned = clarification.strip()
        if not cleaned:
            st.warning("Please enter a clarification to resume.")
            return
        stream_analysis(
            f"{api_url}/resume",
            {"thread_id": thread_id, "clarification": cleaned},
            query_label=cleaned,
        )
        st.rerun()


def _escape_dollars_for_markdown(text: str) -> str:
    """Escape unescaped `$` outside code spans so Streamlit doesn't parse currency as LaTeX math."""
    segments = re.split(r"(```[\s\S]*?```|`[^`\n]*`)", text)
    for i in range(0, len(segments), 2):
        segments[i] = re.sub(r"(?<!\\)\$", r"\\$", segments[i])
    return "".join(segments)


def render_result(result: dict[str, Any]) -> None:
    st.divider()
    st.subheader("Analysis Result")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Ticker", result.get("ticker") or "—")
    col2.metric("As of Date", result.get("as_of_date") or "—")
    col3.metric("Audit", "Passed ✅" if result.get("audit_passed") else "Issues ⚠️")
    col4.metric("Retries", result.get("retry_count", 0))

    tab_report, tab_citations, tab_trace = st.tabs(["Report", "Citations", "Execution Trace"])

    with tab_report:
        issues = result.get("audit_issues") or []
        if issues:
            with st.expander(f"Audit Issues ({len(issues)})", expanded=True):
                for issue in issues:
                    st.write(f"- {issue}")
        answer = result.get("answer") or "_No analysis generated._"
        st.markdown(_escape_dollars_for_markdown(answer))

    with tab_citations:
        citations = result.get("citations") or []
        if not citations:
            st.write("No citations returned.")
        else:
            rows = [
                {
                    "ID": c.get("source_id"),
                    "Type": c.get("source_type"),
                    "Title / Metric": c.get("metric_or_title"),
                    "Value": c.get("value"),
                    "Published": c.get("published_date"),
                }
                for c in citations
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            for c in citations:
                with st.expander(f"[{c.get('source_id')}] {c.get('metric_or_title')}"):
                    st.write(f"**Type:** {c.get('source_type')} · **Value:** `{c.get('value')}`")
                    st.write(
                        f"**Published:** {c.get('published_date')} · **As of:** {c.get('as_of_date')}"
                    )
                    st.caption(c.get("snippet", ""))

    with tab_trace:
        trace = result.get("_trace") or st.session_state.node_events
        if trace:
            st.dataframe(pd.DataFrame(trace), use_container_width=True, hide_index=True)
        else:
            st.write("No trace recorded.")
        st.json(
            {
                "thread_id": result.get("thread_id"),
                "status": result.get("status"),
                "query": result.get("_query"),
                "audit_passed": result.get("audit_passed"),
                "retry_count": result.get("retry_count"),
            }
        )


def main() -> None:
    st.set_page_config(
        page_title="Financial Data Analysis Agent",
        page_icon="📊",
        layout="centered",
    )
    init_session_state()

    st.title("📊 Financial Data Analysis Agent")
    st.caption(
        "LangGraph quant & anti-lookahead news subgraphs with HITL clarification and citation auditing."
    )

    api_url, cutoff_date, llm_provider, llm_model = render_sidebar()
    render_query_form(api_url, cutoff_date, llm_provider, llm_model)
    render_hitl_panel(api_url)

    if st.session_state.last_error:
        st.error(st.session_state.last_error)

    if st.session_state.last_result:
        render_result(st.session_state.last_result)


if __name__ == "__main__":
    main()
