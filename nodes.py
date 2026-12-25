"""Core orchestration nodes: router, HITL clarify, planner, synthesizer, and auditor."""

from __future__ import annotations

import json
import os
import re
from datetime import date
from typing import Any

from state import AgentState, SubTask


COMPANY_TO_TICKER: dict[str, str] = {
    "APPLE": "AAPL",
    "AAPL": "AAPL",
    "MICROSOFT": "MSFT",
    "MSFT": "MSFT",
    "NVIDIA": "NVDA",
    "NVDA": "NVDA",
    "GOOGLE": "GOOGL",
    "ALPHABET": "GOOGL",
    "GOOGL": "GOOGL",
    "GOOG": "GOOGL",
}

UPPERCASE_STOPWORDS = {
    "THE", "AND", "FOR", "WITH", "FROM", "THAT", "THIS", "WHAT", "WHEN",
    "SHOW", "GIVE", "TELL", "ABOUT", "STOCK", "PE", "EPS", "YOY", "QOQ",
    "TTM", "REV", "GROSS", "NET", "USD", "AS", "OF", "IN", "ON", "TO",
}

MAX_AUDIT_RETRIES = 2


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


def resolve_llm_config(
    provider: str | None = None,
    model: str | None = None,
) -> tuple[str, str]:
    """Resolve active LLM provider ('gemini' or 'openai') and model name."""
    chosen = (provider or os.getenv("LLM_PROVIDER") or "").strip().lower()
    if not chosen:
        has_gemini_key = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
        has_openai_key = bool(os.getenv("OPENAI_API_KEY"))
        chosen = "gemini" if (has_gemini_key and not has_openai_key) else "openai"

    if chosen in {"gemini", "google"}:
        resolved_model = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        return "gemini", resolved_model
    if chosen == "openai":
        resolved_model = model or os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        return "openai", resolved_model
    raise ValueError(f"Unsupported LLM_PROVIDER: {chosen!r}. Use 'gemini' or 'openai'.")


def _extract_response_text(content: Any) -> str:
    """Extract plain text from string or structured content-block LLM responses."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                # Skip thinking/metadata blocks; keep only text content
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif "type" not in block and isinstance(block.get("text"), str):
                    parts.append(block["text"])
        return "\n".join(parts).strip()
    return str(content)


def _invoke_llm(
    prompt: str,
    provider: str | None = None,
    model: str | None = None,
) -> str:
    """Call the configured Gemini (free tier) or OpenAI chat model."""
    resolved_provider, resolved_model = resolve_llm_config(provider, model)

    if resolved_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Set GOOGLE_API_KEY (or GEMINI_API_KEY) in .env to use Gemini models.")
        llm = ChatGoogleGenerativeAI(
            model=resolved_model,
            google_api_key=api_key,
            temperature=0,
        )
    else:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=resolved_model, temperature=0)

    response = llm.invoke(prompt)
    return _extract_response_text(response.content)


def _extract_date(text: str) -> str | None:
    match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", text)
    return match.group(1) if match else None


def _extract_tickers(text: str) -> list[str]:
    upper = text.upper()
    found: list[str] = []

    # 1. Known company names & tickers
    for key, ticker in COMPANY_TO_TICKER.items():
        if re.search(rf"\b{re.escape(key)}\b", upper) and ticker not in found:
            found.append(ticker)

    # 2. Explicit cashtags (e.g., $AMZN)
    for match in re.findall(r"\$([A-Z]{1,5})\b", text):
        if match not in found:
            found.append(match)

    # 3. Fallback: standalone uppercase 2-5 char tokens if nothing matched yet
    if not found:
        for tok in re.findall(r"\b([A-Z]{2,5})\b", text):
            if tok not in UPPERCASE_STOPWORDS and tok not in found:
                found.append(tok)

    return found


def _dedupe_citations(citations: list[dict]) -> list[dict]:
    """Keep the most recent entry for each source_id."""
    by_id: dict[str, dict] = {}
    for c in citations:
        sid = c.get("source_id")
        if sid:
            by_id[sid] = c
    return list(by_id.values())


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def router_node(state: AgentState) -> dict[str, Any]:
    """Extract ticker and as_of_date; flag HITL clarification if ambiguous."""
    query = state.get("query", "")
    clarification = state.get("user_clarification") or ""
    combined = f"{query} {clarification}".strip()

    extracted_date = _extract_date(clarification) or _extract_date(query) or state.get("as_of_date")
    as_of_date = extracted_date or date.today().isoformat()

    tickers = _extract_tickers(clarification) if clarification else []
    if not tickers:
        tickers = _extract_tickers(query)

    # Optional LLM refinement when heuristic extraction is uncertain
    if len(tickers) != 1:
        try:
            raw = _invoke_llm(
                "Extract JSON with keys ticker (uppercase symbol or null) and "
                "as_of_date (YYYY-MM-DD or null) from this request. Return JSON only.\n"
                f"Request: {combined}",
                provider=state.get("llm_provider"),
                model=state.get("llm_model"),
            )
            parsed = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
            if parsed.get("ticker"):
                tickers = [str(parsed["ticker"]).upper()]
            if parsed.get("as_of_date"):
                as_of_date = str(parsed["as_of_date"])
        except Exception:
            pass

    if len(tickers) == 1:
        return {
            "ticker": tickers[0],
            "as_of_date": as_of_date,
            "clarification_needed": False,
            "clarification_question": None,
            "status": "routed",
        }

    if len(tickers) > 1:
        question = (
            f"Multiple tickers detected ({', '.join(tickers)}). "
            "Which single ticker should I analyze, and what as_of_date (YYYY-MM-DD) should I use?"
        )
    else:
        question = (
            "I could not identify a stock ticker. "
            "Please specify a ticker (e.g., AAPL, MSFT, NVDA, GOOGL) and optional as_of_date (YYYY-MM-DD)."
        )

    return {
        "ticker": None,
        "as_of_date": as_of_date,
        "clarification_needed": True,
        "clarification_question": question,
        "status": "awaiting_clarification",
    }


def hitl_clarify_node(state: AgentState) -> dict[str, Any]:
    """Runs after resuming from interrupt_before=['hitl_clarify'].

    Consumes `user_clarification` injected via state update and sends control
    back to `router` for deterministic re-extraction.
    """
    clarification = (state.get("user_clarification") or "").strip()
    if not clarification:
        return {
            "clarification_needed": True,
            "status": "awaiting_clarification",
        }
    return {
        "clarification_needed": False,
        "clarification_question": None,
        "user_clarification": clarification,
        "status": "clarification_received",
    }


def planner_node(state: AgentState) -> dict[str, Any]:
    """Create parallel quant and news subtasks for Send() fan-out."""
    ticker = (state.get("ticker") or "").upper()
    as_of_date = state.get("as_of_date") or date.today().isoformat()
    subtasks: list[SubTask] = [
        {
            "task_id": f"quant-{ticker}-{as_of_date}",
            "task_type": "quant",
            "ticker": ticker,
            "as_of_date": as_of_date,
            "instruction": f"Compute revenue growth, margins, and trailing P/E for {ticker} as of {as_of_date}.",
            "retry_feedback": "",
        },
        {
            "task_id": f"news-{ticker}-{as_of_date}",
            "task_type": "news",
            "ticker": ticker,
            "as_of_date": as_of_date,
            "instruction": f"Fetch earnings notes and news for {ticker} published on or before {as_of_date}.",
            "retry_feedback": "",
        },
    ]
    return {
        "subtasks": subtasks,
        "retry_targets": [],
        "audit_issues": [],
        "retry_count": state.get("retry_count", 0),
        "status": "planned",
    }


def synthesizer_node(state: AgentState) -> dict[str, Any]:
    """Combine merged quant findings, news findings, and citations into a grounded answer."""
    ticker = (state.get("ticker") or "UNKNOWN").upper()
    as_of_date = state.get("as_of_date") or date.today().isoformat()
    quant_list = state.get("quant_findings", [])
    latest_quant = quant_list[-1] if quant_list else None

    # Deduplicate news items by source_id while keeping latest version
    news_by_id: dict[str, dict[str, Any]] = {}
    for item in state.get("news_findings", []):
        sid = item.get("source_id")
        if sid:
            news_by_id[sid] = item
    news_items = sorted(news_by_id.values(), key=lambda x: x["published_date"], reverse=True)

    citations = _dedupe_citations(state.get("citations", []))
    audit_issues = state.get("audit_issues", [])

    prompt = (
        "You are a senior financial analyst. Write a concise Markdown summary using ONLY the "
        "facts below. Every numeric claim and news note MUST include its exact bracketed "
        "citation tag (e.g., [Q-AAPL-REV], [N-AAPL-1]). Do not alter any numbers.\n\n"
        f"Ticker: {ticker}\nAs of Date: {as_of_date}\n"
        f"Quant Findings: {json.dumps(latest_quant)}\n"
        f"News Findings: {json.dumps(news_items)}\n"
        f"Valid Citations: {json.dumps(citations)}\n"
        f"Previous Audit Issues to Fix: {json.dumps(audit_issues)}\n"
    )
    draft = _invoke_llm(
        prompt,
        provider=state.get("llm_provider"),
        model=state.get("llm_model"),
    )

    return {"draft_answer": draft, "status": "synthesized"}


def _check_numeric_claim(
    draft: str, label_pattern: str, expected: float | None, name: str, tolerance: float = 0.25
) -> str | None:
    """Verify a numeric metric mentioned in the draft matches the Pandas ground truth."""
    if expected is None:
        return None
    match = re.search(rf"{label_pattern}\s*[:=]?\s*([+-]?\d+(?:\.\d+)?)", draft, flags=re.IGNORECASE)
    if not match:
        return None
    claimed = float(match.group(1))
    if abs(claimed - expected) > tolerance:
        return f"Math contradiction for {name}: draft states {claimed}, quant computed {expected}."
    return None


def auditor_node(state: AgentState) -> dict[str, Any]:
    """Audit draft answer for missing citations, lookahead leaks, and math contradictions."""
    draft = state.get("draft_answer", "")
    as_of_date = state.get("as_of_date") or date.today().isoformat()
    quant_list = state.get("quant_findings", [])
    latest_quant = quant_list[-1] if quant_list else None
    news_items = state.get("news_findings", [])
    citations = _dedupe_citations(state.get("citations", []))
    valid_ids = {c["source_id"] for c in citations}
    retry_count = state.get("retry_count", 0)

    issues: list[str] = []
    retry_targets: list[str] = []

    # 1. Data completeness check
    if not latest_quant:
        issues.append("Missing quantitative findings.")
        retry_targets.append("quant")

    # 2. Citation presence & validity check
    cited_ids = set(re.findall(r"\[([QN]-[A-Z0-9-]+)\]", draft))
    if not cited_ids:
        issues.append("Draft contains no bracketed citations.")
        retry_targets.append("synthesizer")
    unknown_ids = sorted(cited_ids - valid_ids)
    if unknown_ids:
        issues.append(f"Draft references unknown citation IDs: {', '.join(unknown_ids)}.")
        retry_targets.append("synthesizer")

    if latest_quant and not latest_quant.get("error"):
        if not any(cid.startswith("Q-") for cid in cited_ids & valid_ids):
            issues.append("Missing quantitative citation in draft.")
            retry_targets.append("synthesizer")
    if news_items and not any(cid.startswith("N-") for cid in cited_ids & valid_ids):
        issues.append("Missing news citation in draft.")
        retry_targets.append("synthesizer")

    # 3. Anti-lookahead verification
    future_citations = [c["source_id"] for c in citations if c.get("published_date", "") > as_of_date]
    if future_citations:
        issues.append(f"Lookahead violation detected in citations: {', '.join(future_citations)}.")
        retry_targets.append("news")

    # 4. Math contradiction checks against deterministic Pandas output
    if latest_quant and not latest_quant.get("error"):
        checks = [
            (r"Gross Margin", latest_quant.get("gross_margin_pct"), "Gross Margin"),
            (r"Operating Margin", latest_quant.get("operating_margin_pct"), "Operating Margin"),
            (r"Net Margin", latest_quant.get("net_margin_pct"), "Net Margin"),
            (r"Trailing P/E", latest_quant.get("pe_ratio"), "Trailing P/E"),
            (r"YoY", latest_quant.get("yoy_rev_growth_pct"), "YoY Revenue Growth"),
        ]
        for pattern, expected, label in checks:
            err = _check_numeric_claim(draft, pattern, expected, label)
            if err:
                issues.append(err)
                retry_targets.append("synthesizer")

    # Deduplicate retry targets while preserving order
    retry_targets = list(dict.fromkeys(retry_targets))

    if not issues:
        return {
            "audit_passed": True,
            "audit_issues": [],
            "retry_targets": [],
            "final_answer": draft,
            "status": "completed",
        }

    if retry_count < MAX_AUDIT_RETRIES:
        return {
            "audit_passed": False,
            "audit_issues": issues,
            "retry_targets": retry_targets or ["synthesizer"],
            "retry_count": retry_count + 1,
            "status": "retrying",
        }

    warning = "\n\n> **Audit note (max retries reached):** " + " | ".join(issues)
    return {
        "audit_passed": False,
        "audit_issues": issues,
        "retry_targets": [],
        "final_answer": draft + warning,
        "status": "completed_with_warnings",
    }
