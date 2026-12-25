"""Compiled LangGraph subgraphs for deterministic quant analysis and news retrieval.

- `quant_subgraph`: Fetches live quarterly fundamentals via `yfinance` and
  computes revenue growth, margins, and trailing P/E using deterministic Pandas
  operations (no `exec()`, no LLM mental math).
- `news_subgraph`: Fetches live news via `yfinance` strictly filtered by
  `published_date <= as_of_date` to prevent lookahead bias.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, TypedDict

import pandas as pd
import yfinance as yf
from langgraph.graph import END, START, StateGraph

from state import Citation


# ---------------------------------------------------------------------------
# Live yfinance data adapter
# ---------------------------------------------------------------------------

def _parse_date(value: str) -> str:
    """Normalize a date string to YYYY-MM-DD."""
    return pd.to_datetime(value, utc=True).strftime("%Y-%m-%d")


def _load_fundamentals_df(ticker: str, as_of_date: str) -> tuple[pd.DataFrame, float | None, str | None]:
    """Load quarterly fundamentals <= as_of_date from yfinance."""
    ticker = ticker.upper()
    try:
        t = yf.Ticker(ticker)
        qf = t.quarterly_income_stmt
        if qf is None or qf.empty:
            return pd.DataFrame(), None, f"No quarterly income statement returned by yfinance for {ticker}."

        rows: list[dict[str, Any]] = []
        for col in qf.columns:
            period_end = _parse_date(str(col))
            if period_end > as_of_date:
                continue
            series = qf[col]
            rows.append(
                {
                    "period_end": period_end,
                    "revenue": float(series.get("Total Revenue", float("nan"))) / 1e6,
                    "gross_profit": float(series.get("Gross Profit", float("nan"))) / 1e6,
                    "operating_income": float(series.get("Operating Income", float("nan"))) / 1e6,
                    "net_income": float(series.get("Net Income", float("nan"))) / 1e6,
                    "diluted_eps": float(series.get("Diluted EPS", float("nan"))),
                }
            )

        if not rows:
            return pd.DataFrame(), None, f"No fundamental data available for {ticker} on or before {as_of_date}."

        df = pd.DataFrame(rows).sort_values("period_end").reset_index(drop=True)

        cutoff = pd.to_datetime(as_of_date)
        start_str = (cutoff - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
        end_str = (cutoff + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        hist = t.history(start=start_str, end=end_str)
        price = float(hist["Close"].dropna().iloc[-1]) if not hist.empty else None
        return df, price, None
    except Exception as exc:
        return pd.DataFrame(), None, f"Failed to fetch yfinance fundamentals for {ticker}: {exc}"


def _load_raw_news(ticker: str) -> list[dict[str, str]]:
    """Load news items from yfinance."""
    ticker = ticker.upper()
    items = yf.Ticker(ticker).news or []
    parsed: list[dict[str, str]] = []
    for item in items:
        content = item.get("content", item)
        pub_raw = content.get("pubDate") or item.get("providerPublishTime")
        if pub_raw is None:
            continue
        if isinstance(pub_raw, (int, float)):
            pub_date = datetime.fromtimestamp(pub_raw, tz=timezone.utc).strftime("%Y-%m-%d")
        else:
            pub_date = _parse_date(str(pub_raw))
        parsed.append(
            {
                "published_date": pub_date,
                "title": str(content.get("title", "Untitled")),
                "summary": str(content.get("summary", content.get("title", ""))),
                "source": str(
                    (content.get("provider") or {}).get("displayName")
                    or item.get("publisher")
                    or "yfinance"
                ),
            }
        )
    return parsed


# ---------------------------------------------------------------------------
# Subgraph 1: Quantitative analysis (deterministic Pandas)
# ---------------------------------------------------------------------------

class QuantSubgraphState(TypedDict, total=False):
    ticker: str
    as_of_date: str
    task_id: str
    retry_feedback: str
    fetch_error: str | None
    latest_price: float | None
    fundamentals_records: list[dict[str, Any]]
    # Keys matching AgentState reducers for automatic merge on Send() fan-in
    quant_findings: list[dict]
    citations: list[dict]

class QuantSubgraphOutput(TypedDict, total=False):
    quant_findings: list[dict]
    citations: list[dict]

def _fetch_fundamentals_node(state: QuantSubgraphState) -> dict[str, Any]:
    ticker = state["ticker"].upper()
    as_of_date = state["as_of_date"]
    df, price, error = _load_fundamentals_df(ticker, as_of_date)
    return {
        "ticker": ticker,
        "fetch_error": error,
        "latest_price": price,
        "fundamentals_records": df.to_dict(orient="records"),
    }


def _compute_metrics_node(state: QuantSubgraphState) -> dict[str, Any]:
    ticker = state["ticker"]
    as_of_date = state["as_of_date"]
    price = state.get("latest_price")
    records = state.get("fundamentals_records", [])
    fetch_error = state.get("fetch_error")

    if not records:
        return {
            "quant_findings": [
                {
                    "ticker": ticker,
                    "as_of_date": as_of_date,
                    "data_source": "yfinance",
                    "error": fetch_error
                    or f"No fundamental data available for {ticker} on or before {as_of_date}.",
                }
            ],
            "citations": [],
        }

    df = pd.DataFrame(records).sort_values("period_end").reset_index(drop=True)

    # Deterministic Pandas calculations
    df["gross_margin_pct"] = (df["gross_profit"] / df["revenue"]) * 100.0
    df["operating_margin_pct"] = (df["operating_income"] / df["revenue"]) * 100.0
    df["net_margin_pct"] = (df["net_income"] / df["revenue"]) * 100.0
    df["qoq_rev_growth_pct"] = df["revenue"].pct_change(periods=1) * 100.0
    df["yoy_rev_growth_pct"] = df["revenue"].pct_change(periods=4) * 100.0
    df["ttm_eps"] = df["diluted_eps"].rolling(window=4, min_periods=4).sum()

    latest = df.iloc[-1]
    period_end = str(latest["period_end"])

    revenue_m = round(float(latest["revenue"]), 2)
    gross_margin = round(float(latest["gross_margin_pct"]), 2)
    operating_margin = round(float(latest["operating_margin_pct"]), 2)
    net_margin = round(float(latest["net_margin_pct"]), 2)
    qoq_growth = None if pd.isna(latest["qoq_rev_growth_pct"]) else round(float(latest["qoq_rev_growth_pct"]), 2)
    yoy_growth = None if pd.isna(latest["yoy_rev_growth_pct"]) else round(float(latest["yoy_rev_growth_pct"]), 2)
    ttm_eps = None if pd.isna(latest["ttm_eps"]) else round(float(latest["ttm_eps"]), 2)
    pe_ratio = round(float(price) / ttm_eps, 2) if (price is not None and ttm_eps and ttm_eps > 0) else None

    finding = {
        "ticker": ticker,
        "as_of_date": as_of_date,
        "period_end": period_end,
        "data_source": "yfinance",
        "revenue_usd_m": revenue_m,
        "qoq_rev_growth_pct": qoq_growth,
        "yoy_rev_growth_pct": yoy_growth,
        "gross_margin_pct": gross_margin,
        "operating_margin_pct": operating_margin,
        "net_margin_pct": net_margin,
        "price_usd": round(float(price), 2) if price is not None else None,
        "ttm_eps": ttm_eps,
        "pe_ratio": pe_ratio,
    }

    citations: list[Citation] = [
        {
            "source_id": f"Q-{ticker}-REV",
            "source_type": "quant",
            "metric_or_title": f"{ticker} Quarterly Revenue ({period_end})",
            "value": f"${revenue_m:,.2f}M",
            "as_of_date": as_of_date,
            "published_date": period_end,
            "snippet": f"Revenue={revenue_m:.2f}M from yfinance for period ending {period_end}.",
        },
        {
            "source_id": f"Q-{ticker}-MARGINS",
            "source_type": "quant",
            "metric_or_title": f"{ticker} Margins ({period_end})",
            "value": f"Gross {gross_margin:.2f}%, Operating {operating_margin:.2f}%, Net {net_margin:.2f}%",
            "as_of_date": as_of_date,
            "published_date": period_end,
            "snippet": (
                f"Computed deterministically with Pandas: gross={gross_margin:.2f}%, "
                f"operating={operating_margin:.2f}%, net={net_margin:.2f}%."
            ),
        },
    ]
    if yoy_growth is not None or qoq_growth is not None:
        growth_parts = []
        if yoy_growth is not None:
            growth_parts.append(f"YoY {yoy_growth:+.2f}%")
        if qoq_growth is not None:
            growth_parts.append(f"QoQ {qoq_growth:+.2f}%")
        citations.append(
            {
                "source_id": f"Q-{ticker}-REV-GROWTH",
                "source_type": "quant",
                "metric_or_title": f"{ticker} Revenue Growth ({period_end})",
                "value": ", ".join(growth_parts),
                "as_of_date": as_of_date,
                "published_date": period_end,
                "snippet": f"Pandas pct_change on quarterly revenue <= {as_of_date}: {', '.join(growth_parts)}.",
            }
        )
    if pe_ratio is not None:
        citations.append(
            {
                "source_id": f"Q-{ticker}-PE",
                "source_type": "quant",
                "metric_or_title": f"{ticker} Trailing P/E ({period_end})",
                "value": f"{pe_ratio:.2f}x",
                "as_of_date": as_of_date,
                "published_date": period_end,
                "snippet": f"Price ${price:.2f} / TTM EPS ${ttm_eps:.2f} = {pe_ratio:.2f}x.",
            }
        )

    return {"quant_findings": [finding], "citations": citations}


def _build_quant_subgraph():
    builder = StateGraph(QuantSubgraphState, output_schema=QuantSubgraphOutput)
    builder.add_node("fetch_fundamentals", _fetch_fundamentals_node)
    builder.add_node("compute_metrics", _compute_metrics_node)
    builder.add_edge(START, "fetch_fundamentals")
    builder.add_edge("fetch_fundamentals", "compute_metrics")
    builder.add_edge("compute_metrics", END)
    return builder.compile()


# ---------------------------------------------------------------------------
# Subgraph 2: News & earnings notes (strict anti-lookahead filter)
# ---------------------------------------------------------------------------

class NewsSubgraphState(TypedDict, total=False):
    ticker: str
    as_of_date: str
    task_id: str
    retry_feedback: str
    raw_news: list[dict[str, str]]
    # Keys matching AgentState reducers for automatic merge on Send() fan-in
    news_findings: list[dict]
    citations: list[dict]


def _fetch_news_node(state: NewsSubgraphState) -> dict[str, Any]:
    ticker = state["ticker"].upper()
    items = _load_raw_news(ticker)
    return {"ticker": ticker, "raw_news": items}


def _filter_and_cite_news_node(state: NewsSubgraphState) -> dict[str, Any]:
    ticker = state["ticker"]
    as_of_date = state["as_of_date"]
    raw_items = state.get("raw_news", [])

    # Strict anti-lookahead filter: published_date <= as_of_date
    eligible = [item for item in raw_items if item["published_date"] <= as_of_date]
    eligible.sort(key=lambda x: x["published_date"], reverse=True)
    dropped_future = len(raw_items) - len(eligible)

    findings: list[dict] = []
    citations: list[Citation] = []
    for idx, item in enumerate(eligible[:5], start=1):
        source_id = f"N-{ticker}-{idx}"
        findings.append(
            {
                "source_id": source_id,
                "ticker": ticker,
                "published_date": item["published_date"],
                "title": item["title"],
                "summary": item["summary"],
                "source": item.get("source", "yfinance"),
                "data_source": "yfinance",
                "dropped_future_count": dropped_future,
            }
        )
        citations.append(
            {
                "source_id": source_id,
                "source_type": "news",
                "metric_or_title": item["title"],
                "value": f"Published {item['published_date']}",
                "as_of_date": as_of_date,
                "published_date": item["published_date"],
                "snippet": item["summary"],
            }
        )

    return {"news_findings": findings, "citations": citations}

class NewsSubgraphOutput(TypedDict, total=False):
    news_findings: list[dict]
    citations: list[dict]
    
def _build_news_subgraph():
    builder = StateGraph(NewsSubgraphState, output_schema=NewsSubgraphOutput)
    builder.add_node("fetch_news", _fetch_news_node)
    builder.add_node("filter_and_cite_news", _filter_and_cite_news_node)
    builder.add_edge(START, "fetch_news")
    builder.add_edge("fetch_news", "filter_and_cite_news")
    builder.add_edge("filter_and_cite_news", END)
    return builder.compile()


quant_subgraph = _build_quant_subgraph()
news_subgraph = _build_news_subgraph()
