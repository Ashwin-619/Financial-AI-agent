"""Compiled LangGraph subgraphs for deterministic quant analysis and news retrieval.

- `quant_subgraph`: Computes revenue growth, margins, and trailing P/E using
  deterministic Pandas operations (no `exec()`, no LLM mental math).
- `news_subgraph`: Fetches earnings notes / news strictly filtered by
  `published_date <= as_of_date` to prevent lookahead bias.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from state import Citation


# ---------------------------------------------------------------------------
# Mock data adapter (supports offline/zero-cost runs; yfinance optional)
# ---------------------------------------------------------------------------

MOCK_PRICES: dict[str, dict[str, Any]] = {
    "AAPL": {"price_by_period": {"2024-09-30": 233.0, "2024-12-31": 250.4, "2025-03-31": 222.1}},
    "MSFT": {"price_by_period": {"2024-09-30": 430.3, "2024-12-31": 421.5, "2025-03-31": 375.4}},
    "NVDA": {"price_by_period": {"2024-09-30": 121.4, "2024-12-31": 134.3, "2025-03-31": 108.4}},
    "GOOGL": {"price_by_period": {"2024-09-30": 165.9, "2024-12-31": 189.3, "2025-03-31": 154.6}},
}

# Quarterly fundamentals in USD millions, except diluted_eps (USD/share)
MOCK_FUNDAMENTALS: dict[str, list[dict[str, Any]]] = {
    "AAPL": [
        {"period_end": "2023-12-31", "revenue": 119575.0, "gross_profit": 54855.0, "operating_income": 40373.0, "net_income": 33916.0, "diluted_eps": 2.18},
        {"period_end": "2024-03-31", "revenue": 90753.0, "gross_profit": 42271.0, "operating_income": 27900.0, "net_income": 23636.0, "diluted_eps": 1.53},
        {"period_end": "2024-06-30", "revenue": 85777.0, "gross_profit": 39678.0, "operating_income": 25352.0, "net_income": 21448.0, "diluted_eps": 1.40},
        {"period_end": "2024-09-30", "revenue": 94930.0, "gross_profit": 43879.0, "operating_income": 29591.0, "net_income": 14736.0, "diluted_eps": 0.97},
        {"period_end": "2024-12-31", "revenue": 124300.0, "gross_profit": 58275.0, "operating_income": 42832.0, "net_income": 36330.0, "diluted_eps": 2.40},
        {"period_end": "2025-03-31", "revenue": 95359.0, "gross_profit": 44867.0, "operating_income": 29589.0, "net_income": 24780.0, "diluted_eps": 1.65},
    ],
    "MSFT": [
        {"period_end": "2023-12-31", "revenue": 62020.0, "gross_profit": 42397.0, "operating_income": 27032.0, "net_income": 21870.0, "diluted_eps": 2.93},
        {"period_end": "2024-03-31", "revenue": 61858.0, "gross_profit": 43353.0, "operating_income": 27581.0, "net_income": 21939.0, "diluted_eps": 2.94},
        {"period_end": "2024-06-30", "revenue": 64727.0, "gross_profit": 45043.0, "operating_income": 27925.0, "net_income": 22036.0, "diluted_eps": 2.95},
        {"period_end": "2024-09-30", "revenue": 65585.0, "gross_profit": 45486.0, "operating_income": 30552.0, "net_income": 24667.0, "diluted_eps": 3.30},
        {"period_end": "2024-12-31", "revenue": 69632.0, "gross_profit": 47833.0, "operating_income": 31653.0, "net_income": 24108.0, "diluted_eps": 3.23},
        {"period_end": "2025-03-31", "revenue": 70066.0, "gross_profit": 48150.0, "operating_income": 32000.0, "net_income": 25824.0, "diluted_eps": 3.46},
    ],
    "NVDA": [
        {"period_end": "2023-12-31", "revenue": 22103.0, "gross_profit": 16791.0, "operating_income": 13615.0, "net_income": 12285.0, "diluted_eps": 0.49},
        {"period_end": "2024-03-31", "revenue": 26044.0, "gross_profit": 20406.0, "operating_income": 16909.0, "net_income": 14881.0, "diluted_eps": 0.60},
        {"period_end": "2024-06-30", "revenue": 30040.0, "gross_profit": 22574.0, "operating_income": 18642.0, "net_income": 16599.0, "diluted_eps": 0.67},
        {"period_end": "2024-09-30", "revenue": 35082.0, "gross_profit": 26156.0, "operating_income": 21869.0, "net_income": 19309.0, "diluted_eps": 0.78},
        {"period_end": "2024-12-31", "revenue": 39331.0, "gross_profit": 28723.0, "operating_income": 24034.0, "net_income": 22091.0, "diluted_eps": 0.89},
        {"period_end": "2025-03-31", "revenue": 44062.0, "gross_profit": 26668.0, "operating_income": 21638.0, "net_income": 18775.0, "diluted_eps": 0.76},
    ],
    "GOOGL": [
        {"period_end": "2023-12-31", "revenue": 86310.0, "gross_profit": 48687.0, "operating_income": 23697.0, "net_income": 20687.0, "diluted_eps": 1.64},
        {"period_end": "2024-03-31", "revenue": 80539.0, "gross_profit": 46825.0, "operating_income": 25472.0, "net_income": 23662.0, "diluted_eps": 1.89},
        {"period_end": "2024-06-30", "revenue": 84742.0, "gross_profit": 49235.0, "operating_income": 27425.0, "net_income": 23619.0, "diluted_eps": 1.89},
        {"period_end": "2024-09-30", "revenue": 88268.0, "gross_profit": 51794.0, "operating_income": 28521.0, "net_income": 26301.0, "diluted_eps": 2.12},
        {"period_end": "2024-12-31", "revenue": 96469.0, "gross_profit": 55858.0, "operating_income": 30972.0, "net_income": 26536.0, "diluted_eps": 2.15},
        {"period_end": "2025-03-31", "revenue": 90234.0, "gross_profit": 53845.0, "operating_income": 30606.0, "net_income": 34540.0, "diluted_eps": 2.81},
    ],
}

# Includes future-dated items relative to 2024-12-31 / 2025-01-31 to test anti-lookahead filtering
MOCK_NEWS: dict[str, list[dict[str, str]]] = {
    "AAPL": [
        {
            "published_date": "2024-11-01",
            "title": "Apple Q4 FY24 Earnings Release",
            "summary": "Services hit a record quarter while iPhone revenue grew modestly year-over-year; one-time EU tax charge weighed on net income.",
            "source": "MockWire",
        },
        {
            "published_date": "2025-01-30",
            "title": "Apple Q1 FY25 Earnings Note",
            "summary": "Record holiday-quarter revenue of $124.3B driven by Services growth and gross margin expansion to 46.9%.",
            "source": "MockWire",
        },
        {
            "published_date": "2025-05-01",
            "title": "Apple Q2 FY25 Post-Cut-Off Filing",
            "summary": "Future-dated note illustrating anti-lookahead filtering when as_of_date precedes 2025-05-01.",
            "source": "MockWire",
        },
    ],
    "MSFT": [
        {
            "published_date": "2024-10-30",
            "title": "Microsoft Q1 FY25 Earnings Note",
            "summary": "Azure and cloud services posted strong demand, pushing Intelligent Cloud operating income higher.",
            "source": "MockWire",
        },
        {
            "published_date": "2025-01-29",
            "title": "Microsoft Q2 FY25 Earnings Call Summary",
            "summary": "Revenue rose 12.3% YoY with AI workloads contributing incremental Azure growth alongside elevated capex.",
            "source": "MockWire",
        },
        {
            "published_date": "2025-04-30",
            "title": "Microsoft Q3 FY25 Post-Cut-Off Note",
            "summary": "Future-dated earnings note excluded for earlier as_of_date queries.",
            "source": "MockWire",
        },
    ],
    "NVDA": [
        {
            "published_date": "2024-11-20",
            "title": "NVIDIA Q3 FY25 Earnings Note",
            "summary": "Data Center revenue surged on Hopper demand; Blackwell production ramp remained on track.",
            "source": "MockWire",
        },
        {
            "published_date": "2025-02-26",
            "title": "NVIDIA Q4 FY25 Earnings Call Summary",
            "summary": "Quarterly revenue reached $39.3B as Blackwell shipments began scaling, slightly compressing gross margin.",
            "source": "MockWire",
        },
        {
            "published_date": "2025-05-28",
            "title": "NVIDIA Q1 FY26 Post-Cut-Off Filing",
            "summary": "Future-dated note excluded when as_of_date precedes 2025-05-28.",
            "source": "MockWire",
        },
    ],
    "GOOGL": [
        {
            "published_date": "2024-10-29",
            "title": "Alphabet Q3 2024 Earnings Note",
            "summary": "Google Cloud operating margin expanded sharply alongside resilient Search and YouTube ad revenue.",
            "source": "MockWire",
        },
        {
            "published_date": "2025-02-04",
            "title": "Alphabet Q4 2024 Earnings Call Summary",
            "summary": "Consolidated revenue climbed 11.8% YoY; management outlined elevated 2025 AI infrastructure capex.",
            "source": "MockWire",
        },
        {
            "published_date": "2025-04-24",
            "title": "Alphabet Q1 2025 Post-Cut-Off Filing",
            "summary": "Future-dated note excluded for earlier as_of_date queries.",
            "source": "MockWire",
        },
    ],
}


def _data_mode() -> str:
    return os.getenv("DATA_MODE", "mock").lower().strip()


def _parse_date(value: str) -> str:
    """Normalize a date string to YYYY-MM-DD."""
    return pd.to_datetime(value, utc=True).strftime("%Y-%m-%d")


def _load_fundamentals_df(ticker: str, as_of_date: str) -> tuple[pd.DataFrame, float | None, str]:
    """Load quarterly fundamentals <= as_of_date from yfinance (if enabled) or mock adapter."""
    ticker = ticker.upper()
    if _data_mode() == "yfinance":
        try:
            import yfinance as yf

            t = yf.Ticker(ticker)
            qf = t.quarterly_income_stmt
            if qf is not None and not qf.empty:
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
                if rows:
                    df = pd.DataFrame(rows).sort_values("period_end").reset_index(drop=True)
                    hist = t.history(end=as_of_date, period="1y")
                    price = float(hist["Close"].dropna().iloc[-1]) if not hist.empty else None
                    return df, price, "yfinance"
        except Exception:
            pass

    raw_rows = MOCK_FUNDAMENTALS.get(ticker, [])
    filtered = [r for r in raw_rows if r["period_end"] <= as_of_date]
    df = pd.DataFrame(filtered)
    if not df.empty:
        df = df.sort_values("period_end").reset_index(drop=True)
        latest_period = str(df.iloc[-1]["period_end"])
        price_map = MOCK_PRICES.get(ticker, {}).get("price_by_period", {})
        eligible_dates = sorted(d for d in price_map if d <= as_of_date)
        price = price_map.get(latest_period) or (price_map[eligible_dates[-1]] if eligible_dates else None)
    else:
        price = None
    return df, price, "mock"


def _load_raw_news(ticker: str) -> tuple[list[dict[str, str]], str]:
    """Load news items from yfinance (if enabled) or mock adapter."""
    ticker = ticker.upper()
    if _data_mode() == "yfinance":
        try:
            import yfinance as yf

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
            if parsed:
                return parsed, "yfinance"
        except Exception:
            pass

    return list(MOCK_NEWS.get(ticker, [])), "mock"


# ---------------------------------------------------------------------------
# Subgraph 1: Quantitative analysis (deterministic Pandas)
# ---------------------------------------------------------------------------

class QuantSubgraphState(TypedDict, total=False):
    ticker: str
    as_of_date: str
    task_id: str
    retry_feedback: str
    data_source: str
    latest_price: float | None
    fundamentals_records: list[dict[str, Any]]
    # Keys matching AgentState reducers for automatic merge on Send() fan-in
    quant_findings: list[dict]
    citations: list[dict]


def _fetch_fundamentals_node(state: QuantSubgraphState) -> dict[str, Any]:
    ticker = state["ticker"].upper()
    as_of_date = state["as_of_date"]
    df, price, source = _load_fundamentals_df(ticker, as_of_date)
    return {
        "ticker": ticker,
        "data_source": source,
        "latest_price": price,
        "fundamentals_records": df.to_dict(orient="records"),
    }


def _compute_metrics_node(state: QuantSubgraphState) -> dict[str, Any]:
    ticker = state["ticker"]
    as_of_date = state["as_of_date"]
    source = state.get("data_source", "mock")
    price = state.get("latest_price")
    records = state.get("fundamentals_records", [])

    if not records:
        return {
            "quant_findings": [
                {
                    "ticker": ticker,
                    "as_of_date": as_of_date,
                    "data_source": source,
                    "error": f"No fundamental data available for {ticker} on or before {as_of_date}.",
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
        "data_source": source,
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
            "snippet": f"Revenue={revenue_m:.2f}M from {source} adapter for period ending {period_end}.",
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
    builder = StateGraph(QuantSubgraphState)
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
    data_source: str
    raw_news: list[dict[str, str]]
    # Keys matching AgentState reducers for automatic merge on Send() fan-in
    news_findings: list[dict]
    citations: list[dict]


def _fetch_news_node(state: NewsSubgraphState) -> dict[str, Any]:
    ticker = state["ticker"].upper()
    items, source = _load_raw_news(ticker)
    return {"ticker": ticker, "raw_news": items, "data_source": source}


def _filter_and_cite_news_node(state: NewsSubgraphState) -> dict[str, Any]:
    ticker = state["ticker"]
    as_of_date = state["as_of_date"]
    source = state.get("data_source", "mock")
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
                "source": item.get("source", source),
                "data_source": source,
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


def _build_news_subgraph():
    builder = StateGraph(NewsSubgraphState)
    builder.add_node("fetch_news", _fetch_news_node)
    builder.add_node("filter_and_cite_news", _filter_and_cite_news_node)
    builder.add_edge(START, "fetch_news")
    builder.add_edge("fetch_news", "filter_and_cite_news")
    builder.add_edge("filter_and_cite_news", END)
    return builder.compile()


quant_subgraph = _build_quant_subgraph()
news_subgraph = _build_news_subgraph()
