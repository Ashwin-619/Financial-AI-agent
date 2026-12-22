# Financial Data Analysis Agent

A simplified, production-patterned **Financial Data Analysis Agent** built with **LangGraph**, **FastAPI**, **Pandas**, and **Streamlit**—with no heavy infrastructure (no Docker, Qdrant, or Postgres required).

## Features

- **Parallel LangGraph subgraphs** via `Send()` fan-out with `Annotated[list[dict], operator.add]` reducers for conflict-free merging.
- **Deterministic Quant Subgraph (`quant_subgraph`)** using Pandas (no `exec()`, no LLM mental math) to compute revenue growth (QoQ/YoY), gross/operating/net margins, TTM EPS, and trailing P/E.
- **Anti-lookahead News Subgraph (`news_subgraph`)** strictly enforcing `published_date <= as_of_date`.
- **Human-in-the-Loop (HITL) Clarification** using SQLite checkpointing (`checkpoints.db`) and `interrupt_before=["hitl_clarify"]`.
- **Self-Audit & Targeted Retry Loop** checking citation completeness, unknown IDs, lookahead leaks, and numeric contradictions against Pandas ground truth (up to 2 retries).
- **LLM Provider Flexibility** supporting **Google Gemini** (free tier via Google AI Studio) and **OpenAI**, configurable via `.env` or per request.
- **SSE Streaming API & Streamlit UI** exposing real-time node execution events, HITL resume, citations, and execution trace.

## Architecture

```mermaid
flowchart TD
    UI["Streamlit UI (frontend.py)"] -->|"POST /analyze (SSE)"| API["FastAPI Backend (main.py)"]
    UI -->|"POST /resume (SSE)"| API
    API <-->|"AsyncSqliteSaver"| DB[("checkpoints.db")]

    API --> START(["START"])
    START --> ROUTER["router_node: Extract ticker and as_of_date"]

    ROUTER -->|"Ambiguous or missing ticker"| INT{{"HITL Interrupt: interrupt_before hitl_clarify"}}
    INT -->|"User clarification via /resume"| HITL["hitl_clarify_node"]
    HITL --> ROUTER

    ROUTER -->|"Clear ticker"| PLANNER["planner_node: Create quant and news SubTasks"]

    PLANNER -->|"Send() fan-out"| Q_SUB
    PLANNER -->|"Send() fan-out"| N_SUB

    subgraph Q_SUB ["quant_subgraph (deterministic Pandas)"]
        QF["fetch_fundamentals (mock / yfinance, period_end <= as_of_date)"] --> QM["compute_metrics (Growth, Margins, TTM EPS, P/E)"]
    end

    subgraph N_SUB ["news_subgraph (anti-lookahead)"]
        NF["fetch_news (mock / yfinance)"] --> NFILT["filter_and_cite_news (published_date <= as_of_date)"]
    end

    Q_SUB -->|"operator.add merge"| SYNTH["synthesizer_node (Gemini / OpenAI)"]
    N_SUB -->|"operator.add merge"| SYNTH

    SYNTH --> AUDIT["auditor_node: Citations, lookahead and math checks"]

    AUDIT -->|"Pass or max retries (2)"| DONE(["END"])
    AUDIT -.->|"Targeted retry: missing quant"| Q_SUB
    AUDIT -.->|"Targeted retry: lookahead leak"| N_SUB
    AUDIT -.->|"Targeted retry: citation / math"| SYNTH

    ROUTER -.->|"Optional refinement"| LLM["LLM Provider (Gemini / OpenAI)"]
    SYNTH -.-> LLM
```

## Project Structure

| File | Purpose |
| --- | --- |
| `state.py` | `AgentState`, `Citation`, and `SubTask` TypedDicts with `operator.add` reducers |
| `subgraphs.py` | Compiled `quant_subgraph` (Pandas + mock/`yfinance` adapter) and `news_subgraph` (anti-lookahead filter) |
| `nodes.py` | `router_node`, `hitl_clarify_node`, `planner_node`, `synthesizer_node`, `auditor_node`, and Gemini/OpenAI LLM config |
| `graph.py` | LangGraph topology, `Send()` fan-out/targeted retry, `SqliteSaver`, and `interrupt_before=["hitl_clarify"]` |
| `main.py` | FastAPI backend (`GET /health`, `POST /analyze` SSE, `POST /resume` SSE) using `AsyncSqliteSaver` |
| `app.py` | Thin FastAPI entrypoint re-exporting `app` from `main.py` |
| `frontend.py` | Standalone Streamlit frontend with sidebar controls, live SSE trace, HITL panel, and tabbed results |
| `requirements.txt` | Python dependencies |
| `.env.example` | Environment variable template |

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env`:

```bash
# Windows (PowerShell / CMD)
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

Edit `.env` with your API key:

```env
# "mock" (offline sample data for AAPL, MSFT, NVDA, GOOGL) or "yfinance" (falls back to mock on error)
DATA_MODE=mock

# Local SQLite checkpoint database path
CHECKPOINT_DB=checkpoints.db

# LLM provider: "gemini" (free tier via Google AI Studio) or "openai"
LLM_PROVIDER=gemini

# Gemini (get a key from Google AI Studio)
GOOGLE_API_KEY=your-google-api-key
GEMINI_MODEL=gemini-2.5-flash

# Optional OpenAI configuration (when LLM_PROVIDER=openai)
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
```

## Running the App

### Start the FastAPI backend

```bash
uvicorn main:app --reload
```

*(You can also run `uvicorn app:app --reload`.)*

### Start the Streamlit frontend

In a second terminal:

```bash
streamlit run frontend.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`). Use the sidebar to check backend health, switch between `gemini` (`gemini-2.5-flash`, `gemini-2.5-flash-lite`, `gemini-2.0-flash`) and `openai` (`gpt-4o-mini`, `gpt-4.1-mini`), override `as_of_date`, or run example queries.

## API Usage

### Health Check

```bash
curl http://127.0.0.1:8000/health
```

### Stream Analysis (`POST /analyze`)

```bash
curl -N -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d "{\"query\":\"Analyze Apple as of 2025-02-15\",\"llm_provider\":\"gemini\",\"llm_model\":\"gemini-2.5-flash\"}"
```

Optional request fields: `thread_id`, `as_of_date`, `llm_provider`, `llm_model`.

### HITL Clarification & Resume (`POST /resume`)

1. Send an ambiguous query (e.g., `"Analyze revenue growth"` or `"Compare Apple and Microsoft"`) to `/analyze`.
2. Copy the `thread_id` emitted in `event: interrupt`.
3. Resume the paused checkpoint:

```bash
curl -N -X POST http://127.0.0.1:8000/resume \
  -H "Content-Type: application/json" \
  -d "{\"thread_id\":\"<thread-id>\",\"clarification\":\"AAPL as of 2025-02-15\"}"
```

### SSE Event Types

| Event | Description |
| --- | --- |
| `start` | Stream initialized with `thread_id` |
| `node` | Graph node lifecycle update (`phase`: `start` or `end`) |
| `interrupt` | Execution paused before `hitl_clarify`; includes `clarification_question` |
| `final` | Final payload with `ticker`, `as_of_date`, `status`, `audit_passed`, `audit_issues`, `retry_count`, `answer`, and `citations` |
| `error` | Runtime or configuration error |
| `done` | Stream closed |

## Data Sources

- **`DATA_MODE=mock`** (default): Deterministic quarterly fundamentals and news (including future-dated items to demonstrate anti-lookahead filtering) for `AAPL`, `MSFT`, `NVDA`, and `GOOGL`.
- **`DATA_MODE=yfinance`**: Fetches live quarterly statements, price history, and news via `yfinance`, automatically falling back to mock data if unavailable or rate-limited.
