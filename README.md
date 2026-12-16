# Wayfinder Travel Agent — LangGraph + Arize Phoenix Observability & Evals

A LangGraph travel assistant (`gpt-4o`) exposed via a FastAPI server and React chat interface, instrumented with **OpenTelemetry / OpenInference** (`arize-phoenix-otel`) and evaluated end-to-end with **Arize Phoenix** (deterministic component checks, cross-provider LLM-as-a-Judge calibration, curated datasets, and before/after Phoenix Experiments).

## Architecture & Design Decisions

- **Agent Loop ([`backend/agent.py`](backend/agent.py)):** LangGraph `StateGraph` (`START -> llm_call <-> tool_node -> END`) with `MemorySaver` checkpointing keyed by `thread_id` (`conversation_id`). Known tool errors (unknown tool, Pydantic `ValidationError`, or network/tool failures) return structured JSON `ToolMessage(..., status="error")` observations so the model can recover gracefully instead of crashing.
- **Structured Tool Extension ([`backend/tools/hotel.py`](backend/tools/hotel.py)):** `search_hotels` uses a Pydantic `HotelSearchInput` schema (`city`, optional `max_nightly_price`, `include_maximum` for strict `"under"` vs. `"at most"`, `currency`, `breakfast_required`) over a deterministic 5-hotel inventory so PoC traces are reproducible without live-API flakiness. Always returns structured JSON with explicit statuses (`matches_found`, `no_matches`, `unsupported_currency`) and a `data_note` caveat (`before taxes and fees; availability not checked`). DuckDuckGo remains available for general travel research.
- **OpenInference Tracing ([`backend/tracing.py`](backend/tracing.py)):** Vendor-neutral OTel/OpenInference (`phoenix.otel.register(..., protocol="http/protobuf", batch=True)` + `LangChainInstrumentor`). Async `BatchSpanProcessor` exports spans in background batches to minimize `/chat` latency overhead, and `using_session(str(conversation_id))` in `backend/api.py` (alongside LangGraph's `thread_id`) propagates `session.id` across all nested spans in multi-turn conversations.

## Prerequisites

- Python 3.11 through 3.14
- [Poetry](https://python-poetry.org/docs/#installation)
- OpenAI API key (`OPENAI_API_KEY`) — powers the Wayfinder agent (`gpt-4o`) and v1 frustration baseline (`gpt-4o-mini`)
- Google Gemini API key (`GEMINI_API_KEY`) — optional for running the app and `v1` OpenAI frustration baseline; required for the cross-provider calibrated frustration judge (`evaluations/frustration_v2.py`, `gemini-3.5-flash-lite`) and the `v2`-filtered Dataset A workflow
- Node.js and npm (for the React UI and `@arizeai/phoenix-cli`)
- [uv](https://docs.astral.sh/uv/) (for local Phoenix and isolated evaluation scripts)

## Setup

1. Install backend dependencies:

```bash
cd backend
poetry install
```

2. Create `backend/.env` (gitignored) and add your API keys:

```dotenv
OPENAI_API_KEY=your_openai_api_key
GEMINI_API_KEY=your_gemini_api_key
```

`PHOENIX_PROJECT` (or `PHOENIX_PROJECT_NAME`) and `PHOENIX_COLLECTOR_ENDPOINT` are optional. Defaults are `wayfinder` and `http://localhost:6006/v1/traces`. To follow the evaluation export commands below on a fresh instance, set `PHOENIX_PROJECT=wayfinder-baseline-v2` in `backend/.env` (or pass it on startup) and run at least 10 multi-turn queries through the UI or `POST /chat`.

## Running the Application

1. Start Arize Phoenix locally in Terminal 1 (`http://localhost:6006`):

```bash
uvx arize-phoenix serve
```

2. Start the FastAPI backend in Terminal 2 (`http://localhost:8000`):

```bash
cd backend
poetry run uvicorn api:app
```

*(Omit `--reload` during live demos so in-memory `MemorySaver` conversation state is never reset mid-chat.)*

3. Start the React frontend in Terminal 3 (`http://localhost:5173`):

```bash
cd frontend
npm install
npm run dev
```

## API Endpoints

- **`POST /chat`** — Send `{"message": "...", "conversation_id": "<optional-uuid>"}` and receive `{"response": "...", "conversation_id": "<uuid>"}`.
- **`GET /health`** — Returns `{"status": "ok"}`.

## Running Unit Tests

From `backend` (isolated sample data & simulated tool errors; zero external API calls):

```bash
cd backend
poetry run python -m unittest discover -s tests -v
```

Run evaluator counterexample & regression tests from the repository root:

```bash
uv run evaluations/test_evaluators.py
```

## Full Evaluation & Experiment Flywheel

With Phoenix running and at least 10 multi-turn queries traced into `PHOENIX_PROJECT=wayfinder-baseline-v2`, export root and child spans via the Phoenix CLI (`px`):

```bash
PHOENIX_ENDPOINT=http://127.0.0.1:6006 PHOENIX_PROJECT=wayfinder-baseline-v2 \
  npx -y @arizeai/phoenix-cli span list /tmp/wayfinder-spans.json --limit 1000 --format json --no-progress
```

1. **Deterministic ($0) Component Evaluators (`evaluations/component_checks.py`):**
   Checks `caveat_disclosure_v1` (did `matches_found` replies disclose tax/fee exclusion without false inclusion claims and ground returned hotel names/rates?) and `tool_discipline_v1` (routing & `no_matches` safety), attaching `CODE` annotations to root spans:
   ```bash
   uv run evaluations/component_checks.py /tmp/wayfinder-spans.json \
     --output /tmp/component-checks-results.json --annotate
   ```

2. **User Frustration Evaluators & Cross-Provider Calibration (`evaluations/frustration.py`, `evaluations/frustration_v2.py`):**
   Slices out tool payloads and the future assistant reply (`prepare_input`) to prevent temporal leakage, classifies latest-turn frustration (`frustrated=1`, `not_frustrated=0`, `direction="minimize"`), and attaches `LLM` annotations.
   - Run the OpenAI `v1` baseline (`gpt-4o-mini`):
     ```bash
     uv run evaluations/frustration.py /tmp/wayfinder-spans.json \
       --output /tmp/frustration-v1-results.json --annotate
     ```
   - Review a sample of root spans in the Phoenix UI and attach `HUMAN` ground-truth labels under `user_frustration_human` (`frustrated` / `not_frustrated`).
   - Run the calibrated cross-provider `v2` judge (`gemini-3.5-flash-lite`, requires `GEMINI_API_KEY`) to compare `v1` vs. `v2` against `HUMAN` annotations (Recall, Precision, FPR):
     ```bash
     uv run evaluations/frustration_v2.py /tmp/wayfinder-spans.json \
       --output /tmp/frustration-v2-results.json --annotate
     ```

3. **Curated Datasets (`evaluations/build_datasets.py`):**
   Creates two conceptually separate Phoenix datasets:
   - **Dataset A (`wayfinder-frustrated-interactions-v2`):** Triage queue filtered from calibrated `user_frustration_v2 == frustrated` spans (or pass `--v2-results /tmp/frustration-v1-results.json` if running without `GEMINI_API_KEY`).
   - **Dataset B (`wayfinder-eval-suite-v1`):** Balanced 14-case regression exam (caveat traps, budget/currency/cancellation edge cases, and non-hotel control queries).
   ```bash
   uv run evaluations/build_datasets.py --v2-results /tmp/frustration-v2-results.json
   ```

4. **Before / After Phoenix Experiments (`evaluations/run_experiments.py`):**
   Runs single-turn prompt experiments (`minimal-baseline-v1` vs. `hardened-prompt-v2` vs. `calibrated-prompt-v3`) on Dataset B (`repetitions=2`, 28 runs each) scored by 3 deterministic component evaluators:
   ```bash
   uv run evaluations/run_experiments.py --variants v1 v2 v3 --repetitions 2
   ```
   - **Key Debugging Finding:** Running Experiments caught a real silent regression in `hardened-prompt-v2` (`tool_discipline` dropped from `100%` to `92.9%` on New York lookups and `caveat_disclosure` dropped to `85.7%`). Updating `backend/prompts.py` to `v3` lifted all 3 component evaluators to **`100%` (28/28)** with zero regressions on non-hotel controls.

## Project Structure

```
wayfinder-travel-agent/
├── backend/
│   ├── api.py                   # FastAPI endpoints, thread_id & tracing startup
│   ├── agent.py                 # LangGraph StateGraph, MemorySaver & tool_node
│   ├── prompts.py               # Calibrated v3 system prompt
│   ├── tracing.py               # OpenInference + OTel BatchSpanProcessor config
│   ├── tools/hotel.py           # Structured search_hotels tool & mock inventory
│   └── tests/                   # 13 focused unit tests (tool + error handling)
├── evaluations/
│   ├── component_checks.py      # $0 deterministic component evaluators (CODE)
│   ├── frustration.py           # Baseline v1 frustration judge (gpt-4o-mini)
│   ├── frustration_v2.py        # Cross-provider calibrated v2 judge (Gemini) + alignment report
│   ├── build_datasets.py        # Creates Dataset A (frustrated) & Dataset B (exam)
│   ├── run_experiments.py       # Runs v1 vs v2 vs v3 Phoenix Experiments
│   └── test_evaluators.py       # 6 counterexample tests for deterministic evaluators
├── frontend/                    # React + Vite chat interface
└── README.md
```
