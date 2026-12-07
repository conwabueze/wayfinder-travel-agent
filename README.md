# LangGraph Agent with Web Search

A simple LangGraph agent that can search the web using DuckDuckGo, exposed via a FastAPI server and a React chat interface.

The `search_hotels` tool searches a small fictional inventory by city, optional USD nightly base-rate budget, and breakfast. Its prices are illustrative per room per night before taxes and fees; it does not check availability, book rooms, or convert currencies. A strict “under” budget excludes the boundary. No matches and unsupported currencies produce explicit statuses. DuckDuckGo remains available for general web research.

## Prerequisites

- Python 3.11 through 3.14
- [Poetry](https://python-poetry.org/docs/#installation)
- OpenAI API key
- Node.js and npm
- [uv](https://docs.astral.sh/uv/) to run the local Phoenix server

## Setup

1. Install backend dependencies:

```bash
cd backend
poetry install
```

2. In `backend`, create a `.env` file if you don't already have one, and add your OpenAI API key:

```
OPENAI_API_KEY=your_actual_api_key
```

The `.env` file is ignored by Git. `PHOENIX_PROJECT_NAME` and `PHOENIX_COLLECTOR_ENDPOINT` are optional. Their defaults are `wayfinder` and `http://127.0.0.1:6006/v1/traces`. To use a different Phoenix instance, add the desired values to `.env`:

```dotenv
PHOENIX_PROJECT_NAME=wayfinder
PHOENIX_COLLECTOR_ENDPOINT=http://127.0.0.1:6006/v1/traces
```

## Running the API

Start Phoenix in its own terminal and leave it running:

```bash
uvx arize-phoenix serve
```

Phoenix is normally available at `http://localhost:6006`. The backend sends LangChain/LangGraph traces to the local `wayfinder` project; start or restart the backend after installing dependencies. Phoenix captures request and tool content in traces, so use sample data when sharing them.

From `backend`, start the FastAPI server:

```bash
poetry run uvicorn api:app --reload
```

The API will be available at `http://localhost:8000`.

In a second terminal, from the repository root, start the frontend:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite (normally `http://localhost:5173`). The development server forwards `/chat` requests to the backend on port 8000. If an older backend is running, stop it and start the one from the new `backend` directory. The frontend keeps the conversation ID in memory and sends it with follow-up messages; refreshing the page starts a new conversation in the interface.

For a different backend address, start Vite with `VITE_API_PROXY_TARGET=http://127.0.0.1:8001 npm run dev`. The proxy applies to the Vite development server; a production deployment needs its own API routing.

## API Endpoints

### POST /chat

Send a message to the agent and receive a response.

**Request:**

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the latest news about AI?"}'
```

**Response:**

```json
{
  "response": "Based on my search, here are the latest developments in AI...",
  "conversation_id": "8aee3737-7481-4cbc-a59b-d9ae18e4f242"
}
```

To continue the conversation, send the `conversation_id` from the response:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Tell me more about the first one.", "conversation_id": "8aee3737-7481-4cbc-a59b-d9ae18e4f242"}'
```

Use the ID returned by your own first request. Omitting it starts a new conversation. Conversation state is stored in memory and is lost when the server restarts; it is not shared across server processes.

Known tool errors (unknown tool, invalid arguments, or supported tool/network failures) are returned to the model as error tool messages with the original tool-call ID. The model can explain the failure; unexpected programming errors still propagate. The global conversation lock serializes all chat runs, which limits throughput.

### GET /health

Health check endpoint.

```bash
curl http://localhost:8000/health
```

This checks that the API can respond; it does not check OpenAI, DuckDuckGo, or Phoenix.

## Run the focused checks

From `backend`, run:

```bash
poetry run python -m unittest discover -s tests -v
```

These checks use sample data and simulated tool errors; they do not call OpenAI or verify Phoenix tracing.

## Evaluate user frustration

With Phoenix running and traces in the `wayfinder` project, export the spans and run the evaluator from the repository root:

```bash
PHOENIX_ENDPOINT=http://127.0.0.1:6006 PHOENIX_PROJECT=wayfinder \
  npx -y @arizeai/phoenix-cli span list /tmp/wayfinder-spans.json --limit 1000 --format json --no-progress

uv run evaluations/frustration.py /tmp/wayfinder-spans.json \
  --output /tmp/wayfinder-frustration-results.json --annotate
```

Choose the project that actually contains your traces. The evaluator reads `backend/.env` for the OpenAI key, uses `gpt-4o-mini`, and makes paid model calls. `uv` installs its script dependencies in an isolated environment. The script sends each root span's latest user message and preceding user/assistant conversation to a custom Phoenix classifier. It attaches `user_frustration_v1` annotations to those root spans using the PX CLI. The `--annotate` flag writes results to the local Phoenix server; omit it to only write the results file. Specify `--endpoint` when Phoenix is hosted elsewhere.

The classifier's labels are signals for review, not proof of user satisfaction or agent correctness. Traces, inputs and results can contain conversation content; handle exported files accordingly.


## Project Structure

```
wayfinder-travel-agent/
├── backend/
│   ├── api.py       # FastAPI endpoints and conversation IDs
│   ├── agent.py     # Model, state, tool execution, and graph
│   ├── prompts.py   # Model instructions
│   ├── tracing.py   # Phoenix tracing configuration
│   ├── tools/       # Fictional hotel inventory and search tool
│   └── tests/       # Focused tool and error-handling checks
├── frontend/        # React interface and Vite configuration
├── evaluations/     # User-frustration evaluator
└── README.md        # Setup and API reference
```

## How It Works

1. The agent receives a user message via the `/chat` endpoint
2. It calls GPT-4o with the message and available tools (DuckDuckGo and sample hotel search)
3. If the LLM requests a tool, the application executes it and feeds results back
4. The loop continues until the LLM provides a final response
5. The response is returned to the user
