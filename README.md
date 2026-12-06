# LangGraph Agent with Web Search

A simple LangGraph agent that can search the web using DuckDuckGo, exposed via a FastAPI server and a React chat interface.

The `search_hotels` tool searches a small fictional inventory by city, optional USD nightly base-rate budget, and breakfast. Its prices are illustrative per room per night before taxes and fees; it does not check availability, book rooms, or convert currencies. A strict “under” budget excludes the boundary. No matches and unsupported currencies produce explicit statuses. DuckDuckGo remains available for general web research.

## Prerequisites

- Python 3.11+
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

2. In `backend`, create a `.env` file from the example (if you already have one, keep it):

```bash
cp .env.example .env
```

3. Add your OpenAI API key to the `.env` file:

```
OPENAI_API_KEY=your_actual_api_key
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

### GET /health

Health check endpoint.

```bash
curl http://localhost:8000/health
```


## Project Structure

```
wayfinder-travel-agent/
├── backend/         # Python agent, API, Poetry dependencies, and .env
├── frontend/        # React interface and Vite configuration
├── notes/           # Working notes
└── README.md        # Setup and API reference
```

## How It Works

1. The agent receives a user message via the `/chat` endpoint
2. It calls GPT-4o with the message and available tools (DuckDuckGo search)
3. If the LLM decides to search, it executes the search and feeds results back
4. The loop continues until the LLM provides a final response
5. The response is returned to the user
