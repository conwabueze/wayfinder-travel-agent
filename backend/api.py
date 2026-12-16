from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_core.messages import HumanMessage
from openinference.instrumentation import using_session
from pydantic import BaseModel
from threading import Lock
from uuid import UUID, uuid4
from tracing import setup_tracing

load_dotenv()
tracer_provider = setup_tracing()

from agent import build_agent

agent = build_agent()
conversation_lock = Lock()

app = FastAPI(
    title="Wayfinder Travel Agent API",
    description="LangGraph travel assistant API with structured hotel search and Arize Phoenix tracing",
    version="0.1.0",
)


class ChatRequest(BaseModel):
    message: str
    conversation_id: UUID | None = None


class ChatResponse(BaseModel):
    response: str
    conversation_id: UUID


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Send a message to the agent and get a response."""
    conversation_id = request.conversation_id or uuid4()
    config = {"configurable": {"thread_id": str(conversation_id)}}

    # Serialize runs so concurrent requests cannot overwrite conversation state.
    # Wrap with using_session so session.id propagates cleanly to all nested spans.
    with conversation_lock, using_session(str(conversation_id)):
        result = agent.invoke(
            {"messages": [HumanMessage(content=request.message)]}, config=config
        )

    return ChatResponse(
        response=result["messages"][-1].content,
        conversation_id=conversation_id,
    )


@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "ok"}
