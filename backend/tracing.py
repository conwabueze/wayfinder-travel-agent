"""Connect Wayfinder's LangChain and LangGraph activity to local Phoenix."""

import os

from openinference.instrumentation.langchain import LangChainInstrumentor
from phoenix.otel import register


def setup_tracing():
    tracer_provider = register(
        project_name=os.getenv("PHOENIX_PROJECT_NAME", "wayfinder"),
        endpoint=os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://127.0.0.1:6006/v1/traces"),
    )
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
    return tracer_provider
