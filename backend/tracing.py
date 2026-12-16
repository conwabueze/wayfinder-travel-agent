"""Connect Wayfinder's LangChain and LangGraph activity to local Phoenix."""

import os

from openinference.instrumentation.langchain import LangChainInstrumentor
from phoenix.otel import register


def setup_tracing():
    project_name = (
        os.getenv("PHOENIX_PROJECT")
        or os.getenv("PHOENIX_PROJECT_NAME")
        or "wayfinder"
    )
    # Let register() resolve PHOENIX_COLLECTOR_ENDPOINT natively so origin URLs
    # (e.g. http://localhost:6006 or Phoenix Cloud / Arize AX) get /v1/traces appended.
    tracer_provider = register(
        project_name=project_name,
        protocol="http/protobuf",
        batch=True,
    )
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
    return tracer_provider
