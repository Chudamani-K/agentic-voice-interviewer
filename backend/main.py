"""FastAPI application.

Run:  uvicorn backend.main:app --reload   (from the project root)

Heavy objects (DB pool, checkpointer, compiled graph) are created ONCE at
startup and shared by all requests through app.state.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.api import interview_routes, report_routes, resume_routes
from backend.config import get_settings
from backend.database.connection import create_pool, create_schema, ensure_database_exists, set_pool
from backend.graph.checkpointer import create_checkpointer
from backend.graph.workflow import build_graph
from backend.services import llm_service, metrics, speech_to_text
from backend.tools import knowledge_tools


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # httpx logs every request URL at INFO; keep our own log lines readable.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    ensure_database_exists(settings)
    pool = create_pool(settings)
    set_pool(pool)  # shared by the checkpointer and the long-term memory repository
    create_schema(pool)  # long-term memory tables
    app.state.graph = build_graph(create_checkpointer(pool))
    llm_service.get_providers()  # build providers now and log any missing keys
    knowledge_tools.search_documentation("warm-up", k=1)  # load the embedding model before the first interview
    if settings.preload_whisper:
        speech_to_text.get_model(settings.whisper_model)  # so the first spoken answer is not slow
    try:
        yield
    finally:
        pool.close()


app = FastAPI(title="AI Voice Interviewer", lifespan=lifespan)
app.include_router(interview_routes.router)
app.include_router(report_routes.router)
app.include_router(resume_routes.router)


@app.exception_handler(Exception)
def unexpected_error(request: Request, error: Exception) -> JSONResponse:
    """Last-resort handler: log the error server-side, return a clean JSON message (no stack trace)."""
    logging.getLogger("api").exception("unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Something went wrong on the server. Please try again."})


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/metrics")
def get_metrics() -> dict:
    """Observability: LLM calls per agent/provider (latency, tokens, failures) and timings of graph
    nodes, interview turns, retrieval, speech-to-text and text-to-speech since startup or reset."""
    return {"llm": llm_service.usage_summary(), "timings": metrics.summary()}


@app.post("/metrics/reset")
def reset_metrics() -> dict:
    llm_service.reset_usage()
    metrics.reset()
    return {"status": "reset"}
