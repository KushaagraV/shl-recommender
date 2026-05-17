"""
main.py — FastAPI application entry point
==========================================
Exposes two endpoints:

  GET  /health  → {"status": "ok"} with HTTP 200
  POST /chat    → Stateless conversational agent (see ChatResponse schema)

Run:
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from models import ChatRequest, ChatResponse, HealthResponse
import agent
import retrieval

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Pre-load the FAISS index + embedding model at startup so the first
    /health and /chat calls are fast (the evaluator allows up to 2 min
    for cold start).
    """
    log.info("Server starting — warming up retrieval resources …")
    t0 = time.time()
    retrieval.warm_up()
    log.info("Warm-up complete in %.1f s. Ready to serve requests.", time.time() - t0)
    yield
    log.info("Server shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="SHL Assessment Recommender",
    description=(
        "Conversational agent that recommends SHL Individual Test Solutions "
        "based on natural-language hiring requirements."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow any origin (needed for the evaluator's cross-origin calls)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Custom exception handlers ─────────────────────────────────────────────────

@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """Return 422 with a clear error message for schema violations."""
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": exc.errors(), "body": str(exc.body)[:500]},
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Health check",
    description='Returns {"status": "ok"} to confirm the service is running.',
    tags=["Infrastructure"],
)
async def health() -> HealthResponse:
    return HealthResponse()


@app.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Stateless conversational assessment recommender",
    description=(
        "Accepts the full conversation history and returns the next agent turn.\n\n"
        "The service is **completely stateless** — no session data is stored. "
        "The caller must send the entire `messages` array on every request.\n\n"
        "The response always contains exactly:\n"
        "- `reply` (string)\n"
        "- `recommendations` (array of 0–10 assessment objects)\n"
        "- `end_of_conversation` (boolean)\n"
    ),
    tags=["Agent"],
)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Process a full conversation history and return the agent's next turn.

    The agent will:
    - Clarify vague queries before recommending.
    - Recommend 1–10 SHL assessments when enough context is available.
    - Refine the shortlist if the user updates constraints.
    - Compare assessments on request.
    - Refuse off-topic questions (legal, non-SHL tools, etc.).
    """
    t0 = time.perf_counter()
    try:
        response: ChatResponse = agent.run_agent(request)
    except Exception as exc:
        log.exception("Unhandled error in agent.run_agent: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred. Please retry.",
        )
    elapsed = (time.perf_counter() - t0) * 1000
    log.info(
        "POST /chat → %d recommendations, end=%s  (%.0f ms)",
        len(response.recommendations),
        response.end_of_conversation,
        elapsed,
    )
    return response


# ── Dev runner ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
