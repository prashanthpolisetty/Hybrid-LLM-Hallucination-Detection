"""
backend/main.py
───────────────
FastAPI backend with true real-time SSE streaming for the hallucination detection pipeline.

Endpoints:
  POST /api/query     — Full pipeline, returns complete result JSON
  GET  /api/stream    — SSE stream of live stage events in real time
  GET  /api/health    — Health check
"""
from __future__ import annotations
import json
import asyncio
import queue
import threading
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse
from src.pipeline import run_pipeline
from src.storage import init_db, get_recent_history
from src.config_loader import cfg, HOSTED
from fastapi.staticfiles import StaticFiles
from pathlib import Path

_slots = threading.BoundedSemaphore(1)


def execute(question, phase, model_name):
    if not HOSTED:
        yield from run_pipeline(question, phase=phase, model_name=model_name)
        return
    if not question.strip() or len(question) > 500 or phase != 1 or model_name:
        raise ValueError("Invalid request")
    if not _slots.acquire(blocking=False):
        raise RuntimeError("Busy")
    try:
        yield from run_pipeline(question.strip(), phase=1)
    finally:
        _slots.release()


# Initialize DB on startup
if not HOSTED:
    init_db()

app = FastAPI(
    title="Hybrid LLM Hallucination Detector",
    description="Detects and corrects factual hallucinations using Self-Consistency + Retrieval-Grounded NLI verification.",
    version="1.0.0",
)

# Allow React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg["backend"]["cors_origins"] + ["http://localhost:3000", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health():
    return {"status": "ok", "version": "1.0.0", "model": cfg["llm"]["gemini_model"]}


@app.get("/api/history")
def history(limit: int = Query(15, ge=1, le=100)):
    """Returns past queries and their risk labels from SQLite runtime storage."""
    records = [] if HOSTED else get_recent_history(limit=limit)
    return JSONResponse(content={"history": records})


@app.get("/api/stream")
async def stream_pipeline(
    question: str = Query(..., description="User question to verify"),
    phase: int = Query(1, description="LLM phase: 1=Gemini, 2=Local Ollama"),
    model_name: str = Query(None, description="Local Ollama chat model override (Phase 2 only, e.g. qwen2.5:7b)"),
):
    """
    True Real-Time SSE endpoint — streams pipeline stage events to the React frontend
    instantly as each modular step executes in the background.
    """
    async def event_generator():
        q: queue.Queue = queue.Queue()
        sentinel = object()

        def worker():
            try:
                for event in execute(question, phase, model_name):
                    q.put(event)
            except Exception as e:
                q.put({
                    "stage": "error",
                    "status": "error",
                    "data": {"error": ("Server busy. Please retry shortly." if str(e) == "Busy" else "Verification failed. Please retry.") if HOSTED else str(e)},
                })
            finally:
                q.put(sentinel)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        loop = asyncio.get_running_loop()

        while True:
            # Get event from worker queue without blocking async loop
            try:
                event = await loop.run_in_executor(None, q.get, True, 0.1)
            except queue.Empty:
                await asyncio.sleep(0.05)
                continue

            if event is sentinel:
                break

            yield {
                "event": event["stage"],
                "data": json.dumps({
                    "stage": event["stage"],
                    "status": event["status"],
                    **event.get("data", {}),
                }),
            }

    return EventSourceResponse(event_generator())


@app.post("/api/query")
def query_pipeline(payload: dict):
    """
    Synchronous endpoint — runs the full pipeline and returns the complete result.
    """
    if HOSTED:
        return JSONResponse(status_code=403, content={"error": "Use the streaming interface."})
    question = payload.get("question", "").strip()
    phase = int(payload.get("phase", 1))
    model_name = payload.get("model_name", None)

    if not question:
        return JSONResponse(status_code=400, content={"error": "Question is required."})

    results = {}
    for event in execute(question, phase, model_name):
        if event["stage"] == "complete":
            results = event["data"]
            break

    return JSONResponse(content=results)


if HOSTED:
    dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
