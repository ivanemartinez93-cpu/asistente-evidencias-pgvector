import json
import logging
import os
from pathlib import Path
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import psycopg

from rag import Corpus, Settings

settings = Settings.load()
corpus = Corpus(settings)
public = os.getenv("RAG_PUBLIC_DEMO") == "1"
if public and (settings.scope != "demo" or settings.api != "http://127.0.0.1:11447/v1" or settings.supabase_url):
    raise RuntimeError("Public demo is restricted to synthetic data and local models")
demo_queries = {item[0] for item in json.loads(
    (Path(__file__).parent / "corpus/consultas.json").read_text(encoding="utf-8")
)} if public else set()
slot = BoundedSemaphore(1)
app = FastAPI(title="Asistente de evidencias", version="1.0")
logger = logging.getLogger(__name__)


class Question(BaseModel):
    query: str = Field(min_length=3, max_length=500)


@app.middleware("http")
async def limit_public_request(request: Request, call_next):
    if public and request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdecimal() or not 1 <= int(length) <= 4096:
            return JSONResponse({"detail": "Content-Length must be in 1..4096"}, status_code=413)
    return await call_next(request)


@app.get("/health")
def health():
    try:
        with corpus.connection() as conn:
            version = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname='vector'"
            ).fetchone()
    except psycopg.Error as exc:
        raise HTTPException(503, "Database unavailable") from exc
    if not version:
        raise HTTPException(503, "Vector extension unavailable")
    return {"status": "ok", "pgvector": version["extversion"]}


@app.post("/api/chat")
def chat(body: Question):
    question = body.query.strip()
    if len(question) < 3:
        raise HTTPException(422, "Question too short")
    if public and question not in demo_queries:
        raise HTTPException(422, detail={"message": "Use a synthetic demo question", "examples": sorted(demo_queries)})
    if not slot.acquire(blocking=False):
        raise HTTPException(429, "Another query is in progress")
    try:
        return corpus.chat(question)
    except (RuntimeError, KeyError, IndexError, ValueError, psycopg.Error):
        logger.warning("Chat provider unavailable")
        raise HTTPException(503, "Retrieval or model service unavailable") from None
    finally:
        slot.release()
