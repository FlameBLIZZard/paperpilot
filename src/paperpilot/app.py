"""FastAPI app: `uv run uvicorn paperpilot.app:app` then open http://127.0.0.1:8000"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from paperpilot import answer as answerlib
from paperpilot import ingest
from paperpilot.retrieve import Retriever

ROOT = Path(__file__).resolve().parents[2]
app = FastAPI(title="PaperPilot")


@lru_cache(maxsize=1)
def retriever() -> Retriever:
    chunks = ingest.load(ROOT / "index" / "chunks.jsonl")
    return Retriever(chunks, np.load(ROOT / "index" / "embeddings.npy"))


class Ask(BaseModel):
    question: str
    k: int = 5


@app.post("/ask")
def ask(req: Ask) -> dict:
    r = retriever()
    chunks = [r.chunks[i] for i in r.search(req.question, mode="rerank", k=req.k)]
    a = answerlib.answer(req.question, chunks)
    return {"answer": a.text, "grounded": a.grounded, "citations": a.citations, "sources": a.sources}


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
