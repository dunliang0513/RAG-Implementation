from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from .config import Settings, ensure_dirs
from .pipeline import RAGPipeline


app = FastAPI(title="RAG API")
settings = Settings()
ensure_dirs(settings)
pipeline = RAGPipeline(settings)


class QueryIn(BaseModel):
    question: str


@app.on_event("startup")
def _startup() -> None:
    try:
        pipeline.load_index()
    except Exception:
        # Index missing; attempt to build from data_dir if any files exist
        pipeline.index_corpus()


@app.post("/query")
async def query(body: QueryIn):
    return await pipeline.aquery(body.question)

