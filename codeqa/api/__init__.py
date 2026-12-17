"""Local single-user REST API. Run: uvicorn codeqa.api:app --host 127.0.0.1."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from codeqa.generator import generate_answer, validate_generation_config
from codeqa.indexer import CodeIndex
from codeqa.retriever import Retriever


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: Literal["bm25", "dense", "hybrid", "hybrid-rerank"] = "hybrid-rerank"
    top_k: int = Field(default=5, ge=1, le=100)
    candidates: int = Field(default=30, ge=1, le=1000)
    generate: bool = False


def create_app(retriever=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        if app.state.retriever is None:
            path = Path(os.environ.get("CODEQA_INDEX", ".codeqa/index"))
            if path.exists():
                app.state.retriever = Retriever(CodeIndex.load(path))
        yield

    app = FastAPI(title="CodeQA", lifespan=lifespan)
    app.state.retriever = retriever

    @app.get("/health")
    def health():
        return {"status": "ok", "index_loaded": app.state.retriever is not None}

    @app.post("/query")
    def query(request: QueryRequest):
        if app.state.retriever is None:
            raise HTTPException(503, "No index loaded. Build an index, set CODEQA_INDEX, and restart.")
        try:
            if request.generate:
                validate_generation_config()
            hits = app.state.retriever.search(request.question, mode=request.mode,
                                             top_k=request.top_k, candidates=request.candidates)
            result = {"question": request.question, "mode": request.mode,
                      "results": [hit.to_dict() for hit in hits]}
            if request.generate:
                result.update(generate_answer(request.question, hits))
            return result
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(502, str(error)) from error

    return app


app = create_app()
