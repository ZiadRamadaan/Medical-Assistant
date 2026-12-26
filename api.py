from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import rag

app = FastAPI(title="MedQuAD RAG API")
SOURCES = ["GHR", "GARD", "NIDDK", "NINDS", "MPlusHealthTopics",
           "NIHSeniorHealth", "CancerGov", "NHLBI", "CDC"]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(4, ge=1, le=8)
    source: Optional[str] = None


class Chunk(BaseModel):
    text: str
    source: str
    focus_area: str
    distance: float


class AskResponse(BaseModel):
    answer: str
    chunks: list[Chunk]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/sources")
def sources():
    return SOURCES


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if req.source and req.source not in SOURCES:
        raise HTTPException(422, "Unknown source")
    return rag.ask(req.question, req.top_k, req.source)
