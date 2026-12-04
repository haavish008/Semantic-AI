
from typing import Any
from pydantic import BaseModel


class HealthResponse(BaseModel):
    project: str
    status: str
    models: list[str]


class SearchResult(BaseModel):
    rank: int
    chunk_id: str
    filename: str
    page_number: int | None
    rrf_score: float
    semantic_score: float | None
    bm25_score: float | None
    reranker_score: float
    text: str


class SearchResponse(BaseModel):
    query: str
    total_results: int
    results: list[SearchResult]


class Citation(BaseModel):
    source_id: str
    filename: str
    page_number: int | None
    chunk_id: str
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    model: str
    citations: list[Citation]
