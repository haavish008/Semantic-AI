
import json

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from backend.app.schemas.request import SearchRequest, AskRequest
from backend.app.schemas.response import (
    SearchResponse,
    SearchResult,
    AskResponse,
    Citation,
)


router = APIRouter(prefix="/api/v1", tags=["AI"])


@router.post("/search", response_model=SearchResponse)
def search_documents(payload: SearchRequest, request: Request):
    engine = request.app.state.engine

    try:
        results = engine.search(
            query=payload.query,
            top_k=payload.top_k,
        )

        formatted_results = []

        for rank, result in enumerate(results, start=1):
            chunk = result["metadata"]

            formatted_results.append(
                SearchResult(
                    rank=rank,
                    chunk_id=result["chunk_id"],
                    filename=chunk["filename"],
                    page_number=chunk.get("page_number"),
                    rrf_score=result["rrf_score"],
                    semantic_score=result.get("semantic_score"),
                    bm25_score=result.get("bm25_score"),
                    reranker_score=result["reranker_score"],
                    text=chunk["text"],
                )
            )

        return SearchResponse(
            query=payload.query,
            total_results=len(formatted_results),
            results=formatted_results,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Search failed: {str(exc)}",
        ) from exc


@router.post("/ask", response_model=AskResponse)
def ask_documents(payload: AskRequest, request: Request):
    engine = request.app.state.engine

    try:
        result = engine.ask(
            question=payload.question,
            top_k=payload.top_k,
        )

        citations = [
            Citation(
                source_id=item["source_id"],
                filename=item["filename"],
                page_number=item["page_number"],
                chunk_id=item["chunk_id"],
                text=item["text"],
            )
            for item in result["citations"]
        ]

        return AskResponse(
            question=payload.question,
            answer=result["answer"],
            model=result["model"],
            citations=citations,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Answer generation failed: {str(exc)}",
        ) from exc


@router.post("/ask/stream")
def ask_documents_stream(
    payload: AskRequest,
    request: Request,
):
    """Stream Ollama-generated answer tokens and citations."""

    engine = request.app.state.engine

    def send_event(event: str, data: dict):
        return (
            f"event: {event}\n"
            f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
        )

    def event_stream():

        try:
            if not payload.question.strip():
                yield send_event(
                    "error",
                    {"message": "Question cannot be empty."},
                )
                return

            # Step 1: Retrieve relevant document passages.
            sources = engine.search(
                query=payload.question,
                top_k=payload.top_k,
            )

            # Step 2: Handle missing evidence.
            if not sources:
                answer = (
                    "## Information not found\n\n"
                    "I couldn't find sufficient information in your "
                    "uploaded documents to answer this question."
                )

                yield send_event("token", {"text": answer})
                yield send_event("citations", {"citations": []})
                yield send_event(
                    "done",
                    {"model": engine.rag.model_name},
                )
                return

            # Step 3: Prepare document citations.
            _, citations = engine.rag.build_context(sources)

            # Step 4: Generate genuine Ollama token stream.
            for token in engine.rag.stream_answer(
                query=payload.question,
                sources=sources,
            ):
                if token:
                    yield send_event(
                        "token",
                        {"text": token},
                    )

            # Step 5: Send citations after generation.
            yield send_event(
                "citations",
                {"citations": citations},
            )

            # Step 6: Signal completion.
            yield send_event(
                "done",
                {"model": engine.rag.model_name},
            )

        except Exception as exc:
            yield send_event(
                "error",
                {"message": str(exc)},
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
