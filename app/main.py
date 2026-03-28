"""Obsidian RAG API — Semantic search over your Obsidian vault."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

from app.config import settings
from app.embeddings import generate_query_embedding
from app.indexer import full_reindex, index_single_note
from app.reranker import rerank_results
from app.sync import start_sync, stop_sync
from app.vector_store import collection_info, ensure_collection, search

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# --- Auth ---
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Depends(api_key_header)) -> str:
    if not settings.api_key:
        return ""
    if key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return key


# --- Lifespan ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_collection()
    info = collection_info()
    if info.get("points_count", 0) == 0:
        logger.info("Empty collection — starting initial indexing in background")
    start_sync()
    yield
    stop_sync()


app = FastAPI(
    title="Obsidian RAG",
    description="Semantic search API for Obsidian vault powered by Gemini embeddings + Qdrant",
    version="1.0.0",
    lifespan=lifespan,
)


# --- Models ---
class SearchRequest(BaseModel):
    query: str
    limit: int = 10
    folder: str | None = None
    tag: str | None = None
    note_path: str | None = None
    score_threshold: float = 0.3
    rerank: bool = True


class SearchResult(BaseModel):
    text: str
    note_path: str
    chunk_index: int
    heading_hierarchy: list[str]
    tags: list[str]
    folder: str
    score: float
    combined_score: float | None = None
    bm25_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    total: int


class IndexResponse(BaseModel):
    total_notes: int
    indexed_notes: int
    total_chunks: int
    errors: int
    elapsed_seconds: float


class StatusResponse(BaseModel):
    status: str
    collection: dict[str, Any]


# --- Endpoints ---

@app.get("/health")
async def health():
    return {"status": "ok", "service": "obsidian-rag"}


@app.get("/status", response_model=StatusResponse)
async def status(_: str = Depends(require_api_key)):
    info = collection_info()
    return StatusResponse(status="ok", collection=info)


@app.post("/search", response_model=SearchResponse)
async def search_endpoint(
    req: SearchRequest,
    _: str = Depends(require_api_key),
):
    """Semantic search over the Obsidian vault.

    Returns the most relevant chunks matching the query.
    Supports filtering by folder, tag, or specific note path.
    """
    query_vector = await generate_query_embedding(req.query)

    # Fetch more results than needed if reranking
    fetch_limit = req.limit * 3 if req.rerank else req.limit

    raw_results = search(
        query_vector=query_vector,
        limit=fetch_limit,
        folder=req.folder,
        tag=req.tag,
        note_path=req.note_path,
        score_threshold=req.score_threshold,
    )

    if req.rerank and raw_results:
        raw_results = rerank_results(req.query, raw_results)

    results = raw_results[:req.limit]

    return SearchResponse(
        query=req.query,
        results=[
            SearchResult(
                text=r["text"],
                note_path=r["note_path"],
                chunk_index=r.get("chunk_index", 0),
                heading_hierarchy=r.get("heading_hierarchy", []),
                tags=r.get("tags", []),
                folder=r.get("folder", ""),
                score=r.get("score", 0),
                combined_score=r.get("combined_score"),
                bm25_score=r.get("bm25_score"),
            )
            for r in results
        ],
        total=len(results),
    )


@app.get("/search", response_model=SearchResponse)
async def search_get(
    q: str = Query(..., description="Search query"),
    limit: int = Query(10, ge=1, le=50),
    folder: str | None = Query(None),
    tag: str | None = Query(None),
    _: str = Depends(require_api_key),
):
    """GET version of search for easy curl/browser testing."""
    return await search_endpoint(
        SearchRequest(query=q, limit=limit, folder=folder, tag=tag),
        _,
    )


@app.post("/index", response_model=IndexResponse)
async def trigger_reindex(_: str = Depends(require_api_key)):
    """Trigger a full reindex of all vault notes.

    This may take several minutes depending on vault size.
    """
    result = await full_reindex()
    return IndexResponse(**result)


@app.post("/index/note")
async def index_note(
    path: str = Query(..., description="Note path to index"),
    _: str = Depends(require_api_key),
):
    """Index or re-index a single note."""
    count = await index_single_note(path)
    return {"path": path, "chunks_indexed": count}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=settings.api_port)
