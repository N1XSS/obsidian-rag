"""Qdrant vector store operations."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.config import settings

logger = logging.getLogger(__name__)

_client: QdrantClient | None = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=settings.qdrant_url)
    return _client


def ensure_collection() -> None:
    """Create the collection if it doesn't exist."""
    client = get_client()
    collections = [c.name for c in client.get_collections().collections]
    if settings.qdrant_collection not in collections:
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(
                size=settings.embedding_dimensions,
                distance=Distance.COSINE,
            ),
        )
        # Create payload indices for filtering
        client.create_payload_index(
            collection_name=settings.qdrant_collection,
            field_name="note_path",
            field_schema="keyword",
        )
        client.create_payload_index(
            collection_name=settings.qdrant_collection,
            field_name="folder",
            field_schema="keyword",
        )
        client.create_payload_index(
            collection_name=settings.qdrant_collection,
            field_name="tags",
            field_schema="keyword",
        )
        logger.info("Created Qdrant collection: %s", settings.qdrant_collection)


def chunk_id(note_path: str, chunk_index: int) -> str:
    """Deterministic point ID from path + chunk index."""
    raw = f"{note_path}::{chunk_index}"
    return hashlib.md5(raw.encode()).hexdigest()


def upsert_chunks(
    chunks_data: list[dict[str, Any]],
    vectors: list[list[float]],
) -> int:
    """Upsert chunk vectors + payloads into Qdrant.

    chunks_data: list of payload dicts with keys:
        text, note_path, chunk_index, heading_hierarchy, tags, folder, mtime, ctime, wikilinks
    vectors: corresponding embedding vectors.

    Returns number of points upserted.
    """
    client = get_client()
    points = []
    for data, vector in zip(chunks_data, vectors):
        pid = chunk_id(data["note_path"], data["chunk_index"])
        points.append(PointStruct(
            id=pid,
            vector=vector,
            payload=data,
        ))

    # Upsert in batches of 100
    batch_size = 100
    total = 0
    for i in range(0, len(points), batch_size):
        batch = points[i:i + batch_size]
        client.upsert(
            collection_name=settings.qdrant_collection,
            points=batch,
        )
        total += len(batch)

    return total


def delete_by_note_path(note_path: str) -> None:
    """Remove all chunks for a given note."""
    client = get_client()
    client.delete(
        collection_name=settings.qdrant_collection,
        points_selector=Filter(
            must=[FieldCondition(key="note_path", match=MatchValue(value=note_path))]
        ),
    )


def search(
    query_vector: list[float],
    limit: int = 10,
    folder: str | None = None,
    tag: str | None = None,
    note_path: str | None = None,
    score_threshold: float = 0.3,
) -> list[dict[str, Any]]:
    """Semantic search over indexed chunks."""
    client = get_client()

    conditions = []
    if folder:
        conditions.append(FieldCondition(key="folder", match=MatchValue(value=folder)))
    if tag:
        conditions.append(FieldCondition(key="tags", match=MatchValue(value=tag)))
    if note_path:
        conditions.append(FieldCondition(key="note_path", match=MatchValue(value=note_path)))

    query_filter = Filter(must=conditions) if conditions else None

    results = client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        limit=limit,
        query_filter=query_filter,
        score_threshold=score_threshold,
        with_payload=True,
    )

    return [
        {
            "score": point.score,
            **point.payload,
        }
        for point in results.points
    ]


def collection_info() -> dict[str, Any]:
    """Get collection stats."""
    client = get_client()
    try:
        info = client.get_collection(settings.qdrant_collection)
        return {
            "collection": settings.qdrant_collection,
            "points_count": info.points_count,
            "vectors_count": info.vectors_count,
            "status": info.status.value,
        }
    except Exception:
        return {"collection": settings.qdrant_collection, "status": "not_found"}
