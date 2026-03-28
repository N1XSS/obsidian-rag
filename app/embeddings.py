"""Embedding generation using Google Gemini gemini-embedding-001."""

from __future__ import annotations

import asyncio
import logging
from typing import Sequence

from google import genai

from app.config import settings

logger = logging.getLogger(__name__)

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.gemini_api_key)
    return _client


async def generate_embeddings(
    texts: Sequence[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list[list[float]]:
    """Generate embeddings for a batch of texts using Gemini.

    task_type: RETRIEVAL_DOCUMENT for indexing, RETRIEVAL_QUERY for searching.
    Includes retry with exponential backoff for rate limiting.
    """
    client = _get_client()
    results: list[list[float]] = []

    batch_size = settings.embedding_batch_size
    for i in range(0, len(texts), batch_size):
        batch = list(texts[i:i + batch_size])

        # Retry with exponential backoff
        for attempt in range(5):
            try:
                response = await asyncio.to_thread(
                    client.models.embed_content,
                    model=settings.embedding_model,
                    contents=batch,
                    config={
                        "task_type": task_type,
                        "output_dimensionality": settings.embedding_dimensions,
                    },
                )
                for emb in response.embeddings:
                    results.append(list(emb.values))
                break
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    wait = 2 ** attempt * 2  # 2, 4, 8, 16, 32 seconds
                    logger.warning("Rate limited (attempt %d/5), waiting %ds...", attempt + 1, wait)
                    await asyncio.sleep(wait)
                else:
                    logger.exception("Embedding batch %d failed (non-retryable)", i)
                    results.extend([[0.0] * settings.embedding_dimensions] * len(batch))
                    break
        else:
            logger.error("Embedding batch %d failed after 5 retries", i)
            results.extend([[0.0] * settings.embedding_dimensions] * len(batch))

        # Throttle between batches
        if i + batch_size < len(texts):
            await asyncio.sleep(0.5)

    return results


async def generate_query_embedding(query: str) -> list[float]:
    """Generate a single embedding for a search query."""
    results = await generate_embeddings([query], task_type="RETRIEVAL_QUERY")
    return results[0]
