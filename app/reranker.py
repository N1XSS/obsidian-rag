"""Hybrid reranking: combines semantic similarity with BM25 keyword matching."""

from __future__ import annotations

from typing import Any

from rank_bm25 import BM25Okapi


def rerank_results(
    query: str,
    results: list[dict[str, Any]],
    semantic_weight: float = 0.7,
    bm25_weight: float = 0.3,
) -> list[dict[str, Any]]:
    """Rerank search results using hybrid semantic + BM25 scoring.

    Each result dict must have 'score' (semantic) and 'text' keys.
    """
    if not results:
        return results

    texts = [r["text"] for r in results]
    tokenized = [t.lower().split() for t in texts]
    query_tokens = query.lower().split()

    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(query_tokens)

    # Normalize BM25 scores to [0, 1]
    max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1.0
    bm25_normalized = [s / max_bm25 for s in bm25_scores]

    for i, r in enumerate(results):
        semantic_score = r.get("score", 0)
        combined = (semantic_weight * semantic_score) + (bm25_weight * bm25_normalized[i])
        r["combined_score"] = round(combined, 4)
        r["bm25_score"] = round(bm25_normalized[i], 4)

    results.sort(key=lambda x: x["combined_score"], reverse=True)
    return results
