"""Indexer: reads notes from Vault Bridge, chunks, embeds, and stores in Qdrant."""

from __future__ import annotations

import asyncio
import logging
import time

from app.chunker import Chunk, chunk_note
from app.config import settings
from app.embeddings import generate_embeddings
from app.vault_client import get_note_content, list_all_notes
from app.vector_store import delete_by_note_path, ensure_collection, upsert_chunks

logger = logging.getLogger(__name__)


def _chunk_to_payload(chunk: Chunk) -> dict:
    return {
        "text": chunk.text,
        "note_path": chunk.note_path,
        "chunk_index": chunk.chunk_index,
        "heading_hierarchy": chunk.heading_hierarchy,
        "tags": chunk.tags,
        "folder": chunk.folder,
        "mtime": chunk.mtime,
        "ctime": chunk.ctime,
        "wikilinks": chunk.wikilinks,
    }


async def index_single_note(path: str, mtime: int = 0, ctime: int = 0) -> int:
    """Index a single note. Returns number of chunks indexed."""
    content_data = await get_note_content(path)
    if not content_data:
        logger.warning("Could not fetch content for: %s", path)
        return 0

    content = content_data.get("content", "")
    if not content or len(content.strip()) < 10:
        return 0

    chunks = chunk_note(content, path, mtime=mtime, ctime=ctime)
    if not chunks:
        return 0

    # Delete old chunks for this note first
    delete_by_note_path(path)

    texts = [c.text for c in chunks]
    vectors = await generate_embeddings(texts)

    payloads = [_chunk_to_payload(c) for c in chunks]
    upsert_chunks(payloads, vectors)

    return len(chunks)


async def full_reindex() -> dict:
    """Full reindex of all notes in the vault."""
    ensure_collection()

    start = time.time()
    notes = await list_all_notes()
    logger.info("Found %d notes to index", len(notes))

    total_chunks = 0
    indexed_notes = 0
    errors = 0

    for i, note in enumerate(notes):
        try:
            count = await index_single_note(
                note["path"],
                mtime=note.get("mtime", 0),
                ctime=note.get("ctime", 0),
            )
            if count > 0:
                total_chunks += count
                indexed_notes += 1
        except Exception as e:
            logger.error("Error indexing %s: %s", note["path"], e)
            errors += 1

        if (i + 1) % 10 == 0:
            logger.info(
                "Progress: %d/%d notes (%d chunks, %d errors)",
                i + 1, len(notes), total_chunks, errors,
            )

    elapsed = time.time() - start
    return {
        "total_notes": len(notes),
        "indexed_notes": indexed_notes,
        "total_chunks": total_chunks,
        "errors": errors,
        "elapsed_seconds": round(elapsed, 1),
    }
