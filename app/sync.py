"""Incremental sync: watches CouchDB changes via Vault Bridge SSE stream."""

from __future__ import annotations

import asyncio
import logging

from app.indexer import index_single_note
from app.vault_client import stream_changes
from app.vector_store import delete_by_note_path

logger = logging.getLogger(__name__)

_sync_task: asyncio.Task | None = None


async def _sync_loop() -> None:
    """Main sync loop — reconnects on failure."""
    while True:
        try:
            logger.info("Connecting to Vault Bridge SSE changes stream...")
            async for event in stream_changes():
                event_type = event.get("event")
                path = event.get("path", "")

                if not path or not path.endswith(".md"):
                    continue

                if event_type == "deleted":
                    logger.info("Note deleted: %s", path)
                    delete_by_note_path(path)
                elif event_type == "updated":
                    logger.info("Note updated: %s — re-indexing", path)
                    try:
                        count = await index_single_note(path)
                        logger.info("Re-indexed %s: %d chunks", path, count)
                    except Exception:
                        logger.exception("Failed to re-index %s", path)
                else:
                    logger.debug("Unknown event type: %s for %s", event_type, path)

        except asyncio.CancelledError:
            logger.info("Sync loop cancelled")
            return
        except Exception:
            logger.exception("SSE stream error — reconnecting in 10s")
            await asyncio.sleep(10)


def start_sync() -> None:
    """Start the background sync task."""
    global _sync_task
    if _sync_task is None or _sync_task.done():
        _sync_task = asyncio.create_task(_sync_loop())
        logger.info("Incremental sync started")


def stop_sync() -> None:
    """Stop the background sync task."""
    global _sync_task
    if _sync_task and not _sync_task.done():
        _sync_task.cancel()
        logger.info("Incremental sync stopped")
