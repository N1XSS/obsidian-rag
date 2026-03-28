"""Client for reading Obsidian notes — uses CouchDB for listing, Vault Bridge for content."""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


def _vb_headers() -> dict[str, str]:
    return {"X-API-Key": settings.vault_bridge_api_key}


def _couch_auth() -> tuple[str, str]:
    return (settings.couchdb_user, settings.couchdb_password)


def _couch_url(path: str = "") -> str:
    return f"{settings.couchdb_url}/{settings.couchdb_db}{path}"


async def list_all_notes() -> list[dict[str, Any]]:
    """List all note entries from CouchDB (read-only).

    Filters out chunks (h:), system docs, and deleted entries.
    Returns list of {path, type, size, mtime, ctime}.
    """
    notes: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=120, auth=_couch_auth()) as client:
        resp = await client.get(
            _couch_url("/_all_docs"),
            params={"include_docs": "true"},
        )
        resp.raise_for_status()
        data = resp.json()

        for row in data.get("rows", []):
            doc = row.get("doc", {})
            doc_id = row.get("id", "")

            # Skip chunks, system docs, internal files
            if doc_id.startswith("h:") or doc_id.startswith("_"):
                continue
            if doc_id in ("syncinfo", "obsydian_livesync_version"):
                continue
            if doc.get("type") not in ("plain", "newnote", "notes"):
                continue
            if doc.get("deleted"):
                continue
            # Only index text files (.md primarily)
            path = doc.get("path", doc_id)
            if not path.endswith((".md", ".txt", ".canvas")):
                continue

            notes.append({
                "path": path,
                "type": doc.get("type", "plain"),
                "size": doc.get("size", 0),
                "mtime": doc.get("mtime", 0),
                "ctime": doc.get("ctime", 0),
            })

    logger.info("Listed %d indexable notes from CouchDB", len(notes))
    return notes


async def get_note_content(path: str) -> dict[str, Any] | None:
    """Fetch a note's full content + references via Vault Bridge."""
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.get(
            f"{settings.vault_bridge_url}/api/notes/{path}/content",
            headers=_vb_headers(),
        )
        if resp.status_code == 404:
            return None
        if resp.status_code == 422:
            logger.warning("Encrypted note skipped: %s", path)
            return None
        resp.raise_for_status()
        return resp.json()


async def get_note_with_frontmatter(path: str) -> dict[str, Any] | None:
    """Fetch note with parsed frontmatter."""
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.get(
            f"{settings.vault_bridge_url}/api/notes/{path}",
            headers=_vb_headers(),
        )
        if resp.status_code in (404, 422):
            return None
        resp.raise_for_status()
        return resp.json()


async def stream_changes() -> AsyncIterator[dict[str, Any]]:
    """Connect to the Vault Bridge SSE changes stream."""
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream(
            "GET",
            f"{settings.vault_bridge_url}/api/events",
            headers=_vb_headers(),
        ) as resp:
            buffer = ""
            async for chunk in resp.aiter_text():
                buffer += chunk
                while "\n\n" in buffer:
                    event_str, buffer = buffer.split("\n\n", 1)
                    event = _parse_sse(event_str)
                    if event:
                        yield event


def _parse_sse(raw: str) -> dict[str, Any] | None:
    """Parse a single SSE event block."""
    data_line = None
    for line in raw.strip().split("\n"):
        if line.startswith("data:"):
            data_line = line[5:].strip()
    if not data_line:
        return None
    try:
        return json.loads(data_line)
    except json.JSONDecodeError:
        return None
