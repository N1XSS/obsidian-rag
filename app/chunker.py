"""Markdown-aware chunking for Obsidian notes.

Strategy:
1. Parse YAML frontmatter → metadata
2. Split content by headings (H1-H3) into semantic sections
3. Large sections are sub-split by paragraphs
4. Each chunk carries rich metadata for filtering
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import yaml

from app.config import settings

HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)
WIKILINK_RE = re.compile(r"!?\[\[([^\]|#]+)(?:#[^\]|]*)?\|?[^\]]*\]\]")
FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)


@dataclass
class Chunk:
    text: str
    note_path: str
    heading_hierarchy: list[str] = field(default_factory=list)
    chunk_index: int = 0
    tags: list[str] = field(default_factory=list)
    folder: str = ""
    mtime: int = 0
    ctime: int = 0
    wikilinks: list[str] = field(default_factory=list)
    frontmatter: dict = field(default_factory=dict)


def parse_frontmatter(content: str) -> tuple[dict, str]:
    """Extract YAML frontmatter and return (metadata, body)."""
    match = FRONTMATTER_RE.match(content)
    if not match:
        return {}, content
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    body = content[match.end():]
    return meta, body


def extract_wikilinks(text: str) -> list[str]:
    """Extract unique wikilink targets from text."""
    return list(dict.fromkeys(WIKILINK_RE.findall(text)))


def _split_by_headings(body: str) -> list[tuple[list[str], str]]:
    """Split markdown body into sections by headings.

    Returns list of (heading_hierarchy, section_text).
    """
    sections: list[tuple[list[str], str]] = []
    current_hierarchy: list[str] = []
    last_pos = 0

    for match in HEADING_RE.finditer(body):
        # Flush previous section
        if match.start() > last_pos:
            text = body[last_pos:match.start()].strip()
            if text:
                sections.append((list(current_hierarchy), text))

        level = len(match.group(1))
        heading = match.group(2).strip()

        # Update hierarchy
        current_hierarchy = current_hierarchy[:level - 1]
        while len(current_hierarchy) < level - 1:
            current_hierarchy.append("")
        current_hierarchy.append(heading)

        last_pos = match.end()

    # Flush final section
    remaining = body[last_pos:].strip()
    if remaining:
        sections.append((list(current_hierarchy), remaining))

    if not sections and body.strip():
        sections.append(([], body.strip()))

    return sections


def _split_large_section(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split a large section by paragraphs with overlap."""
    paragraphs = re.split(r"\n\s*\n", text)
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if current and len(current) + len(para) + 2 > max_chars:
            chunks.append(current)
            # Overlap: keep tail of previous chunk
            if overlap > 0 and len(current) > overlap:
                current = current[-overlap:] + "\n\n" + para
            else:
                current = para
        else:
            current = current + "\n\n" + para if current else para

    if current:
        chunks.append(current)

    return chunks


def chunk_note(
    content: str,
    path: str,
    mtime: int = 0,
    ctime: int = 0,
) -> list[Chunk]:
    """Split a note into semantic chunks with metadata."""
    frontmatter, body = parse_frontmatter(content)

    tags = frontmatter.get("tags", [])
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",")]
    tags = [str(t).strip().lstrip("#") for t in tags if t]

    folder = "/".join(path.split("/")[:-1]) if "/" in path else ""
    wikilinks = extract_wikilinks(body)

    max_chars = settings.chunk_max_chars
    overlap = settings.chunk_overlap_chars

    sections = _split_by_headings(body)
    chunks: list[Chunk] = []

    for hierarchy, section_text in sections:
        # Add heading context as prefix
        heading_prefix = ""
        if hierarchy:
            heading_prefix = " > ".join(h for h in hierarchy if h) + "\n\n"

        if len(section_text) <= max_chars:
            chunks.append(Chunk(
                text=heading_prefix + section_text,
                note_path=path,
                heading_hierarchy=hierarchy,
                tags=tags,
                folder=folder,
                mtime=mtime,
                ctime=ctime,
                wikilinks=wikilinks,
                frontmatter=frontmatter,
            ))
        else:
            sub_chunks = _split_large_section(section_text, max_chars, overlap)
            for sub_text in sub_chunks:
                chunks.append(Chunk(
                    text=heading_prefix + sub_text,
                    note_path=path,
                    heading_hierarchy=hierarchy,
                    tags=tags,
                    folder=folder,
                    mtime=mtime,
                    ctime=ctime,
                    wikilinks=wikilinks,
                    frontmatter=frontmatter,
                ))

    # Assign indices
    for i, chunk in enumerate(chunks):
        chunk.chunk_index = i

    # If note is empty or only frontmatter, create a single chunk with title
    if not chunks and frontmatter:
        title = frontmatter.get("title", path.split("/")[-1].replace(".md", ""))
        chunks.append(Chunk(
            text=f"Nota: {title}\nTags: {', '.join(tags)}" if tags else f"Nota: {title}",
            note_path=path,
            tags=tags,
            folder=folder,
            mtime=mtime,
            ctime=ctime,
            wikilinks=wikilinks,
            frontmatter=frontmatter,
        ))

    return chunks
