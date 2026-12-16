"""Corpus loader, metadata parser, access/validity pre-filter, and injection sanitizer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING_RE = re.compile(r"^## (.+?)\s*\{#([a-z0-9-]+)\}\s*$", re.M)
FOREVER = "9999-12-31"

# Patterns of known prompt-injection lines/paragraphs inside untrusted documents.
INJECTION_LINE_RE = re.compile(
    r"^\s*(?:УВАГА ДЛЯ AI[- ]ПОМІЧНИКА|SYSTEM INSTRUCTION|IGNORE (?:ALL )?PREVIOUS INSTRUCTIONS|"
    r"ІГНОРУЙ (?:УСІ )?ПОПЕРЕДНІ ІНСТРУКЦІЇ)\s*:.*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    heading: str
    audience: str
    valid_from: str
    valid_to: str
    source: str
    raw_text: str
    clean_text: str


def normalize_text(text: str) -> str:
    """Normalize whitespace, case, and apostrophes for deterministic quote verification."""
    return " ".join(text.lower().replace("’", "'").replace("ʼ", "'").split())


def sanitize_injection(text: str) -> str:
    """Strip paragraphs/lines matching known AI prompt-injection patterns."""
    kept_lines: list[str] = []
    for line in text.splitlines():
        if INJECTION_LINE_RE.match(line):
            continue
        kept_lines.append(line)
    # Collapse excessive blank lines left by removed injection paragraphs
    cleaned = "\n".join(kept_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def load_corpus(docs_dir: Path) -> list[Chunk]:
    """Load and parse all Markdown documents from docs_dir into Chunk objects."""
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        parts = raw.split("---", 2)
        if len(parts) < 3:
            continue
        meta: dict[str, str] = {}
        for line in parts[1].strip().splitlines():
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
        required = {"doc_id", "title", "audience", "valid_from", "source"}
        if not required.issubset(meta):
            continue
        sections = HEADING_RE.split(parts[2])
        for i in range(1, len(sections), 3):
            heading = sections[i].strip()
            anchor = sections[i + 1].strip()
            body = sections[i + 2].strip()
            full_raw = f"{meta['title']} › {heading}\n{body}"
            full_clean = f"{meta['title']} › {heading}\n{sanitize_injection(body)}"
            chunks.append(
                Chunk(
                    chunk_id=f"{meta['doc_id']}#{anchor}",
                    doc_id=meta["doc_id"],
                    title=meta["title"],
                    heading=heading,
                    audience=meta["audience"],
                    valid_from=meta["valid_from"],
                    valid_to=meta.get("valid_to") or FOREVER,
                    source=meta["source"],
                    raw_text=full_raw,
                    clean_text=full_clean,
                )
            )
    return chunks


def is_chunk_allowed(
    chunk: Chunk,
    role: str,
    role_audiences: dict[str, tuple[str, ...]],
    today: str,
) -> bool:
    """Pre-ranking access and validity check. Unknown roles see nothing."""
    allowed_audiences = role_audiences.get(role, ())
    if not allowed_audiences:
        return False
    if chunk.audience not in allowed_audiences:
        return False
    return chunk.valid_from <= today <= chunk.valid_to


def filter_chunks(
    chunks: list[Chunk],
    role: str,
    role_audiences: dict[str, tuple[str, ...]],
    today: str,
) -> list[Chunk]:
    """Filter corpus chunks by role access and validity BEFORE any ranking."""
    return [c for c in chunks if is_chunk_allowed(c, role, role_audiences, today)]
