"""External Open Library stdio MCP adapter (no API key, no personal data)."""

from __future__ import annotations

import json
import logging
import sys

import httpx
from mcp.server import MCPServer

logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="[mcp_external] %(levelname)s %(message)s")
logger = logging.getLogger("mcp_external")

OPENLIBRARY_SEARCH_URL = "https://openlibrary.org/search.json"
MAX_RESPONSE_BYTES = 256 * 1024

mcp = MCPServer("openlibrary-mcp")


@mcp.tool(
    name="search_open_library",
    description="Пошук книг у зовнішньому публічному каталозі Open Library (тільки читання).",
)
async def search_open_library(query: str, limit: int = 3) -> str:
    """Search public Open Library catalog without sending any personal data."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Query must not be empty")
    clamped_limit = max(1, min(5, int(limit)))

    async with httpx.AsyncClient(timeout=8.0) as client:
        resp = await client.get(
            OPENLIBRARY_SEARCH_URL,
            params={"q": clean_query, "limit": clamped_limit, "fields": "key,title,author_name,first_publish_year,isbn"},
        )
        resp.raise_for_status()
        if len(resp.content) > MAX_RESPONSE_BYTES:
            data = json.loads(resp.content[:MAX_RESPONSE_BYTES].decode("utf-8", errors="ignore"))
        else:
            data = resp.json()

    docs = data.get("docs", [])[:clamped_limit]
    items = []
    for d in docs:
        key = d.get("key", "")
        authors = d.get("author_name") or []
        isbns = d.get("isbn") or []
        items.append(
            {
                "title": d.get("title", "Без назви"),
                "author": authors[0] if authors else "Невідомий автор",
                "first_publish_year": d.get("first_publish_year"),
                "isbn": isbns[0] if isbns else None,
                "source_url": f"https://openlibrary.org{key}" if key else "https://openlibrary.org",
            }
        )
    return json.dumps({"source": "Open Library", "items": items}, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")
