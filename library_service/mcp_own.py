"""Own stdio MCP server exposing search_library_docs over the same Retriever as /ask."""

from __future__ import annotations

import json
import logging
import os
import sys

from mcp.server import MCPServer

from .retrieval import VALID_MODES, Retriever

# stdout is strictly reserved for the MCP stdio JSON-RPC protocol.
logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="[mcp_own] %(levelname)s %(message)s")
logger = logging.getLogger("mcp_own")

_retriever: Retriever | None = None


def _get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        load_models = os.getenv("LIBRARY_MCP_LOAD_MODELS", "1") != "0"
        _retriever = Retriever(load_models=load_models)
    return _retriever


mcp = MCPServer("library-docs-mcp")


@mcp.tool(
    name="search_library_docs",
    description="Пошук у базі правил бібліотеки з урахуванням ролі сесії та чинності документів.",
)
def search_library_docs(query: str, mode: str = "hybrid+rerank", top_k: int = 3) -> str:
    """Search library documentation using the host-injected LIBRARY_SESSION_ROLE."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Query must not be empty")
    effective_mode = mode if mode in VALID_MODES else "hybrid+rerank"
    clamped_k = max(1, min(5, int(top_k)))
    # Role is ALWAYS read from host environment, never from tool arguments.
    role = os.getenv("LIBRARY_SESSION_ROLE", "reader")

    retriever = _get_retriever()
    res = retriever.search(clean_query, role, mode=effective_mode, top_k=clamped_k)
    payload = {
        "retrieval": res.mode_used,
        "fragments": [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "source": c.source,
                "text": c.clean_text,
            }
            for c in res.chunks
        ],
    }
    return json.dumps(payload, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")
