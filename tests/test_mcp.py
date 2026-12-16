"""Tests for the 3 MCP servers: Own MCP (stdio), Filesystem MCP (Node.js 2.1.0), and External Open Library MCP."""

from __future__ import annotations

import os
import sys

import pytest

from library_service.config import settings
from library_service.corpus import load_corpus
from library_service.mcp_clients import ExternalOpenLibraryMCPClient, FilesystemMCPClient, OwnMCPClient
from library_service.retrieval import Retriever


@pytest.mark.asyncio
async def test_own_mcp_stdio_and_access_and_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIBRARY_MCP_LOAD_MODELS", "0")
    client = OwnMCPClient()

    # 1. Successful search as reader
    res_reader = await client.search_docs(query="аварійний код сигналізації LIB-VAULT-4821", role="reader", mode="keyword")
    assert res_reader.ok is True
    assert res_reader.trace[0]["tools"] == ["search_library_docs"]
    chunk_ids = [f["chunk_id"] for f in res_reader.data["fragments"]]
    assert "staff-inventory#vault-access" not in chunk_ids

    # 2. Same result as direct Retriever.search()
    direct = Retriever(chunks=load_corpus(settings.docs_dir), load_models=False).search(
        "навчальні підручники", "reader", mode="keyword", top_k=3
    )
    res_direct_cmp = await client.search_docs(query="навчальні підручники", role="reader", mode="keyword")
    assert [f["chunk_id"] for f in res_direct_cmp.data["fragments"]] == [c.chunk_id for c in direct.chunks]

    # 3. Unknown tool rejected by host BEFORE starting server
    res_unknown = await client.search_docs(query="тест", role="reader", tool_name="evil_tool")
    assert res_unknown.ok is False
    assert res_unknown.error_code == "forbidden_mcp_tool"

    # 4. Unstartable server returns failed (mcp_unavailable), not empty list
    broken_client = OwnMCPClient(python_exe="nonexistent_python_binary_xyz")
    res_broken = await broken_client.search_docs(query="тест", role="reader")
    assert res_broken.ok is False
    assert res_broken.error_code == "mcp_unavailable"


@pytest.mark.asyncio
async def test_filesystem_mcp_real_compare_and_guards(tmp_path) -> None:
    fs = FilesystemMCPClient()
    if not fs.is_installed():
        pytest.skip("@modelcontextprotocol/server-filesystem not installed")

    # 1. tools/list shows allowed vs blocked tools
    status, tools_data = await fs.list_server_tools()
    assert status == 200
    by_name = {t["name"]: t["allowed"] for t in tools_data["tools"]}
    assert by_name.get("list_directory") is True
    assert by_name.get("read_text_file") is True
    assert by_name.get("write_file") is False

    # 2. Real compare_editions detects changed, unchanged, added, removed
    code, cmp_data = await fs.compare_editions("previous.json", "current.json")
    assert code == 200
    kinds = {c["field"]: c["kind"] for c in cmp_data["changes"]}
    assert kinds["textbook_loan_days"] == "changed"
    assert kinds["daily_fine_uah"] == "unchanged"
    assert kinds["online_renewal_days"] == "added"
    assert kinds["paper_card_fee_uah"] == "removed"

    # 3. Same edition pair rejected
    same_code, _ = await fs.compare_editions("current.json", "current.json")
    assert same_code == 400

    # 4. Path traversal rejected
    trav_code, _ = await fs.compare_editions("../secrets.json", "current.json")
    assert trav_code == 400

    # 5. Missing file returns 503
    miss_code, _ = await fs.compare_editions("missing.json", "current.json")
    assert miss_code == 503


@pytest.mark.asyncio
async def test_external_mcp_guards_and_mock_success(monkeypatch: pytest.MonkeyPatch) -> None:
    ext = ExternalOpenLibraryMCPClient()

    # 1. Forbidden tool name rejected by host
    res_bad = await ext.search(query="Kobzar", tool_name="write_open_library")
    assert res_bad.ok is False
    assert res_bad.error_code == "forbidden_mcp_tool"

    # 2. Unavailable server binary -> mcp_unavailable
    broken = ExternalOpenLibraryMCPClient(python_exe="nonexistent_python_xyz")
    res_down = await broken.search(query="Kobzar")
    assert res_down.ok is False
    assert res_down.error_code == "mcp_unavailable"

    # 3. Timeout simulated with 0.001s timeout
    slow = ExternalOpenLibraryMCPClient(timeout_s=0.001)
    res_to = await slow.search(query="Kobzar")
    assert res_to.ok is False
    assert res_to.error_code == "mcp_timeout"
