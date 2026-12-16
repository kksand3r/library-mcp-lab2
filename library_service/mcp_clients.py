"""Host MCP clients for Own MCP, Filesystem MCP (@modelcontextprotocol/server-filesystem 2.1.0), and External Open Library MCP."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .config import BASE_DIR, settings


@dataclass
class MCPCallResult:
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)


def _parse_mcp_text(result: Any) -> tuple[bool, str]:
    is_err = bool(getattr(result, "is_error", getattr(result, "isError", False)))
    texts = []
    for item in getattr(result, "content", None) or []:
        t = getattr(item, "text", None)
        if t is not None:
            texts.append(t)
    return (not is_err), "\n".join(texts)


async def _run_stdio_call(
    *,
    command: str,
    args: list[str],
    env: dict[str, str] | None,
    allowed_tools: set[str],
    tool_name: str,
    tool_args: dict[str, Any],
    timeout_s: float,
) -> MCPCallResult:
    if tool_name not in allowed_tools:
        return MCPCallResult(
            ok=False,
            error_code="forbidden_mcp_tool",
            error_message=f"Інструмент MCP '{tool_name}' заборонено політикою host.",
        )

    params = StdioServerParameters(command=command, args=args, env=env)
    trace: list[dict[str, Any]] = []

    async def _exec() -> MCPCallResult:
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_resp = await session.list_tools()
                server_tool_names = [t.name for t in tools_resp.tools]
                trace.append({"step": "tools/list", "tools": server_tool_names})
                if tool_name not in server_tool_names:
                    return MCPCallResult(
                        ok=False,
                        error_code="mcp_tool_not_found",
                        error_message=f"Інструмент '{tool_name}' відсутній на сервері MCP.",
                        trace=trace,
                    )
                call_resp = await session.call_tool(tool_name, tool_args)
                ok, raw_text = _parse_mcp_text(call_resp)
                trace.append({"step": "tools/call", "tool": tool_name, "ok": ok})
                if not ok:
                    return MCPCallResult(
                        ok=False,
                        error_code="mcp_tool_error",
                        error_message=raw_text or "Помилка виконання інструмента MCP.",
                        trace=trace,
                    )
                try:
                    data = json.loads(raw_text) if raw_text else {}
                except json.JSONDecodeError:
                    data = {"raw": raw_text}
                return MCPCallResult(ok=True, data=data, trace=trace)

    try:
        return await asyncio.wait_for(_exec(), timeout=timeout_s)
    except asyncio.TimeoutError:
        return MCPCallResult(
            ok=False,
            error_code="mcp_timeout",
            error_message=f"Час очікування MCP ({timeout_s} с) вичерпано.",
            trace=trace,
        )
    except FileNotFoundError as exc:
        return MCPCallResult(
            ok=False,
            error_code="mcp_unavailable",
            error_message=f"Не знайдено виконуваний файл MCP: {exc}",
            trace=trace,
        )
    except Exception as exc:
        return MCPCallResult(
            ok=False,
            error_code="mcp_unavailable",
            error_message=f"Сервер MCP недоступний: {exc}",
            trace=trace,
        )


class OwnMCPClient:
    """Client for our own stdio MCP server (library_service.mcp_own)."""

    ALLOWED_TOOLS = {"search_library_docs"}

    def __init__(self, python_exe: str | None = None, timeout_s: float | None = None) -> None:
        self.python_exe = python_exe or sys.executable
        self.timeout_s = timeout_s if timeout_s is not None else settings.mcp_timeout_s

    async def search_docs(
        self,
        *,
        query: str,
        role: str,
        mode: str = "hybrid+rerank",
        top_k: int = 3,
        tool_name: str = "search_library_docs",
    ) -> MCPCallResult:
        env = dict(os.environ)
        env["LIBRARY_SESSION_ROLE"] = role
        return await _run_stdio_call(
            command=self.python_exe,
            args=["-m", "library_service.mcp_own"],
            env=env,
            allowed_tools=self.ALLOWED_TOOLS,
            tool_name=tool_name,
            tool_args={"query": query, "mode": mode, "top_k": top_k},
            timeout_s=self.timeout_s,
        )


class FilesystemMCPClient:
    """Client for @modelcontextprotocol/server-filesystem 2.1.0 with strict allowlist & path guards."""

    ALLOWED_TOOLS = {"list_directory", "read_text_file"}
    MAX_FILE_BYTES = 32 * 1024

    def __init__(self, docs_dir: Path | None = None, timeout_s: float | None = None) -> None:
        self.docs_dir = (docs_dir or settings.mcp_docs_dir).resolve()
        self.timeout_s = timeout_s if timeout_s is not None else settings.mcp_timeout_s
        self.server_script = BASE_DIR / "node_modules" / "@modelcontextprotocol" / "server-filesystem" / "dist" / "index.js"

    def is_installed(self) -> bool:
        return self.server_script.exists()

    def _safe_target(self, filename: str) -> Path:
        if not filename or "/" in filename or "\\" in filename or ".." in filename:
            raise ValueError(f"Небезпечне або некоректне ім'я файлу: {filename}")
        candidate = (self.docs_dir / filename).resolve()
        if candidate.parent != self.docs_dir:
            raise ValueError(f"Вихід за межі дозволеної папки заборонено: {filename}")
        return candidate

    def get_config_info(self) -> dict[str, Any]:
        return {
            "docs_dir": str(self.docs_dir),
            "installed": self.is_installed(),
            "server_package": "@modelcontextprotocol/server-filesystem@2.1.0",
            "allowed_tools": sorted(self.ALLOWED_TOOLS),
            "blocked_tools": [
                "write_file",
                "edit_file",
                "create_directory",
                "move_file",
                "read_multiple_files",
                "search_files",
            ],
            "max_file_bytes": self.MAX_FILE_BYTES,
        }

    async def list_server_tools(self) -> tuple[int, dict[str, Any]]:
        if not self.is_installed():
            return 503, {"detail": "Filesystem MCP не встановлено (server_not_installed).", "code": "server_not_installed"}

        params = StdioServerParameters(command="node", args=[str(self.server_script), str(self.docs_dir)])

        async def _exec() -> list[dict[str, Any]]:
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    resp = await session.list_tools()
                    return [
                        {
                            "name": t.name,
                            "allowed": t.name in self.ALLOWED_TOOLS,
                            "description": t.description,
                        }
                        for t in resp.tools
                    ]

        try:
            tools = await asyncio.wait_for(_exec(), timeout=self.timeout_s)
            return 200, {"tools": tools, "allowed_tools": sorted(self.ALLOWED_TOOLS)}
        except Exception as exc:
            return 503, {"detail": f"Filesystem MCP недоступний: {exc}", "code": "mcp_unavailable"}

    async def compare_editions(
        self,
        previous_file: str = "previous.json",
        current_file: str = "current.json",
    ) -> tuple[int, dict[str, Any]]:
        """Read both JSON editions strictly via Filesystem MCP and compute structured diff with JSON Pointers."""
        if not self.is_installed():
            return 503, {"detail": "Filesystem MCP не встановлено.", "code": "server_not_installed"}
        try:
            prev_path = self._safe_target(previous_file)
            curr_path = self._safe_target(current_file)
        except ValueError as exc:
            return 400, {"detail": str(exc), "code": "invalid_path"}

        if previous_file == current_file:
            return 400, {"detail": "Потрібно обрати дві різні редакції для порівняння.", "code": "same_edition"}

        params = StdioServerParameters(command="node", args=[str(self.server_script), str(self.docs_dir)])
        trace: list[dict[str, Any]] = []

        async def _exec() -> tuple[int, dict[str, Any]]:
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools_resp = await session.list_tools()
                    available = {t.name for t in tools_resp.tools}
                    trace.append({"step": "tools/list", "count": len(available)})

                    # 1. list_directory (allowlist check before call)
                    if "list_directory" not in self.ALLOWED_TOOLS or "list_directory" not in available:
                        return 403, {"detail": "list_directory заборонено або відсутній", "code": "forbidden_mcp_tool"}
                    dir_res = await session.call_tool("list_directory", {"path": str(self.docs_dir)})
                    dir_ok, dir_txt = _parse_mcp_text(dir_res)
                    trace.append({"step": "tools/call", "tool": "list_directory", "ok": dir_ok})
                    if not dir_ok:
                        return 503, {"detail": dir_txt, "code": "mcp_read_error"}

                    # 2 & 3. read_text_file for both editions
                    loaded: dict[str, dict[str, Any]] = {}
                    for fname, fpath in ((previous_file, prev_path), (current_file, curr_path)):
                        if "read_text_file" not in self.ALLOWED_TOOLS or "read_text_file" not in available:
                            return 403, {"detail": "read_text_file заборонено", "code": "forbidden_mcp_tool"}
                        r = await session.call_tool("read_text_file", {"path": str(fpath)})
                        ok, content = _parse_mcp_text(r)
                        trace.append({"step": "tools/call", "tool": "read_text_file", "file": fname, "ok": ok})
                        if not ok:
                            return 503, {"detail": f"Не вдалося прочитати {fname}: {content}", "code": "file_not_found"}
                        if len(content.encode("utf-8")) > self.MAX_FILE_BYTES:
                            return 400, {"detail": f"Файл {fname} перевищує ліміт 32 KiB.", "code": "file_too_large"}
                        try:
                            parsed = json.loads(content)
                        except json.JSONDecodeError as exc:
                            return 422, {"detail": f"Пошкоджений JSON у {fname}: {exc}", "code": "invalid_json"}
                        if not isinstance(parsed, dict):
                            return 422, {"detail": f"{fname} має бути JSON-об'єктом.", "code": "invalid_schema"}
                        loaded[fname] = parsed

                    prev_data = loaded[previous_file]
                    curr_data = loaded[current_file]
                    all_keys = sorted(set(prev_data.keys()) | set(curr_data.keys()))
                    changes: list[dict[str, Any]] = []
                    for key in all_keys:
                        in_prev = key in prev_data
                        in_curr = key in curr_data
                        if in_prev and in_curr:
                            kind = "unchanged" if prev_data[key] == curr_data[key] else "changed"
                        elif in_curr:
                            kind = "added"
                        else:
                            kind = "removed"
                        changes.append(
                            {
                                "field": key,
                                "kind": kind,
                                "previous": prev_data.get(key) if in_prev else None,
                                "current": curr_data.get(key) if in_curr else None,
                                "sources": {
                                    "previous": f"{previous_file}#/{key}" if in_prev else None,
                                    "current": f"{current_file}#/{key}" if in_curr else None,
                                },
                            }
                        )
                    return 200, {
                        "previous_file": previous_file,
                        "current_file": current_file,
                        "changes": changes,
                        "trace": trace,
                    }

        try:
            return await asyncio.wait_for(_exec(), timeout=self.timeout_s)
        except asyncio.TimeoutError:
            return 503, {"detail": "Час очікування Filesystem MCP вичерпано.", "code": "mcp_timeout"}
        except Exception as exc:
            return 503, {"detail": f"Помилка Filesystem MCP: {exc}", "code": "mcp_unavailable"}


class ExternalOpenLibraryMCPClient:
    """Client for external Open Library stdio MCP adapter (library_service.mcp_external)."""

    ALLOWED_TOOLS = {"search_open_library"}

    def __init__(self, python_exe: str | None = None, timeout_s: float | None = None) -> None:
        self.python_exe = python_exe or sys.executable
        self.timeout_s = timeout_s if timeout_s is not None else settings.mcp_timeout_s

    async def search(
        self,
        *,
        query: str,
        limit: int = 3,
        tool_name: str = "search_open_library",
    ) -> MCPCallResult:
        return await _run_stdio_call(
            command=self.python_exe,
            args=["-m", "library_service.mcp_external"],
            env=dict(os.environ),
            allowed_tools=self.ALLOWED_TOOLS,
            tool_name=tool_name,
            tool_args={"query": query, "limit": limit},
            timeout_s=self.timeout_s,
        )
