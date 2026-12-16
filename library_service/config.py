"""Configuration constants for the Library Lab 2 service."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8510
    docs_dir: Path = BASE_DIR / "data" / "docs"
    eval_set_path: Path = BASE_DIR / "data" / "eval" / "questions.jsonl"
    mcp_docs_dir: Path = BASE_DIR / "data" / "mcp-documents"
    db_path: Path = BASE_DIR / "data" / "books.db"
    today: str = "2026-11-02"

    # Roles & access control
    role_audiences: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "reader": ("reader",),
            "librarian": ("reader", "staff"),
        }
    )
    privileged_roles: tuple[str, ...] = ("librarian",)

    # Local Hugging Face models
    embedding_model_name: str = "intfloat/multilingual-e5-small"
    reranker_model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

    # LLM provider config (model and URL live in code, NOT in .env)
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "nvidia/nemotron-3.5-lightning:free"
    openai_model: str = "gpt-4o-mini"
    llm_timeout_s: float = 20.0
    llm_max_retries: int = 1

    # Pending action & MCP limits
    action_ttl_seconds: int = 600
    mcp_timeout_s: float = 10.0
    mcp_max_bytes: int = 32 * 1024

    @property
    def force_degraded(self) -> bool:
        return os.getenv("LIBRARY_FORCE_DEGRADED", "").lower() in ("1", "true", "yes")


settings = Settings()
