"""LLM adapter using the OpenAI Responses API with timeout, bounded retry, and clean failure codes."""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import settings


@dataclass
class FunctionCallProposal:
    call_id: str
    name: str
    arguments: str


@dataclass
class LLMResult:
    ok: bool
    output_text: str = ""
    function_calls: list[FunctionCallProposal] = field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None


class ResponsesClientProtocol(Protocol):
    """Minimal protocol matching OpenAI SDK's client.responses.create."""

    def create(self, **kwargs: Any) -> Any: ...


def _is_transient_error(exc: Exception) -> tuple[bool, str]:
    """Classify an exception as transient (retryable once) vs permanent 4xx."""
    status = getattr(exc, "status_code", None)
    if status is None:
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None)
    if isinstance(status, int):
        if status == 429:
            return True, "rate_limit"
        if 500 <= status < 600:
            return True, f"server_{status}"
        if 400 <= status < 500:
            return False, f"client_{status}"
    name = type(exc).__name__.lower()
    if "timeout" in name or "timed out" in str(exc).lower():
        return True, "timeout"
    if "connection" in name or "network" in name:
        return True, "connection_error"
    return True, "transient_error"


def _extract_response(response: Any) -> LLMResult:
    output_text = getattr(response, "output_text", "") or ""
    calls: list[FunctionCallProposal] = []
    for item in getattr(response, "output", None) or []:
        item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
        if item_type == "function_call":
            if isinstance(item, dict):
                call_id = item.get("call_id", "")
                name = item.get("name", "")
                arguments = item.get("arguments", "{}")
            else:
                call_id = getattr(item, "call_id", "")
                name = getattr(item, "name", "")
                arguments = getattr(item, "arguments", "{}")
            calls.append(FunctionCallProposal(call_id=call_id, name=name, arguments=arguments))
    return LLMResult(ok=True, output_text=output_text, function_calls=calls)


class LLMAdapter:
    """Adapter around OpenAI/OpenRouter Responses API with store=False, timeout, and 1 transient retry."""

    def __init__(
        self,
        responses_client: ResponsesClientProtocol | None = None,
        model: str | None = None,
        timeout_s: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self._custom_client = responses_client
        self.timeout_s = timeout_s if timeout_s is not None else settings.llm_timeout_s
        self.max_retries = max_retries if max_retries is not None else settings.llm_max_retries
        self.model = model

    def _resolve_client_and_model(self) -> tuple[Any, str] | tuple[None, str]:
        if self._custom_client is not None:
            return self._custom_client, self.model or settings.openrouter_model
        if settings.force_degraded:
            return None, "forced_degraded"

        openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()

        if openrouter_key:
            from openai import OpenAI

            client = OpenAI(
                api_key=openrouter_key,
                base_url=settings.openrouter_base_url,
                timeout=self.timeout_s,
            )
            return client.responses, self.model or settings.openrouter_model

        if openai_key:
            from openai import OpenAI

            client = OpenAI(api_key=openai_key, timeout=self.timeout_s)
            return client.responses, self.model or settings.openai_model

        return None, "missing_api_key"

    def call(
        self,
        *,
        input_items: list[dict[str, Any]],
        instructions: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> LLMResult:
        """Invoke Responses API (store=False) with bounded retry on transient failures only."""
        client, model_or_err = self._resolve_client_and_model()
        if client is None:
            return LLMResult(
                ok=False,
                error_code="model_unavailable",
                error_message=f"LLM недоступна: {model_or_err}",
            )

        kwargs: dict[str, Any] = {
            "model": model_or_err,
            "input": input_items,
            "store": False,
            "timeout": self.timeout_s,
        }
        if instructions:
            kwargs["instructions"] = instructions
        if tools is not None:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice

        attempts = 1 + self.max_retries
        last_code = "model_unavailable"
        last_msg = ""

        for attempt in range(attempts):
            try:
                resp = client.create(**kwargs)
                return _extract_response(resp)
            except Exception as exc:
                transient, code = _is_transient_error(exc)
                last_code = code
                last_msg = str(exc)
                if not transient or attempt >= attempts - 1:
                    break
                # Jittered backoff before single retry
                time.sleep(0.25 + random.uniform(0.05, 0.25))

        return LLMResult(ok=False, error_code=last_code, error_message=last_msg)
