"""FastAPI application for the Library Lab 2 service."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .ask import AskResponse, answer_question
from .assistant import run_assistant_turn
from .config import settings
from .llm import LLMAdapter
from .mcp_clients import ExternalOpenLibraryMCPClient, FilesystemMCPClient, OwnMCPClient
from .records import BookStore, LoanPreviewRequest
from .retrieval import Retriever

load_dotenv()

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(..., min_length=1, max_length=500)
    mode: str = Field(default="hybrid+rerank")


class AssistantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(..., min_length=1, max_length=1000)
    conversation_id: str | None = Field(default=None, max_length=64)


class ConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fingerprint: str = Field(..., min_length=10, max_length=128)


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    previous_file: str = "previous.json"
    current_file: str = "current.json"


def create_app(
    *,
    store: BookStore | None = None,
    retriever: Retriever | None = None,
    llm: LLMAdapter | None = None,
    own_mcp: OwnMCPClient | None = None,
    fs_mcp: FilesystemMCPClient | None = None,
    ext_mcp: ExternalOpenLibraryMCPClient | None = None,
) -> FastAPI:
    app = FastAPI(title="Бібліотека++ (Lab 2)", version="0.1.0")

    load_models = os.getenv("LIBRARY_LOAD_MODELS", "1") != "0"
    app.state.store = store or BookStore()
    app.state.retriever = retriever or Retriever(load_models=load_models)
    app.state.llm = llm or LLMAdapter()
    app.state.own_mcp = own_mcp or OwnMCPClient()
    app.state.fs_mcp = fs_mcp or FilesystemMCPClient()
    app.state.ext_mcp = ext_mcp or ExternalOpenLibraryMCPClient()

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, Any]:
        ret: Retriever = app.state.retriever
        return {
            "status": "ok",
            "embedder_loaded": ret.embedder is not None,
            "reranker_loaded": ret.reranker is not None,
            "rerank_load_error": ret.rerank_load_error,
            "fs_mcp_installed": app.state.fs_mcp.is_installed(),
        }

    @app.get("/books")
    def list_books() -> dict[str, Any]:
        return {"books": app.state.store.list_books()}

    @app.post("/books", status_code=201)
    async def create_book(
        request: Request,
        x_demo_user: str = Header(default="manual-user"),
    ) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Некоректний JSON")
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Очікується JSON-об'єкт")
        ok, status_code, payload = app.state.store.create_book_manual(body, created_by=x_demo_user)
        if not ok:
            raise HTTPException(status_code=status_code, detail=payload["detail"])
        return JSONResponse(status_code=status_code, content=payload)

    @app.post("/books/loan-preview")
    def loan_preview(req: LoanPreviewRequest) -> dict[str, Any]:
        return app.state.store.preview_loan(req)

    @app.post("/ask", response_model=AskResponse)
    def ask(
        req: AskRequest,
        x_demo_role: str = Header(default="reader"),
    ) -> AskResponse:
        return answer_question(
            question=req.question,
            role=x_demo_role,
            retriever=app.state.retriever,
            llm=app.state.llm,
            mode=req.mode,
        )

    @app.post("/assistant")
    async def assistant(
        req: AssistantRequest,
        x_demo_user: str = Header(default="demo-user"),
        x_demo_role: str = Header(default="reader"),
    ) -> dict[str, Any]:
        return await run_assistant_turn(
            message=req.message,
            role=x_demo_role,
            user=x_demo_user,
            conversation_id=req.conversation_id,
            store=app.state.store,
            llm=app.state.llm,
            own_mcp=app.state.own_mcp,
            fs_mcp=app.state.fs_mcp,
            ext_mcp=app.state.ext_mcp,
        )

    @app.post("/actions/{action_id}/confirm")
    def confirm_action(
        action_id: str,
        req: ConfirmRequest,
        x_demo_user: str = Header(default="demo-user"),
    ) -> JSONResponse:
        status_code, payload = app.state.store.confirm_action(
            action_id=action_id,
            fingerprint=req.fingerprint,
            user=x_demo_user,
        )
        return JSONResponse(status_code=status_code, content=payload)

    @app.post("/actions/{action_id}/cancel")
    def cancel_action(
        action_id: str,
        x_demo_user: str = Header(default="demo-user"),
    ) -> JSONResponse:
        status_code, payload = app.state.store.cancel_action(action_id=action_id, user=x_demo_user)
        return JSONResponse(status_code=status_code, content=payload)

    @app.get("/files/config")
    def files_config() -> dict[str, Any]:
        return app.state.fs_mcp.get_config_info()

    @app.get("/files/tools")
    async def files_tools() -> JSONResponse:
        status_code, payload = await app.state.fs_mcp.list_server_tools()
        return JSONResponse(status_code=status_code, content=payload)

    @app.post("/files/compare")
    async def files_compare(req: CompareRequest | None = None) -> JSONResponse:
        r = req or CompareRequest()
        status_code, payload = await app.state.fs_mcp.compare_editions(
            previous_file=r.previous_file,
            current_file=r.current_file,
        )
        return JSONResponse(status_code=status_code, content=payload)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("library_service.app:app", host=settings.host, port=settings.port, reload=False)
