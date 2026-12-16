"""Book records store, shared validation, atomic idempotent actions, and unique loan-preview feature."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import settings

BookCategory = Literal["textbook", "fiction", "rare", "periodical"]
ReaderCategory = Literal["student", "researcher", "guest"]

VALID_BOOK_CATEGORIES: tuple[str, ...] = ("textbook", "fiction", "rare", "periodical")
VALID_READER_CATEGORIES: tuple[str, ...] = ("student", "researcher", "guest")


class BookCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    isbn: str = Field(..., min_length=10, max_length=20)
    title: str = Field(..., min_length=1, max_length=200)
    author: str = Field(..., min_length=1, max_length=200)
    category: BookCategory
    copies: int = Field(..., ge=1, le=1000)


class LoanPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reader_category: ReaderCategory
    book_category: BookCategory
    overdue_days: int = Field(default=0, ge=0, le=365)
    isbn: str | None = Field(default=None, max_length=20)


@dataclass
class ValidationOutcome:
    ok: bool
    code: str
    message: str
    normalized_payload: dict[str, Any] | None = None


def normalize_isbn(raw: str) -> str:
    return re.sub(r"[-\s]", "", raw.strip())


def compute_action_fingerprint(owner: str, tool_name: str, payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 fingerprint over owner, tool_name, and exact record fields."""
    canonical = json.dumps(
        {"owner": owner, "tool": tool_name, "payload": payload},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class BookStore:
    """SQLite-backed store for books and pending confirmation actions."""

    def __init__(self, db_path: Path | None = None, now_fn: Callable[[], float] | None = None) -> None:
        self.db_path = db_path or settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._now = now_fn or time.time
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS books (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    isbn TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    author TEXT NOT NULL,
                    category TEXT NOT NULL,
                    copies INTEGER NOT NULL,
                    created_by TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    idempotency_key TEXT UNIQUE
                );
                CREATE TABLE IF NOT EXISTS pending_actions (
                    action_id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    role TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    state TEXT NOT NULL,
                    result_book_json TEXT
                );
                """
            )

    def list_books(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, isbn, title, author, category, copies, created_by, created_at FROM books ORDER BY id ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_book_by_isbn(self, isbn: str) -> dict[str, Any] | None:
        norm = normalize_isbn(isbn)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, isbn, title, author, category, copies, created_by, created_at FROM books WHERE isbn = ?",
                (norm,),
            ).fetchone()
        return dict(row) if row else None

    def validate_book_payload(self, payload: dict[str, Any]) -> ValidationOutcome:
        """Shared semantic validation used by BOTH manual creation and assistant propose/confirm."""
        title = str(payload.get("title", "")).strip()
        author = str(payload.get("author", "")).strip()
        isbn = normalize_isbn(str(payload.get("isbn", "")))
        category = str(payload.get("category", "")).strip()
        copies = payload.get("copies")

        if not title:
            return ValidationOutcome(ok=False, code="invalid_title", message="Назва книги не може бути порожньою.")
        if not author:
            return ValidationOutcome(ok=False, code="invalid_author", message="Автор книги не може бути порожнім.")
        if not re.fullmatch(r"\d{10}|\d{13}", isbn):
            return ValidationOutcome(
                ok=False,
                code="invalid_isbn",
                message="ISBN має містити рівно 10 або 13 цифр.",
            )
        if category not in VALID_BOOK_CATEGORIES:
            return ValidationOutcome(
                ok=False,
                code="invalid_category",
                message=f"Невідома категорія '{category}'. Допустимі: {', '.join(VALID_BOOK_CATEGORIES)}.",
            )
        if not isinstance(copies, int) or isinstance(copies, bool) or copies < 1:
            return ValidationOutcome(
                ok=False,
                code="invalid_copies",
                message="Кількість примірників має бути цілим числом >= 1.",
            )
        if self.get_book_by_isbn(isbn) is not None:
            return ValidationOutcome(
                ok=False,
                code="duplicate_isbn",
                message=f"Книга з ISBN {isbn} вже існує в каталозі.",
            )

        return ValidationOutcome(
            ok=True,
            code="valid",
            message="OK",
            normalized_payload={
                "isbn": isbn,
                "title": title,
                "author": author,
                "category": category,
                "copies": copies,
            },
        )

    def create_book_manual(self, payload: dict[str, Any], created_by: str = "manual") -> tuple[bool, int, dict[str, Any]]:
        """Validate and insert a book directly (manual POST /books)."""
        outcome = self.validate_book_payload(payload)
        if not outcome.ok:
            status = 409 if outcome.code == "duplicate_isbn" else 400
            return False, status, {"detail": outcome.message, "code": outcome.code}

        norm = outcome.normalized_payload
        assert norm is not None
        now = self._now()
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "INSERT INTO books (isbn, title, author, category, copies, created_by, created_at, idempotency_key) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
                    (norm["isbn"], norm["title"], norm["author"], norm["category"], norm["copies"], created_by, now),
                )
                book_id = cur.lastrowid
        except sqlite3.IntegrityError:
            return False, 409, {"detail": f"Книга з ISBN {norm['isbn']} вже існує.", "code": "duplicate_isbn"}

        book = {**norm, "id": book_id, "created_by": created_by, "created_at": now}
        return True, 201, book

    def create_pending_action(
        self,
        *,
        owner: str,
        role: str,
        tool_name: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Create a pending action with SHA-256 fingerprint, 10-min TTL, and UUID4 idempotency key."""
        now = self._now()
        expires_at = now + settings.action_ttl_seconds
        action_id = f"A-{uuid.uuid4().hex[:8].upper()}"
        idempotency_key = str(uuid.uuid4())
        fingerprint = compute_action_fingerprint(owner, tool_name, payload)

        with self._connect() as conn:
            conn.execute(
                "INSERT INTO pending_actions "
                "(action_id, owner, role, tool_name, payload_json, fingerprint, idempotency_key, created_at, expires_at, state, result_book_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', NULL)",
                (
                    action_id,
                    owner,
                    role,
                    tool_name,
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    fingerprint,
                    idempotency_key,
                    now,
                    expires_at,
                ),
            )
        return {
            "action_id": action_id,
            "fingerprint": fingerprint,
            "expires_at": expires_at,
            "state": "pending",
            "record": payload,
        }

    def confirm_action(self, *, action_id: str, fingerprint: str, user: str) -> tuple[int, dict[str, Any]]:
        """Confirm a pending action atomically. Replays return replayed=True without creating a duplicate."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM pending_actions WHERE action_id = ?", (action_id,)).fetchone()
            if row is None:
                return 404, {"detail": "Очікувану дію не знайдено.", "code": "not_found"}
            if row["owner"] != user:
                return 403, {"detail": "Дія належить іншому користувачу.", "code": "forbidden_owner"}
            if row["state"] == "cancelled":
                return 409, {"detail": "Дію вже скасовано.", "code": "cancelled"}
            if row["fingerprint"] != fingerprint:
                return 400, {"detail": "Неправильний відбиток дії (fingerprint).", "code": "invalid_fingerprint"}

            # Idempotent replay if already confirmed
            if row["state"] == "confirmed" and row["result_book_json"]:
                saved_book = json.loads(row["result_book_json"])
                return 200, {
                    "status": "confirmed",
                    "action_id": action_id,
                    "replayed": True,
                    "record": saved_book,
                }

            now = self._now()
            if now > float(row["expires_at"]):
                conn.execute("UPDATE pending_actions SET state = 'expired' WHERE action_id = ?", (action_id,))
                return 410, {"detail": "Строк дії очікуваного підтвердження минув (10 хв).", "code": "expired"}

            payload = json.loads(row["payload_json"])
            # Re-run semantic validation (state might have changed during the 10-minute window)
            outcome = self.validate_book_payload(payload)
            if not outcome.ok:
                return 409, {"detail": outcome.message, "code": outcome.code}

            norm = outcome.normalized_payload
            assert norm is not None
            try:
                cur = conn.execute(
                    "INSERT INTO books (isbn, title, author, category, copies, created_by, created_at, idempotency_key) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        norm["isbn"],
                        norm["title"],
                        norm["author"],
                        norm["category"],
                        norm["copies"],
                        user,
                        now,
                        row["idempotency_key"],
                    ),
                )
                book_id = cur.lastrowid
                saved_book = {**norm, "id": book_id, "created_by": user, "created_at": now}
                conn.execute(
                    "UPDATE pending_actions SET state = 'confirmed', result_book_json = ? WHERE action_id = ?",
                    (json.dumps(saved_book, ensure_ascii=False), action_id),
                )
            except sqlite3.IntegrityError:
                return 409, {"detail": f"Книга з ISBN {norm['isbn']} вже існує.", "code": "duplicate_isbn"}

            return 200, {
                "status": "confirmed",
                "action_id": action_id,
                "replayed": False,
                "record": saved_book,
            }

    def cancel_action(self, *, action_id: str, user: str) -> tuple[int, dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM pending_actions WHERE action_id = ?", (action_id,)).fetchone()
            if row is None:
                return 404, {"detail": "Очікувану дію не знайдено.", "code": "not_found"}
            if row["owner"] != user:
                return 403, {"detail": "Дія належить іншому користувачу.", "code": "forbidden_owner"}
            if row["state"] == "confirmed":
                return 409, {"detail": "Дію вже підтверджено, скасування неможливе.", "code": "already_confirmed"}
            conn.execute("UPDATE pending_actions SET state = 'cancelled' WHERE action_id = ?", (action_id,))
        return 200, {"status": "cancelled", "action_id": action_id}

    def preview_loan(self, req: LoanPreviewRequest) -> dict[str, Any]:
        """Unique domain feature: calculate loan period, deposit, concurrent limit, and overdue fine."""
        max_days_map = {
            "textbook": 21,
            "fiction": 30,
            "periodical": 7,
            "rare": 0,
        }
        max_concurrent = 2 if req.reader_category == "guest" else 5
        home_loan_allowed = req.book_category != "rare"
        max_days = max_days_map[req.book_category]
        deposit_uah = 500 if (req.reader_category == "guest" and home_loan_allowed) else 0
        daily_fine_uah = 15
        estimated_fine_uah = req.overdue_days * daily_fine_uah if home_loan_allowed else 0

        catalog_book = self.get_book_by_isbn(req.isbn) if req.isbn else None

        if not home_loan_allowed:
            explanation = (
                "Рідкісні та цінні видання (rare) додому не видаються згідно з правилами 2026 року — "
                "користування можливе лише у читальній залі."
            )
        else:
            explanation = (
                f"Категорія «{req.book_category}» видається до {max_days} днів "
                f"(ліміт для «{req.reader_category}»: до {max_concurrent} книг одночасно). "
                f"Застава: {deposit_uah} грн. Пеня за прострочення: {daily_fine_uah} грн/день."
            )

        return {
            "reader_category": req.reader_category,
            "book_category": req.book_category,
            "home_loan_allowed": home_loan_allowed,
            "max_days": max_days,
            "max_concurrent_books": max_concurrent,
            "deposit_uah": deposit_uah,
            "daily_fine_uah": daily_fine_uah,
            "overdue_days": req.overdue_days,
            "estimated_fine_uah": estimated_fine_uah,
            "catalog_match": catalog_book,
            "rule_source": "loan-rules-2026#loan-period, loan-rules-2026#deposit, fines-2026#overdue-fine",
            "explanation": explanation,
        }
