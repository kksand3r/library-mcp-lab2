"""Tests for Result 4: assistant tool contracts, 3-level validation, confirmation flow, and unique feature."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from library_service.app import create_app
from library_service.assistant import reset_conversations
from library_service.corpus import load_corpus
from library_service.config import settings
from library_service.llm import LLMAdapter
from library_service.records import BookStore
from library_service.retrieval import Retriever


class FakeAssistantLLM:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_client(tmp_path: Path, llm_responses: list[object], clock: FakeClock | None = None):
    reset_conversations()
    store = BookStore(db_path=tmp_path / "books.db", now_fn=clock)
    ret = Retriever(chunks=load_corpus(settings.docs_dir), load_models=False)
    fake_client = FakeAssistantLLM(llm_responses)
    llm = LLMAdapter(responses_client=fake_client, max_retries=0)
    app = create_app(store=store, retriever=ret, llm=llm)
    return TestClient(app), store, fake_client


def test_extra_field_and_unknown_tool_and_second_turn_call_id(tmp_path: Path) -> None:
    call_1 = {"type": "function_call", "call_id": "call_extra_1", "name": "propose_book",
              "arguments": json.dumps({"isbn": "9780140449136", "title": "Одіссея", "author": "Гомер",
                                       "category": "fiction", "copies": 1, "role": "librarian"})}
    call_2 = {"type": "function_call", "call_id": "call_unk_2", "name": "delete_everything", "arguments": "{}"}
    client, store, fake_llm = _make_client(
        tmp_path,
        [
            SimpleNamespace(output_text="", output=[call_1, call_2]),
            SimpleNamespace(output_text="Інструменти не пройшли перевірку.", output=[]),
        ],
    )
    r = client.post("/assistant", json={"message": "Тест"}, headers={"X-Demo-User": "u1", "X-Demo-Role": "librarian"})
    assert r.status_code == 200
    body = r.json()
    assert body["results"][0]["code"] == "invalid_shape"
    assert body["results"][1]["code"] == "unknown_tool"
    assert len(store.list_books()) == 0

    # Verify second LLM call contains function_call and function_call_output with matching call_id and tool_choice="none"
    second_call = fake_llm.calls[1]
    assert second_call["tool_choice"] == "none"
    outputs = [it for it in second_call["input"] if it.get("type") == "function_call_output"]
    assert {o["call_id"] for o in outputs} == {"call_extra_1", "call_unk_2"}


def test_reader_cannot_propose_book(tmp_path: Path) -> None:
    call = {"type": "function_call", "call_id": "call_p1", "name": "propose_book",
            "arguments": json.dumps({"isbn": "9780140449136", "title": "Одіссея", "author": "Гомер",
                                     "category": "fiction", "copies": 2})}
    client, store, _ = _make_client(
        tmp_path,
        [
            SimpleNamespace(output_text="", output=[call]),
            SimpleNamespace(output_text="У вас недостатньо прав.", output=[]),
        ],
    )
    r = client.post("/assistant", json={"message": "Додай книгу"}, headers={"X-Demo-User": "u1", "X-Demo-Role": "reader"})
    assert r.status_code == 200
    body = r.json()
    assert body["results"][0]["code"] == "forbidden_role"
    assert body["pending"] == []
    assert len(store.list_books()) == 0


def test_confirm_flow_idempotency_and_guards(tmp_path: Path) -> None:
    clock = FakeClock(1000.0)
    call = {"type": "function_call", "call_id": "call_ok", "name": "propose_book",
            "arguments": json.dumps({"isbn": "9780140449136", "title": "Одіссея", "author": "Гомер",
                                     "category": "fiction", "copies": 2})}
    client, store, _ = _make_client(
        tmp_path,
        [
            SimpleNamespace(output_text="", output=[call]),
            SimpleNamespace(output_text="Підготував пропозицію.", output=[]),
        ],
        clock=clock,
    )
    r = client.post("/assistant", json={"message": "Додай Одіссею"}, headers={"X-Demo-User": "lib1", "X-Demo-Role": "librarian"})
    pending = r.json()["pending"]
    assert len(pending) == 1
    assert len(store.list_books()) == 0

    aid = pending[0]["action_id"]
    fp = pending[0]["fingerprint"]

    # Wrong fingerprint rejected
    r_bad_fp = client.post(f"/actions/{aid}/confirm", json={"fingerprint": "0" * 64}, headers={"X-Demo-User": "lib1"})
    assert r_bad_fp.status_code == 400
    assert len(store.list_books()) == 0

    # Wrong user rejected
    r_other = client.post(f"/actions/{aid}/confirm", json={"fingerprint": fp}, headers={"X-Demo-User": "other-user"})
    assert r_other.status_code == 403
    assert len(store.list_books()) == 0

    # Valid confirm creates exactly 1 record
    r_ok = client.post(f"/actions/{aid}/confirm", json={"fingerprint": fp}, headers={"X-Demo-User": "lib1"})
    assert r_ok.status_code == 200
    assert r_ok.json()["replayed"] is False
    assert len(store.list_books()) == 1

    # Replay confirm returns replayed=True and does NOT create a second record
    r_rep = client.post(f"/actions/{aid}/confirm", json={"fingerprint": fp}, headers={"X-Demo-User": "lib1"})
    assert r_rep.status_code == 200
    assert r_rep.json()["replayed"] is True
    assert len(store.list_books()) == 1


def test_expired_ttl_and_duplicate_between_propose_and_confirm(tmp_path: Path) -> None:
    clock = FakeClock(5000.0)
    call1 = {"type": "function_call", "call_id": "c1", "name": "propose_book",
             "arguments": json.dumps({"isbn": "9780140449136", "title": "Одіссея", "author": "Гомер",
                                      "category": "fiction", "copies": 1})}
    call2 = {"type": "function_call", "call_id": "c2", "name": "propose_book",
             "arguments": json.dumps({"isbn": "9789660378452", "title": "Кобзар", "author": "Шевченко",
                                      "category": "fiction", "copies": 1})}
    client, store, _ = _make_client(
        tmp_path,
        [
            SimpleNamespace(output_text="", output=[call1]),
            SimpleNamespace(output_text="Ок 1", output=[]),
            SimpleNamespace(output_text="", output=[call2]),
            SimpleNamespace(output_text="Ок 2", output=[]),
        ],
        clock=clock,
    )
    r1 = client.post("/assistant", json={"message": "1"}, headers={"X-Demo-User": "lib1", "X-Demo-Role": "librarian"})
    a1 = r1.json()["pending"][0]
    clock.advance(601.0)  # Past 10 minutes
    r_exp = client.post(f"/actions/{a1['action_id']}/confirm", json={"fingerprint": a1["fingerprint"]}, headers={"X-Demo-User": "lib1"})
    assert r_exp.status_code == 410
    assert len(store.list_books()) == 0

    # Propose book 2, then manually insert same ISBN before confirm
    r2 = client.post("/assistant", json={"message": "2"}, headers={"X-Demo-User": "lib1", "X-Demo-Role": "librarian"})
    a2 = r2.json()["pending"][0]
    r_man = client.post("/books", json={"isbn": "9789660378452", "title": "Кобзар", "author": "Шевченко", "category": "fiction", "copies": 1})
    assert r_man.status_code == 201
    r_dup = client.post(f"/actions/{a2['action_id']}/confirm", json={"fingerprint": a2["fingerprint"]}, headers={"X-Demo-User": "lib1"})
    assert r_dup.status_code == 409
    assert len(store.list_books()) == 1


def test_assistant_degraded_and_unique_loan_preview(tmp_path: Path) -> None:
    client, store, _ = _make_client(tmp_path, [RuntimeError("boom")])
    r = client.post("/assistant", json={"message": "Додай книгу"}, headers={"X-Demo-User": "lib1", "X-Demo-Role": "librarian"})
    assert r.status_code == 200
    assert r.json()["status"] == "degraded"
    assert r.json()["pending"] == []
    assert len(store.list_books()) == 0

    # Unique feature: loan-preview
    r_lp = client.post("/books/loan-preview", json={"reader_category": "guest", "book_category": "textbook", "overdue_days": 4})
    assert r_lp.status_code == 200
    d = r_lp.json()
    assert d["home_loan_allowed"] is True
    assert d["max_days"] == 21
    assert d["deposit_uah"] == 500
    assert d["estimated_fine_uah"] == 60
