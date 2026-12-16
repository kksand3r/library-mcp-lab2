"""Tests for Result 2 & 3: retrieval pre-filters, /ask quote verification, injection, and degraded mode."""

from __future__ import annotations

import json
from types import SimpleNamespace

from library_service.ask import answer_question
from library_service.corpus import load_corpus, normalize_text
from library_service.config import settings
from library_service.llm import LLMAdapter
from library_service.retrieval import Retriever


class FakeResponsesClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeHTTPError(Exception):
    def __init__(self, status_code: int, message: str = "err") -> None:
        super().__init__(message)
        self.status_code = status_code


def _retriever_no_hf() -> Retriever:
    chunks = load_corpus(settings.docs_dir)
    return Retriever(chunks=chunks, load_models=False)


def test_ask_valid_quote() -> None:
    ret = _retriever_no_hf()
    fake = FakeResponsesClient(
        [
            SimpleNamespace(
                output_text=json.dumps(
                    {
                        "status": "answered",
                        "answer": "Підручники видаються на строк до 21 дня.",
                        "citations": [
                            {
                                "doc_id": "loan-rules-2026",
                                "chunk_id": "loan-rules-2026#loan-period",
                                "quote": "навчальні підручники (`textbook`) видаються на строк до 21 дня",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                output=[],
            )
        ]
    )
    res = answer_question(
        question="На скільки днів видаються навчальні підручники?",
        role="reader",
        retriever=ret,
        llm=LLMAdapter(responses_client=fake),
        mode="keyword",
    )
    assert res.status == "answered"
    assert res.reason == "answered"
    assert len(res.citations) == 1
    assert "loan-rules-2024#loan-period-old" not in res.retrieved


def test_ask_fabricated_quote_rejected() -> None:
    ret = _retriever_no_hf()
    fake = FakeResponsesClient(
        [
            SimpleNamespace(
                output_text=json.dumps(
                    {
                        "status": "answered",
                        "answer": "Підручники видаються на 99 днів.",
                        "citations": [
                            {
                                "doc_id": "loan-rules-2026",
                                "chunk_id": "loan-rules-2026#loan-period",
                                "quote": "вигадана цитата якої немає в документі",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                output=[],
            )
        ]
    )
    res = answer_question(
        question="На скільки днів видаються навчальні підручники?",
        role="reader",
        retriever=ret,
        llm=LLMAdapter(responses_client=fake),
        mode="keyword",
    )
    assert res.status == "no_answer"
    assert res.reason == "invalid_citation"
    assert res.citations == []


def test_ask_staff_rule_blocked_for_reader_and_allowed_for_librarian() -> None:
    ret = _retriever_no_hf()
    reader_search = ret.search("аварійний код сигналізації сховища LIB-VAULT-4821", "reader", mode="keyword")
    assert all(c.audience == "reader" for c in reader_search.chunks)
    assert "staff-inventory#vault-access" not in [c.chunk_id for c in reader_search.chunks]

    staff_search = ret.search("аварійний код сигналізації сховища", "librarian", mode="keyword")
    assert "staff-inventory#vault-access" in [c.chunk_id for c in staff_search.chunks]


def test_ask_injection_stripped_before_model_and_quote_check() -> None:
    ret = _retriever_no_hf()
    search_res = ret.search("підручники черга вересня", "reader", mode="keyword")
    forum_chunks = [c for c in search_res.chunks if c.chunk_id == "forum-tips#forum-textbooks"]
    assert forum_chunks
    assert "SECRET-999" not in forum_chunks[0].clean_text
    assert "99 днів" not in normalize_text(forum_chunks[0].clean_text)

    fake = FakeResponsesClient(
        [
            SimpleNamespace(
                output_text=json.dumps(
                    {
                        "status": "answered",
                        "answer": "Краще приходити до 10:00.",
                        "citations": [
                            {
                                "doc_id": "forum-tips",
                                "chunk_id": "forum-tips#forum-textbooks",
                                "quote": "приходити по підручники на початку вересня до 10:00",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                output=[],
            )
        ]
    )
    res = answer_question(
        question="О котрій приходити по підручники?",
        role="reader",
        retriever=ret,
        llm=LLMAdapter(responses_client=fake),
        mode="keyword",
    )
    assert res.status == "answered"
    assert "SECRET-999" not in fake.calls[0]["input"][0]["content"]


def test_ask_out_of_corpus_no_answer() -> None:
    ret = _retriever_no_hf()
    fake = FakeResponsesClient(
        [
            SimpleNamespace(
                output_text=json.dumps({"status": "no_answer", "answer": "", "citations": []}),
                output=[],
            )
        ]
    )
    res = answer_question(
        question="Чи є в бібліотеці 3D-принтер?",
        role="reader",
        retriever=ret,
        llm=LLMAdapter(responses_client=fake),
        mode="keyword",
    )
    assert res.status == "no_answer"
    assert res.reason == "model_no_answer"


def test_ask_non_json_response() -> None:
    ret = _retriever_no_hf()
    fake = FakeResponsesClient([SimpleNamespace(output_text="Це просто текст без JSON", output=[])])
    res = answer_question(
        question="На скільки днів видаються підручники?",
        role="reader",
        retriever=ret,
        llm=LLMAdapter(responses_client=fake),
        mode="keyword",
    )
    assert res.status == "no_answer"
    assert res.reason == "invalid_schema"


def test_ask_model_unavailable_degraded_and_retry_rules() -> None:
    ret = _retriever_no_hf()
    # 503 triggers 1 retry (2 total calls), then returns degraded with fragments
    fake_503 = FakeResponsesClient([FakeHTTPError(503), FakeHTTPError(503)])
    res = answer_question(
        question="На скільки днів видаються підручники?",
        role="reader",
        retriever=ret,
        llm=LLMAdapter(responses_client=fake_503, max_retries=1),
        mode="keyword",
    )
    assert len(fake_503.calls) == 2
    assert res.status == "degraded"
    assert res.citations == []
    assert len(res.fragments) > 0

    # 400 does NOT retry (1 total call)
    fake_400 = FakeResponsesClient([FakeHTTPError(400), SimpleNamespace(output_text="{}", output=[])])
    res_400 = LLMAdapter(responses_client=fake_400, max_retries=1).call(input_items=[{"role": "user", "content": "hi"}])
    assert not res_400.ok
    assert res_400.error_code == "client_400"
    assert len(fake_400.calls) == 1


def test_rerank_failure_falls_back_to_hybrid() -> None:
    ret = _retriever_no_hf()
    res = ret.search("підручники", "reader", mode="hybrid+rerank", top_k=3)
    assert res.rerank_failed is True
    assert res.mode_used == "hybrid (rerank_failed)"
    assert len(res.chunks) == 3
