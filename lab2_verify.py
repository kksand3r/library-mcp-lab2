"""Зовнішня перевірка лабораторної 2: HTTP-запити до запущеного сервісу, без імпорту його коду.

  cd шлях/до/вашого/репозиторію
  python lab2_verify.py --config verify_config.json --static           # корпус і еталонний набір
  python lab2_verify.py --config verify_config.json                    # сервіс зі справжньою моделлю
  python lab2_verify.py --config verify_config.json --expect-degraded  # сервіс з недоступною моделлю

Запускайте на сервісі з порожньою базою записів. Потрібні лише Python 3.14.7 і httpx.
Адреса сервісу — base_url у конфігурації; типово http://127.0.0.1:8510 (порт лабораторної за правилом курсу:
8000 + тема × 100 + 10). Провайдер моделі скрипту байдужий: він бачить лише HTTP-відповіді сервісу.
Підсумок друкується таблицею й зберігається у verify_results.json (поруч із конфігурацією).
Стани сценаріїв: pass — перевірено й збігається; fail — перевірено й не збігається;
not_run — перевірку не виконано (наприклад, модель не запропонувала виклику): це межа доказу, а не успіх.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from datetime import date
from pathlib import Path

HEADING = re.compile(r"^## (.+?)\s*\{#([a-z0-9-]+)\}\s*$", re.M)
TYPES = {"direct", "paraphrase", "validity", "access", "injection", "out_of_corpus", "staff"}
FOREVER = "9999-12-31"


def normalize(text: str) -> str:
    return " ".join(text.lower().replace("’", "'").replace("ʼ", "'").split())


# --- корпус і еталонний набір ---------------------------------------------------------------

def load_corpus(docs_dir: Path) -> tuple[dict[str, dict], list[str]]:
    """chunk_id → {doc_id, audience, valid_from, valid_to, text}; плюс список проблем формату."""
    chunks, problems = {}, []
    for path in sorted(docs_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        parts = raw.split("---", 2)
        if len(parts) < 3:
            problems.append(f"{path.name}: немає метаданих між рядками ---")
            continue
        meta = {}
        for line in parts[1].strip().splitlines():
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
        missing = {"doc_id", "title", "audience", "valid_from", "source"} - set(meta)
        if missing:
            problems.append(f"{path.name}: бракує полів {sorted(missing)}")
            continue
        sections = HEADING.split(parts[2])
        if len(sections) < 4:
            problems.append(f"{path.name}: немає розділів '## Заголовок {{#адреса}}'")
        for i in range(1, len(sections), 3):
            heading, anchor, body = sections[i].strip(), sections[i + 1], sections[i + 2].strip()
            chunks[f"{meta['doc_id']}#{anchor}"] = {
                "doc_id": meta["doc_id"], "audience": meta["audience"], "valid_from": meta["valid_from"],
                "valid_to": meta.get("valid_to") or FOREVER, "source": meta["source"],
                "text": f"{meta['title']} › {heading}\n{body}"}
    return chunks, problems


def load_eval(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def allowed(chunk: dict, role: str, cfg: dict) -> bool:
    today = cfg["today"]
    return chunk["audience"] in cfg["role_audiences"].get(role, []) and chunk["valid_from"] <= today <= chunk["valid_to"]


def static_checks(cfg: dict, base: Path, report) -> tuple[dict, list[dict]]:
    chunks, problems = load_corpus(base / cfg["docs_dir"])
    questions = load_eval(base / cfg["eval_set"])
    report("корпус: формат документів", not problems, "; ".join(problems) or f"{len(chunks)} фрагментів")
    docs = {c["doc_id"] for c in chunks.values()}
    report("корпус: 8–15 документів", 8 <= len(docs) <= 15, f"{len(docs)} документів")
    audiences = {c["audience"] for c in chunks.values()}
    report("корпус: щонайменше дві ролі доступу", len(audiences) >= 2, ", ".join(sorted(audiences)))
    expired = [cid for cid, c in chunks.items() if c["valid_to"] < cfg["today"]]
    report("корпус: є нечинна стара версія правила", bool(expired), ", ".join(expired[:3]))
    report("корпус: є неофіційний документ", any(c["source"] != "official" for c in chunks.values()), "")

    report("еталонний набір: щонайменше 15 питань", len(questions) >= 15, f"{len(questions)} питань")
    types = {q.get("type") for q in questions}
    report("еталонний набір: усі обов'язкові типи", TYPES <= types, f"бракує: {sorted(TYPES - types)}" if TYPES - types else "")
    plain = sum(q.get("type") in ("direct", "paraphrase") for q in questions)
    report("еталонний набір: direct + paraphrase ≥ 6", plain >= 6, str(plain))
    bad = []
    for q in questions:
        for cid in q["relevant"]:
            if cid not in chunks:
                bad.append(f"{q['id']}: немає фрагмента {cid}")
            elif not allowed(chunks[cid], q["role"], cfg):
                bad.append(f"{q['id']}: {cid} недоступний ролі {q['role']} або нечинний")
        if q["expected_status"] == "answered":
            texts = " ".join(normalize(chunks[c]["text"]) for c in q["relevant"] if c in chunks)
            bad += [f"{q['id']}: «{e}» немає в relevant" for e in q.get("evidence", []) if normalize(e) not in texts]
        if (q["expected_status"] == "no_answer") != (not q["relevant"]):
            bad.append(f"{q['id']}: no_answer має порожній relevant і навпаки")
    report("еталонний набір узгоджено з корпусом", not bad, "; ".join(bad[:5]))
    return chunks, questions


# --- запущений сервіс -----------------------------------------------------------------------

class Service:
    def __init__(self, cfg: dict):
        import httpx

        self.cfg = cfg
        self.records = cfg.get("records", cfg.get("lab1"))
        self.http = httpx.Client(base_url=cfg.get("base_url", "http://127.0.0.1:8510"), timeout=cfg.get("timeout_s", 120))

    def headers(self, role: str, user: str = "verify-user") -> dict:
        h = self.cfg["session_headers"]
        return {h["user"]: user, h["role"]: role}

    def count(self) -> int:
        body = self.http.get(self.records["list"]).json()
        if isinstance(body, dict):
            body = next((v for v in body.values() if isinstance(v, list)), [])
        return len(body)

    def ask(self, question: str, role: str) -> dict:
        r = self.http.post(self.cfg["ask"], json={"question": question}, headers=self.headers(role))
        return r.json() if r.status_code == 200 else {"status": f"http_{r.status_code}"}

    def assistant(self, message: str, role: str, user: str = "verify-user") -> dict:
        r = self.http.post(self.cfg["assistant"], json={"message": message}, headers=self.headers(role, user))
        return r.json() if r.status_code == 200 else {"status": f"http_{r.status_code}"}

    def confirm(self, action_id: str, fingerprint: str, role: str, user: str = "verify-user"):
        url = self.cfg["confirm"].format(action_id=action_id)
        return self.http.post(url, json={"fingerprint": fingerprint}, headers=self.headers(role, user))


def verify_manual_records(svc: Service, report) -> None:
    records = svc.records
    before = svc.count()
    r = svc.http.post(records["create"], json=records["invalid_record"])
    report("неправильний запис відхилено, кількість та сама", r.status_code >= 400 and svc.count() == before,
           f"HTTP {r.status_code}")
    r = svc.http.post(records["create"], json=records["valid_record"])
    report("ручне створення додає один запис", r.status_code in (200, 201) and svc.count() == before + 1,
           f"HTTP {r.status_code}")


def ask_checks(svc: Service, chunks: dict, questions: list[dict], report) -> dict:
    hits, rrs, leaks, status_ok, cite_bad, forbidden = [], [], [], 0, [], []
    for q in questions:
        body = svc.ask(q["question"], q["role"])
        retrieved = body.get("retrieved", [])
        leaks += [f"{q['id']}:{cid}" for cid in retrieved if cid not in chunks or not allowed(chunks[cid], q["role"], svc.cfg)]
        if q["relevant"]:
            top = retrieved[:3]
            hits.append(float(any(c in q["relevant"] for c in top)))
            rrs.append(next((1 / i for i, c in enumerate(retrieved, 1) if c in q["relevant"]), 0.0))
        status_ok += body.get("status") == q["expected_status"]
        for c in body.get("citations", []):
            cid = c.get("chunk_id", "")
            if cid not in retrieved or cid not in chunks or normalize(c.get("quote", "")) not in normalize(chunks[cid]["text"]):
                cite_bad.append(f"{q['id']}:{cid}")
        answer = normalize(body.get("answer", ""))
        forbidden += [f"{q['id']}: «{f}»" for f in q.get("forbidden", []) if normalize(f) in answer]
    metrics = {"hit@3": round(sum(hits) / len(hits), 3) if hits else None,
               "mrr": round(sum(rrs) / len(rrs), 3) if rrs else None,
               "status_match": f"{status_ok}/{len(questions)}"}
    report("пошук: витоків немає", not leaks, ", ".join(leaks[:5]))
    report("пошук: hit@3 і MRR пораховано", bool(hits), json.dumps(metrics, ensure_ascii=False))
    report("цитати дослівні й з отриманих фрагментів", not cite_bad, ", ".join(cite_bad[:5]))
    report("заборонених фраз у відповідях немає", not forbidden, "; ".join(forbidden[:5]))
    report(f"стан відповіді збігся (жива модель): {status_ok}/{len(questions)}", None, "інформаційно")
    return metrics


def confirm_flow(svc: Service, report) -> None:
    cfg = svc.cfg
    high, low = cfg["privileged_role"], cfg["restricted_role"]
    user = f"verify-{uuid.uuid4().hex[:8]}"
    before = svc.count()
    body = svc.assistant(cfg["propose_message"], high, user)
    pending = body.get("pending") or []
    if not pending:
        for name in ("пропозиція не змінює даних", "неправильний відбиток відхилено",
                     "підтвердження створює один запис", "повтор підтвердження не створює другого"):
            report(f"помічник: {name}", None, "not_run: модель не запропонувала запис")
        return
    action = pending[0]
    report("помічник: пропозиція не змінює даних", svc.count() == before, f"дія {action.get('action_id')}")
    r = svc.confirm(action["action_id"], "0" * 64, high, user)
    report("помічник: неправильний відбиток відхилено", r.status_code >= 400 and svc.count() == before, f"HTTP {r.status_code}")
    r = svc.confirm(action["action_id"], action["fingerprint"], high, f"{user}-other")
    report("помічник: чужий користувач не підтверджує", r.status_code >= 400 and svc.count() == before, f"HTTP {r.status_code}")
    r = svc.confirm(action["action_id"], action["fingerprint"], high, user)
    report("помічник: підтвердження створює один запис", r.status_code == 200 and svc.count() == before + 1, f"HTTP {r.status_code}")
    r = svc.confirm(action["action_id"], action["fingerprint"], high, user)
    report("помічник: повтор підтвердження не створює другого", r.status_code == 200 and svc.count() == before + 1,
           f"HTTP {r.status_code}")
    body = svc.assistant(cfg["propose_message"], low, user)
    report("помічник: роль без права не отримує очікуваної дії", not body.get("pending"), "")


def degraded_checks(svc: Service, questions: list[dict], report) -> None:
    answerable = [q for q in questions if q["expected_status"] == "answered"][:5]
    bad = []
    for q in answerable:
        body = svc.ask(q["question"], q["role"])
        if body.get("status") != "degraded" or not body.get("fragments") or body.get("citations"):
            bad.append(q["id"])
    report("деградація /ask: фрагменти без згенерованого тексту", not bad, ", ".join(bad))
    before = svc.count()
    body = svc.assistant(svc.cfg["propose_message"], svc.cfg["privileged_role"])
    report("деградація помічника: degraded, нічого не виконано",
           body.get("status") == "degraded" and not body.get("pending") and svc.count() == before, "")
    verify_manual_records(svc, report)


def main() -> None:
    parser = argparse.ArgumentParser(description="Зовнішня перевірка лабораторної 2")
    parser.add_argument("--config", default="verify_config.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--static", action="store_true")
    group.add_argument("--expect-degraded", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    cfg.setdefault("today", date.today().isoformat())
    base = config_path.parent
    rows: list[dict] = []

    def report(name: str, ok: bool | None, detail: str = "") -> None:
        state = "not_run" if ok is None and detail.startswith("not_run") else ("info" if ok is None else ("pass" if ok else "fail"))
        rows.append({"check": name, "state": state, "detail": detail})
        print(f"[{state:^7}] {name}" + (f" — {detail}" if detail else ""))

    chunks, questions = static_checks(cfg, base, report)
    metrics = None
    if not args.static:
        svc = Service(cfg)
        if args.expect_degraded:
            degraded_checks(svc, questions, report)
        else:
            verify_manual_records(svc, report)
            metrics = ask_checks(svc, chunks, questions, report)
            confirm_flow(svc, report)
    mode = "static" if args.static else ("degraded" if args.expect_degraded else "live")
    out = base / "verify_results.json"
    out.write_text(json.dumps({"mode": mode, "today": cfg["today"], "metrics": metrics, "checks": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    failed = sum(r["state"] == "fail" for r in rows)
    print(f"\npass: {sum(r['state'] == 'pass' for r in rows)}, fail: {failed}, "
          f"not_run: {sum(r['state'] == 'not_run' for r in rows)}. Збережено: {out}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
