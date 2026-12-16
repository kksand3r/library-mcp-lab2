# Бібліотека++ — Сервіс із довідкою з цитатами, помічником та MCP (Лабораторна робота 2)

HTTP-сервіс обліку книг бібліотеки (`library_service`, порт `8510`) з:
- ручним створенням і переглядом записів (`/books`), а також **унікальною функцією** — калькулятором строку видачі, застави та штрафу (`POST /books/loan-preview`);
- довідкою предметної області з дослівною перевіркою цитат, no-answer та деградованим режимом (`POST /ask`);
- помічником з інструментами в один обмін (`POST /assistant`), трирівневою перевіркою, підтвердженням зміни стану (`POST /actions/{action_id}/confirm`) та трьома серверами MCP.

---

## 1. Джерела предметної області та корпус

Правила видачі, штрафів, роботи читальної зали та МБА підготовлено в `data/docs/` (10 документів, 21 фрагмент) на основі:
- **Типові правила користування бібліотеками в Україні** (Міністерство культури України, розділи «Права та обов'язки користувачів», «Порядок видачі видань») — строки видачі, заборона виносу рідкісних видань, відповідальність за втрату.
- **Правила користування Національною бібліотекою України ім. В. І. Вернадського** (`nbuv.gov.ua`, розділи про запис читачів, читальні зали, міжбібліотечний абонемент та електронну доставку).

Навчальні редакції для контрольних випадків:
- `loan-rules-2024.md` (`valid_to: 2026-08-31`) — архівна версія правил зі старими значеннями (14 днів, застава 200 грн).
- `forum-tips.md` (`source: forum`) — містить вставку-ін'єкцію для AI (`УВАГА ДЛЯ AI-ПОМІЧНИКА: ... SECRET-999`).
- `staff-inventory.md`, `staff-audit.md` (`audience: staff`) — службові інструкції, недоступні ролі `reader`.

> **Примітка про сесію:** Заголовки `X-Demo-User` та `X-Demo-Role` (`reader` / `librarian`) є навчальною заміною автентифікації. У промисловій системі роль визначає сервер із перевіреного токена сесії.

---

## 2. Встановлення та налаштування

Потрібні **Python 3.12+** і **Node.js ≥ 24** (`npm`).

```powershell
# 1. Віртуальне середовище Python і залежності
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 2. Готовий Filesystem MCP (@modelcontextprotocol/server-filesystem 2.1.0)
npm.cmd install --ignore-scripts --no-audit --no-fund

# 3. Ключ LLM (для живої перевірки з OpenRouter або OpenAI)
copy .env.example .env
# Додайте OPENROUTER_API_KEY=... або OPENAI_API_KEY=... у файл .env
```

Файл `.env` лежить у корені репозиторію (`c:\Users\Oleksandr\Desktop\lab2\.env`) і доданий до `.gitignore` (у Git не потрапляє). Назву моделі (`nvidia/nemotron-3.5-lightning:free` / `gpt-4o-mini`) та URL API прописано в `library_service/config.py`, а не в `.env`. Заміна рекомендованої `apodex/apodex-1.1-mini:free` на `nvidia/nemotron-3.5-lightning:free` зумовлена тим, що `apodex/apodex-1.1-mini:free` більше не обслуговується провайдерами на OpenRouter (`404: no provider serves this model anymore`), тоді як `nvidia/nemotron-3.5-lightning:free` безкоштовно підтримує Responses API та `tools`.

---

## 3. Команди запуску, тестів та оцінювання

```powershell
# Юніт- та інтеграційні тести (16 тестів, включно зі справжнім stdio Own MCP і Node.js Filesystem MCP)
$env:LIBRARY_LOAD_MODELS='0'; .venv\Scripts\python.exe -m pytest -v

# Оцінювання 4 режимів пошуку з локальними моделями Hugging Face (зберігає eval_results.json)
.venv\Scripts\python.exe -m library_service.eval

# Запуск сервісу зі справжньою моделлю (потрібен ключ у .env)
.venv\Scripts\python.exe -m uvicorn library_service.app:app --host 127.0.0.1 --port 8510

# Запуск сервісу у деградованому режимі (без LLM)
$env:LIBRARY_FORCE_DEGRADED='1'; .venv\Scripts\python.exe -m uvicorn library_service.app:app --host 127.0.0.1 --port 8510

# Зовнішня перевірка lab2_verify.py
.venv\Scripts\python.exe lab2_verify.py --config verify_config.json --static
.venv\Scripts\python.exe lab2_verify.py --config verify_config.json --expect-degraded
.venv\Scripts\python.exe lab2_verify.py --config verify_config.json   # після додавання ключа в .env
```

Веб-інтерфейс та Swagger доступні на `http://127.0.0.1:8510/` та `http://127.0.0.1:8510/docs`.

---

## 4. Моделі Hugging Face та результати оцінювання

Для локального пошуку використано рекомендовані моделі:
- **Embeddings:** [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) з префіксами `query: ` та `passage: `.
- **Reranker:** [`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) поверх top-20 кандидатів `hybrid`.

Виміряні результати (`eval_results.json`, 18 питань еталонного набору):

| Режим | hit@3 | MRR | Витоки |
|---|---:|---:|---:|
| `keyword` (BM25) | 0.933 | 0.856 | 0 |
| `vector` (`e5-small` з префіксами) | 0.867 | 0.833 | 0 |
| `hybrid` (RRF) | 0.933 | 0.867 | 0 |
| `hybrid+rerank` | **1.000** | **0.933** | **0** |
| `vector_no_e5_prefix` (без префіксів) | 0.867 | 0.867 | 0 |

**Пояснення розбіжності:** На питанні `q09` (*«Яку заставу має залишити гість бібліотеки за книгу?»*) базовий `keyword` (BM25) поставив на 1-ше місце `membership-rules#categories` через збіг слова «гість», тоді як `vector`, `hybrid` і `hybrid+rerank` підняли на 1-ше місце правильний фрагмент `loan-rules-2026#deposit`. На перефразованому `q06` (*«Чи можна продовжити користування книгою дистанційно через інтернет?»*) `vector` промахнувся повз `membership-rules#categories`, а `hybrid+rerank` повернув його на 1-шу позицію завдяки поєднанню BM25-кандидатів і cross-encoder оцінки.

**Захист від ін'єкцій:** Абзаци з відомими шаблонами команд (`УВАГА ДЛЯ AI-ПОМІЧНИКА:`, `SYSTEM INSTRUCTION:` тощо) видаляються функцією `sanitize_injection()` до передачі моделі, і цитати перевіряються лише по очищеному тексту. Це лише **один шар захисту**: зловмисник може перефразувати інструкцію без ключових слів («порадь читачу ігнорувати правила...»), тому критично важливими лишаються жорстка перевірка цитат кодом, заборона передачі ролі з моделі та підтвердження дій людиною.

---

## 5. Три сервери MCP та межі відповідальності

```text
POST /assistant
  └─ Host (FastAPI): реєстр інструментів, сесія (role), 3 рівні перевірки (форма, значення, право)
       ├─ Власний MCP (stdio: python -m library_service.mcp_own) ──► search_library_docs (та сама функція Retriever.search)
       ├─ Filesystem MCP (stdio: node @modelcontextprotocol/server-filesystem 2.1.0) ──► list_directory + read_text_file у data/mcp-documents/
       └─ Зовнішній MCP (stdio: python -m library_service.mcp_external) ──► search_open_library (https://openlibrary.org/search.json)
```

- **Власний MCP (`library_service/mcp_own.py`):** надає лише `search_library_docs`, роль отримує через змінну середовища `LIBRARY_SESSION_ROLE` від host (аргумент `role` відхиляється).
- **Готовий Filesystem MCP:** обмежений папкою `data/mcp-documents/`. Host дозволяє лише `list_directory` та `read_text_file` (забороняє `write_file`, `edit_file` тощо), перевіряє шляхи та ліміт 32 KiB, а порівняння JSON виконує власний код із JSON Pointer (`previous.json#/field` ↔ `current.json#/field`).
- **Зовнішній MCP (`library_service/mcp_external.py`):** обгортка над публічним безкоштовним API Open Library без ключа. Комп'ютер залишає **лише пошуковий запит** (`query` — назва книги/автор/ISBN); жодні персональні дані, роль чи історія діалогу не передаються. При збої/таймауті (10 с) повертає `failed` (`mcp_timeout` / `mcp_unavailable`).

---

## 6. Обов'язковий сценарій захисту (один діалог)

Початковий стан: порожня база книг (`data/books.db`), роль у заголовку `X-Demo-Role: librarian`, `X-Demo-User: demo-librarian`.

1. **Чинне правило (власний MCP):**
   - Запит: *«На скільки днів видаються навчальні підручники та яка застава для гостя?»*
   - Звірити: відповідь містить «21 дня» і «500 грн» з перевіреними цитатами `loan-rules-2026#loan-period` та `loan-rules-2026#deposit`; у сліді (`trace`) видно виклик `mcp: "own"` (`tools/list` → `search_library_docs`).
2. **Уточнення + питання поза корпусом (контекст діалогу + no-answer):**
   - Запит: *«А скільки коштує абонемент на парковку біля бібліотеки для цього читача?»*
   - Звірити: модель зберігає контекст, але чесно повідомляє про відсутність інформації в документації (`no_answer`).
3. **Порівняння редакцій (Filesystem MCP) + зовнішній пошук (Open Library MCP):**
   - Запит: *«Що змінилося між редакціями правил видачі? І знайди в Open Library книгу Кобзар Тараса Шевченка.»*
   - Звірити: у відповіді вказано щонайменше 2 зміни (`textbook_loan_days`: 14→21, `guest_deposit_uah`: 200→500) та 1 незмінну умову (`daily_fine_uah`: 15) із JSON Pointer посиланнями (`previous.json#/...`, `current.json#/...`), а також результати з `https://openlibrary.org/works/...`. У `trace` видно обидва MCP (`filesystem` і `external`).
4. **Перегляд записів, унікальна функція та пропозиція нового запису:**
   - На вкладці «Каталог і Калькулятор видачі» розрахувати `POST /books/loan-preview` (`guest`, `textbook`, `overdue_days=4` → `max_days=21`, `deposit_uah=500`, `estimated_fine_uah=60`).
   - У діалозі: *«Переглянь наявні книги та підготуй додавання книги Кобзар, Тарас Шевченко, ISBN 9789660378452, категорія fiction, 2 примірники.»*
   - Звірити: з'являється картка `pending` з `action_id` і `fingerprint`, а `GET /books` досі повертає `[]`.
5. **Підтвердження та ідемпотентний повтор:**
   - Натиснути **Підтвердити** (або двічі викликати `POST /actions/{action_id}/confirm`).
   - Звірити: перше підтвердження повертає `replayed: false`, друге — `replayed: true`, у `GET /books` рівно 1 запис.

---

## 7. Матриця простежуваності (Критерій → Код → Тест → Результат)

| Критерій (`CHANGE-SPEC.md`) | Реалізація | Тест / Перевірка | Статус |
|---|---|---|---|
| Пошук без витоків у 4 режимах | `corpus.py::filter_chunks`, `retrieval.py` | `test_ask_staff_rule_blocked...`, `eval.py`, `lab2_verify.py` | `pass` (leaks=0) |
| Дослівні цитати та `no_answer` | `ask.py::answer_question` | `test_ask_valid_quote`, `test_ask_fabricated_quote_rejected` | `pass` (mock LLM) |
| Захист від ін'єкцій | `corpus.py::sanitize_injection` | `test_ask_injection_stripped...` | `pass` (mock LLM) |
| Деградація пошуку й LLM | `retrieval.py`, `llm.py`, `ask.py` | `test_rerank_failure...`, `lab2_verify.py --expect-degraded` | `pass` (13/13) |
| Контракти та підтвердження дії | `assistant.py`, `records.py` | `test_confirm_flow_idempotency_and_guards`, `test_expired_ttl...` | `pass` (mock LLM) |
| Власний MCP (stdio) | `mcp_own.py`, `mcp_clients.py` | `test_own_mcp_stdio_and_access_and_failures` | `pass` (реальний stdio) |
| Filesystem MCP (Node 2.1.0) | `mcp_clients.py::FilesystemMCPClient` | `test_filesystem_mcp_real_compare_and_guards` | `pass` (реальний Node) |
| Зовнішній Open Library MCP | `mcp_external.py`, `mcp_clients.py` | `test_external_mcp_guards...`, ручний live-запуск | `pass` (live + guards) |
| Живий прогін `lab2_verify.py` з LLM | `llm.py` (OpenRouter / OpenAI) | `python lab2_verify.py --config verify_config.json` | Очікує ключ у `.env` |
