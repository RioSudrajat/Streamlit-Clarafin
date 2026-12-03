# Clarafin AI Multi-Provider LLM (Gemini + Groq + xAI Grok) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable users to select and switch across Google Gemini, Groq (free tier open-weight models), and xAI Grok models in Clarafin AI (`ds132.py`) with best-practice rate-limit/timeout/error fallback across active providers.

**Architecture:** Refactor `ds132.py`'s single-provider Gemini factory into a provider-agnostic registry (`PROVIDER_CONFIGS` + `DEFAULT_MODEL_CATALOG`) supporting native LangChain clients (`ChatGoogleGenerativeAI`, `ChatGroq`, `ChatXAI`), live `/models` discovery, a structured error classifier with session-level cooldown tracking, and adaptive fallback ordering in `run_clarafin_turn()` backed by sidebar provider/model/API-key controls.

**Tech Stack:** Python 3.13, Streamlit, LangChain (`langchain>=1.5.2`), `langchain-google-genai>=4.5.3`, `langchain-groq>=1.2.0`, `langchain-xai>=1.4.0`, `httpx`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-03-multi-provider-llm-design.md`

## Global Constraints

- Preserve all 9 Clarafin `@tool` declarations and human-in-the-loop confirmation flows in `ds132.py` without auto-mutating `clarafin_db`.
- Google Gemini `ChatGoogleGenerativeAI` server `timeout` MUST remain clamped to `>= 10.0` seconds (Gemini rejects `< 10s` with `400 INVALID_ARGUMENT`), and `temperature` MUST NOT be passed for `"gemini-3.5"` models.
- Never write sidebar-entered API keys to `.env` or disk; store transient UI keys only in `st.session_state`.
- Groq Free Tier (`8.000 TPM`, `30 RPM` org-level) uses a tighter history window (`6` messages x `600` chars) vs standard (`10` messages x `1.000` chars) for Gemini/xAI to avoid `429`/`413` token ceiling failures.
- All 13 existing unit tests in `tests/test_clarafin.py` MUST continue passing without requiring live API keys.

## Review Focus

- **All provider API keys missing (or key missing for selected provider):** non-greeting turns must fail gracefully with an informative Indonesian message (or auto-fallback if another provider key exists) instead of an unhandled traceback.
- **Custom Model ID whose prefix resembles another provider (e.g., `llama-3.3-70b-versatile` under Groq or custom slug):** model/provider resolution must preserve the explicitly chosen `provider` instead of misrouting to Google Gemini.
- **All active candidates simultaneously in cooldown:** `filter_non_cooldown_candidates()` / fallback planning must still attempt the candidate whose cooldown expires soonest as a graceful last resort instead of returning an empty chain.
- **Long conversation hitting Groq 8K TPM limit:** `run_clarafin_turn()` must trim messages dynamically per provider (`6 x 600` chars for Groq) before `agent.invoke`.
- **Live `/v1/models` failure or non-chat models returned (`whisper*`, `safeguard*`, `imagine*`):** `fetch_provider_models()` must filter out non-chat/guard models, enforce a 5-second HTTP timeout, and fall back silently to `DEFAULT_MODEL_CATALOG` on errors.

---

### Task 1: Dependencies, Provider Registry & Multi-Provider `build_chat_llm` + Live Discovery

**Files:**
- Modify: `requirements.txt:1-9`
- Modify: `.env.example:1`
- Modify: `ds132.py:1-45`, `ds132.py:1278-1305`
- Test: `tests/test_clarafin.py:199-225`

**Interfaces:**
- Produces:
  - `PROVIDER_CONFIGS: dict[str, dict[str, Any]]`
  - `DEFAULT_MODEL_CATALOG: list[dict[str, Any]]`
  - `infer_model_provider(model_name: str, explicit_provider: str | None = None) -> str`
  - `get_model_spec(model_name: str, explicit_provider: str | None = None) -> dict[str, Any]`
  - `resolve_provider_api_keys(session_keys: dict[str, str] | None = None) -> dict[str, str]`
  - `build_chat_llm(api_key: str, model_name: str = DEFAULT_MODEL_NAME, timeout_sec: float = DEFAULT_LLM_TIMEOUT_SEC, max_retries: int = 1, provider: str | None = None) -> Any`
  - `fetch_provider_models(provider: str, api_key: str, timeout_sec: float = 5.0, http_get: Any = None) -> list[str]`

- [ ] **Step 1: Add `langchain-groq>=1.2.0` and `langchain-xai>=1.4.0` to `requirements.txt` and `.env.example`, and install dependencies**

Update `requirements.txt` to include `langchain-groq>=1.2.0` and `langchain-xai>=1.4.0`, and `.env.example` to list `GEMINI_API_KEY`, `GROQ_API_KEY`, `XAI_API_KEY`. Run `uv pip install --python .venv/bin/python -r requirements.txt` and verify imports `ChatGroq` and `ChatXAI` succeed.

- [ ] **Step 2: Write the failing unit tests in `tests/test_clarafin.py`**

```python
def test_provider_registry_and_multi_provider_llm_factory(monkeypatch):
    assert ds132.infer_model_provider("gemini-3.5-flash-lite") == "google"
    assert ds132.infer_model_provider("openai/gpt-oss-120b") == "groq"
    assert ds132.infer_model_provider("qwen/qwen3.8-27b") == "groq"
    assert ds132.infer_model_provider("grok-4.3") == "xai"
    assert ds132.infer_model_provider("custom-model", explicit_provider="groq") == "groq"

    groq_llm = ds132.build_chat_llm(api_key="gsk_dummy", model_name="openai/gpt-oss-120b", provider="groq", timeout_sec=12.0)
    assert type(groq_llm).__name__ == "ChatGroq"
    assert groq_llm.model_name == "openai/gpt-oss-120b"

    xai_llm = ds132.build_chat_llm(api_key="xai_dummy", model_name="grok-4.3", provider="xai", timeout_sec=12.0)
    assert type(xai_llm).__name__ == "ChatXAI"
    assert xai_llm.model_name == "grok-4.3"

    monkeypatch.setenv("GEMINI_API_KEY", "gem-env")
    monkeypatch.setenv("GROQ_API_KEY", "groq-env")
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    keys = ds132.resolve_provider_api_keys({"groq": "groq-ui", "xai": "  "})
    assert keys == {"google": "gem-env", "groq": "groq-ui", "xai": ""}


def test_fetch_provider_models_filters_non_chat_and_handles_errors():
    class FakeResp:
        status_code = 200
        def json(self):
            return {"data": [
                {"id": "openai/gpt-oss-120b"},
                {"id": "whisper-large-v3"},
                {"id": "openai/gpt-oss-safeguard-20b"},
                {"id": "qwen/qwen3.8-27b"},
            ]}

    models = ds132.fetch_provider_models("groq", "gsk_dummy", http_get=lambda *a, **kw: FakeResp())
    assert models == ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]

    class FakeXaiResp:
        status_code = 200
        def json(self):
            return {"data": [
                {"id": "grok-4.3"},
                {"id": "grok-imagine-image"},
                {"id": "grok-imagine-video"},
                {"id": "grok-4.7"},
            ]}

    xai_models = ds132.fetch_provider_models("xai", "xai_dummy", http_get=lambda *a, **kw: FakeXaiResp())
    assert xai_models == ["grok-4.3", "grok-4.7"]

    fallback_models = ds132.fetch_provider_models("groq", "gsk_dummy", http_get=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("network")))
    assert "openai/gpt-oss-120b" in fallback_models
```

- [ ] **Step 3: Run tests to verify RED**

Run: `.venv/bin/pytest tests/test_clarafin.py::test_provider_registry_and_multi_provider_llm_factory tests/test_clarafin.py::test_fetch_provider_models_filters_non_chat_and_handles_errors -v`
Expected: `AttributeError: module 'ds132' has no attribute 'infer_model_provider'`

- [ ] **Step 4: Implement provider registry, key resolver, `build_chat_llm`, and `fetch_provider_models` in `ds132.py`**

Implement:
- Imports `ChatGroq` (`langchain_groq`), `ChatXAI` (`langchain_xai`), `httpx`.
- `PROVIDER_CONFIGS` for `"google"`, `"groq"`, `"xai"` (label, `env_var`, `default_model`, `models_url`, `history_msg_limit`, `history_char_limit`) and `DEFAULT_MODEL_CATALOG` with curated Gemini (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-4-hydrogen`), Groq (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, `meta-models/muse-spark-open`, `minimaxai/minimax-m2.7`), and xAI (`grok-4.3`, `grok-4.7`, `grok-4.20-0309-non-reasoning`, `grok-build-0.1`). Keep `AVAILABLE_MODELS` populated from Gemini IDs or catalog IDs cleanly without breaking existing expectations.
- `infer_model_provider(model_name: str, explicit_provider: str | None = None) -> str`
- `get_model_spec(model_name: str, explicit_provider: str | None = None) -> dict[str, Any]`
- `resolve_provider_api_keys(session_keys: dict[str, str] | None = None) -> dict[str, str]`
- `build_chat_llm(...)` supporting `"google"`, `"groq"`, and `"xai"`, enforcing `max(10.0, float(timeout_sec))` and no `temperature` on `"gemini-3.5"`, while keeping `timeout_sec` and `max_retries` bounded across all 3 clients.
- `fetch_provider_models(provider: str, api_key: str, timeout_sec: float = 5.0, http_get: Any = None) -> list[str]` calling `https://api.groq.com/openai/v1/models` or `https://api.x.ai/v1/models` with Bearer auth, filtering out `whisper`, `tts`, `guard`, `safeguard`, `image`, `video`, `voice`, `embedding`, returning curated defaults on failure or empty API key.

- [ ] **Step 5: Run tests to verify GREEN**

Run: `.venv/bin/pytest tests/test_clarafin.py -v`
Expected: All tests PASS.

---

### Task 2: Error Classifier, Cooldown Tracker & Best-Practice Fallback Chain

**Files:**
- Modify: `ds132.py:1530-1660`
- Test: `tests/test_clarafin.py`

**Interfaces:**
- Consumes: `PROVIDER_CONFIGS`, `DEFAULT_MODEL_CATALOG`, `infer_model_provider`, `get_model_spec` from Task 1.
- Produces:
  - `classify_llm_error(exc: Exception, provider: str = "google") -> str`
  - `build_fallback_chain(primary_provider: str, primary_model: str, provider_keys: dict[str, str], cooldowns: dict[str, float] | None = None, now: float | None = None) -> list[tuple[str, str]]`
  - `record_provider_cooldown(cooldowns: dict[str, float], provider: str, model_id: str, error_kind: str, now: float | None = None) -> None`
  - `_is_transient_llm_error(exc: Exception) -> bool` (retained wrapper over `classify_llm_error` for backward compatibility)

- [ ] **Step 1: Write the failing unit tests in `tests/test_clarafin.py`**

```python
def test_error_classification_and_fallback_chain_best_practice():
    assert ds132.classify_llm_error(RuntimeError("401 Invalid API Key"), "xai") == "auth_or_quota"
    assert ds132.classify_llm_error(RuntimeError("429 Too Many Requests TPM limit"), "groq") == "org_rate_limit"
    assert ds132.classify_llm_error(RuntimeError("413 Request entity too large"), "groq") == "model_rate_or_payload"
    assert ds132.classify_llm_error(RuntimeError("504 DEADLINE_EXCEEDED"), "google") == "transient"
    assert ds132.classify_llm_error(RuntimeError("tool_use_failed: invalid schema"), "groq") == "model_or_tool_error"

    keys = {"google": "g-key", "groq": "groq-key", "xai": ""}
    chain = ds132.build_fallback_chain("groq", "openai/gpt-oss-120b", keys)
    assert chain[0] == ("groq", "openai/gpt-oss-120b")
    # Skips xai because xai key is empty; includes groq sibling and google models
    assert all(prov != "xai" for prov, _ in chain)
    assert ("groq", "qwen/qwen3.8-27b") in chain
    assert ("google", "gemini-3.5-flash-lite") in chain


def test_cooldown_filtering_and_graceful_last_resort():
    keys = {"google": "g-key", "groq": "groq-key", "xai": ""}
    cooldowns: dict[str, float] = {}
    now = 1000.0
    ds132.record_provider_cooldown(cooldowns, "groq", "openai/gpt-oss-120b", "org_rate_limit", now=now)
    # Entire groq provider is cooled down, so google moves to front of fallback candidates
    chain = ds132.build_fallback_chain("groq", "openai/gpt-oss-120b", keys, cooldowns=cooldowns, now=now + 5.0)
    assert chain[0][0] == "google"

    # Even if ALL active candidates are cooled down, chain is never empty (falls back to earliest-expiring)
    ds132.record_provider_cooldown(cooldowns, "google", "gemini-3.5-flash-lite", "transient", now=now + 10.0)
    ds132.record_provider_cooldown(cooldowns, "google", "gemini-3.1-flash-lite", "transient", now=now + 20.0)
    chain_all_cooled = ds132.build_fallback_chain("groq", "openai/gpt-oss-120b", keys, cooldowns=cooldowns, now=now + 25.0)
    assert len(chain_all_cooled) >= 1
```

- [ ] **Step 2: Run tests to verify RED**

Run: `.venv/bin/pytest tests/test_clarafin.py::test_error_classification_and_fallback_chain_best_practice tests/test_clarafin.py::test_cooldown_filtering_and_graceful_last_resort -v`
Expected: FAIL (`classify_llm_error` not defined).

- [ ] **Step 3: Implement `classify_llm_error`, `record_provider_cooldown`, `build_fallback_chain`, and retain `_is_transient_llm_error`**

Implement in `ds132.py`:
- `classify_llm_error(exc: Exception, provider: str = "google") -> str`: maps exception types/messages into `"auth_or_quota"`, `"org_rate_limit"`, `"model_rate_or_payload"`, `"transient"`, `"model_or_tool_error"`, or `"fatal_local"`.
- `record_provider_cooldown(...)`: sets `cooldowns[f"provider:{provider}"]` for `"auth_or_quota"` (`300.0s`) and Groq `"org_rate_limit"` (`45.0s`), and `cooldowns[f"model:{provider}:{model_id}"]` for `"model_rate_or_payload"` (`45.0s`), `"transient"` (`30.0s`), or `"model_or_tool_error"` (`120.0s`).
- `build_fallback_chain(...)`: keeps selected `(primary_provider, primary_model)` first (unless cooled down while other non-cooled active candidates exist), appends fast same-provider siblings, then cross-provider candidates in priority order `("google", "groq", "xai")` filtered strictly to non-empty `provider_keys`, deduplicated, and falling back to earliest-expiring cooldown candidates if every active candidate is cooled down.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `.venv/bin/pytest tests/test_clarafin.py -v`
Expected: All tests PASS.

---

### Task 3: Multi-Provider Orchestration in `create_clarafin_agent_and_artifacts` & `run_clarafin_turn`

**Files:**
- Modify: `ds132.py:1335-1360`, `ds132.py:1558-1660`
- Test: `tests/test_clarafin.py`

**Interfaces:**
- Consumes: `build_chat_llm`, `get_model_spec`, `classify_llm_error`, `record_provider_cooldown`, `build_fallback_chain` from Tasks 1–2.
- Produces:
  - `create_clarafin_agent_and_artifacts(db: dict[str, Any], api_key: str, model_name: str = DEFAULT_MODEL_NAME, timeout_sec: float = DEFAULT_LLM_TIMEOUT_SEC, provider: str | None = None) -> tuple[Any, dict[str, Any]]`
  - `run_clarafin_turn(user_prompt: str, chat_history: list[dict[str, Any]], db: dict[str, Any], api_key: str = "", model_name: str = DEFAULT_MODEL_NAME, turn_timeout_sec: float = DEFAULT_TURN_TIMEOUT_SEC, provider: str | None = None, provider_keys: dict[str, str] | None = None, cooldowns: dict[str, float] | None = None) -> dict[str, Any]`

- [ ] **Step 1: Write the failing unit tests in `tests/test_clarafin.py`**

```python
def test_run_clarafin_turn_cross_provider_fallback_and_windowing(monkeypatch):
    calls: list[tuple[str, str, int]] = []

    class FakeAgent:
        def __init__(self, provider: str, model_name: str):
            self.provider = provider
            self.model_name = model_name

        def invoke(self, payload, *_args, **_kwargs):
            msgs = payload["messages"]
            calls.append((self.provider, self.model_name, len(msgs)))
            if self.provider == "xai":
                raise RuntimeError("401 Invalid API key")
            if self.provider == "groq":
                raise RuntimeError("429 Too Many Requests: Rate limit reached on TPM")
            return {"messages": [ds132.AIMessage(content="Berhasil diproses oleh Gemini.")]}

    def fake_factory(*, db, api_key, model_name, timeout_sec=None, provider=None):
        prov = ds132.infer_model_provider(model_name, provider)
        return FakeAgent(prov, model_name), {"thinking_steps": []}

    monkeypatch.setattr(ds132, "create_clarafin_agent_and_artifacts", fake_factory)
    db = ds132.create_default_clarafin_db(reference_date=date(2026, 11, 27))
    long_history = [{"role": "User" if i % 2 == 0 else "AI", "text": "x" * 900} for i in range(12)]
    cooldowns: dict[str, float] = {}

    res = ds132.run_clarafin_turn(
        "bagaimana strategi dana darurat?",
        long_history,
        db,
        provider="xai",
        model_name="grok-4.3",
        provider_keys={"xai": "bad-xai", "groq": "ok-groq", "google": "ok-google"},
        cooldowns=cooldowns,
        turn_timeout_sec=10.0,
    )

    # Skips second xAI model on 401 auth error, skips second Groq model on org TPM 429, succeeds on Google
    assert [c[0] for c in calls] == ["xai", "groq", "google"]
    # Groq receives trimmed 6-msg history (+1 current = 7), Google receives 10-msg window (+1 current = 11)
    assert calls[1][2] == 7
    assert calls[2][2] == 11
    assert res["provider_used"] == "google"
    assert res["model_used"] == "gemini-3.5-flash-lite"
    assert res["fallback_reason"]
```

- [ ] **Step 2: Run test to verify RED**

Run: `.venv/bin/pytest tests/test_clarafin.py::test_run_clarafin_turn_cross_provider_fallback_and_windowing -v`
Expected: FAIL (`TypeError: run_clarafin_turn() got an unexpected keyword argument 'provider'`).

- [ ] **Step 3: Implement multi-provider fallback loop and adaptive windowing in `ds132.py`**

Update:
- `create_clarafin_agent_and_artifacts`: accept `provider: str | None = None`, pass `provider=provider` into `build_chat_llm(...)`.
- Helper `_build_windowed_messages(chat_history, user_prompt, provider)`: apply `history_msg_limit` & `history_char_limit` from `PROVIDER_CONFIGS[provider]`.
- `run_clarafin_turn`:
  - Support both legacy `api_key` and new `provider_keys`, `provider`, `cooldowns`.
  - When no non-empty key exists for any provider, raise `RuntimeError("Belum ada API key yang aktif. Isi GEMINI_API_KEY, GROQ_API_KEY, atau XAI_API_KEY di .env atau sidebar.")`.
  - Iterate `build_fallback_chain(...)`, skip remaining models of the same provider when error is `auth_or_quota` or Groq `org_rate_limit`, update `cooldowns`, pass `provider=candidate_provider` ONLY when `candidate_provider != "google"` (or inspect compatibility so existing 4-kwarg monkeypatches in tests stay 100% intact!), and populate `provider_used`, `model_used`, `fallback_reason`, and fallback `thinking_steps`.

- [ ] **Step 4: Run full `pytest` suite to verify GREEN**

Run: `.venv/bin/pytest tests/test_clarafin.py -v`
Expected: All tests (existing 13 + new multi-provider tests) PASS.

---

### Task 4: Streamlit Multi-Provider Sidebar UI, Transparency Badges, Docs & Verification

**Files:**
- Modify: `ds132.py:1665-1680`, `ds132.py:1906-2047`
- Modify: `README.md`
- Test: `tests/test_clarafin.py` (AppTest smoke test)

**Interfaces:**
- Consumes: `PROVIDER_CONFIGS`, `DEFAULT_MODEL_CATALOG`, `resolve_provider_api_keys`, `fetch_provider_models`, `run_clarafin_turn` from Tasks 1–3.

- [ ] **Step 1: Write the failing AppTest smoke check for multi-provider sidebar rendering**

Add `test_streamlit_sidebar_renders_multi_provider_controls` in `tests/test_clarafin.py` verifying `AppTest.from_file("ds132.py").run()` renders the provider selector (`Semua Provider` / `Google Gemini` / `Groq` / `xAI Grok`), model selector, custom model input, and passes multi-provider execution cleanly with `0` exceptions.

- [ ] **Step 2: Run test to verify RED**

Run: `.venv/bin/pytest tests/test_clarafin.py::test_streamlit_sidebar_renders_multi_provider_controls -v`
Expected: FAIL (missing provider controls).

- [ ] **Step 3: Update `_init_session_state()` and `main()` sidebar + chat display in `ds132.py`**

Implement:
- Session keys: `ui_api_keys`, `provider_cooldowns`, `live_provider_models`.
- Sidebar section `"Model & Provider AI"`:
  - Provider filter (`Semua Provider`, `Google Gemini`, `Groq (Gratis)`, `xAI Grok`).
  - Model selectbox displaying `[Provider] model_id` + optional text input `Custom Model ID (opsional)`.
  - Button `"Muat Model Live (Groq & xAI)"` calling `fetch_provider_models()` for providers that have keys and caching results in `st.session_state["live_provider_models"]`.
  - Collapsible expander `"API Keys Provider (.env / Sesi)"` showing live status (active from `.env`, active from sidebar, or empty) plus `st.text_input(..., type="password")` per provider (`GEMINI_API_KEY`, `GROQ_API_KEY`, `XAI_API_KEY`) that updates `ui_api_keys` in session state without touching disk.
- Pass `provider`, `model_name`, `provider_keys`, `cooldowns` into `run_clarafin_turn()`, and show caption badge under each AI response: `Provider: ... • Model: ...` (plus fallback notice if `fallback_reason` is set).

- [ ] **Step 4: Update `README.md` with Multi-Provider architecture & `.env` guide**

Document Google Gemini + Groq Free Tier + xAI Grok support, fallback hierarchy (`auth_or_quota`, `org_rate_limit`, `transient`, `model_or_tool_error`), session cooldown, and Groq 8K TPM adaptive windowing.

- [ ] **Step 5: Run full verification (`pytest`, `AppTest`, secret scan) and restart live Streamlit daemon on `:8501`**

Run: `.venv/bin/pytest tests/test_clarafin.py -v`, verify no secrets in tracked files, restart Streamlit daemon, check `/_stcore/health` returns `200`, then offer/commit if requested.
