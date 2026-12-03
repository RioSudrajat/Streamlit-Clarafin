from datetime import date
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ds132


def test_format_idr_and_sanitize_no_em_dash():
    assert ds132.format_idr(25000) == "Rp 25.000"
    assert ds132.format_idr(10320000) == "Rp 10.320.000"
    assert ds132.format_idr(-45000) == "-Rp 45.000"
    assert "\u2014" not in ds132.sanitize_no_em_dash("Halo \u2014 ini contoh teks")


def test_parse_indonesian_slang_amounts():
    assert ds132.parse_indonesian_amount("25k") == 25000
    assert ds132.parse_indonesian_amount("28rb") == 28000
    assert ds132.parse_indonesian_amount("1,5jt") == 1500000
    assert ds132.parse_indonesian_amount("8.5 jt") == 8500000
    assert ds132.parse_indonesian_amount("goceng") == 5000
    assert ds132.parse_indonesian_amount("gocap") == 50000
    assert ds132.parse_indonesian_amount("cepek") == 100000
    assert ds132.parse_indonesian_amount("Rp 385.000") == 385000


def test_match_pure_greeting_prefilter():
    assert ds132.match_pure_greeting("Halo Clarafin!") is not None
    assert ds132.match_pure_greeting("selamat pagi kak") is not None
    assert ds132.match_pure_greeting("kamu bisa bantu apa aja?") is not None
    assert ds132.match_pure_greeting("terima kasih banyak") is not None

    assert ds132.match_pure_greeting("berapa saldo BCA aku?") is None
    assert ds132.match_pure_greeting("kopi kenangan 25rb pake gopay") is None
    assert ds132.match_pure_greeting("cicilan paylaterku 40% dari gaji") is None
    assert ds132.match_pure_greeting("halo, tolong cek pengeluaran kopi") is None


def test_canonical_category_mapper():
    coffee = ds132.normalize_canonical_category("kopi", "expense", "Kopi Kenangan")
    assert coffee["canonical_category"] == "Food & Beverage \u2022 Coffee Shop"
    assert coffee["canonical_main_category"] == "Food & Beverage"

    parking = ds132.normalize_canonical_category("parkir", "expense", "Parkir motor")
    assert parking["canonical_category"] == "Transportation \u2022 Parking & Toll"

    salary = ds132.normalize_canonical_category("gaji", "income", "Gaji bulanan")
    assert salary["canonical_category"] == "Income \u2022 Salary"
    assert salary["type"] == "income"

    wifi = ds132.normalize_canonical_category("", "expense", "Tagihan WiFi IndiHome")
    assert wifi["canonical_category"] == "Bills & Utilities \u2022 Internet & Wi-Fi"

    transfer = ds132.normalize_canonical_category("transfer", "transfer", "Topup GoPay")
    assert transfer["canonical_category"] == "Transfer"
    assert transfer["type"] == "transfer"


def test_prerequisite_wallet_check_and_confirmation_flow():
    db = ds132.create_default_clarafin_db(reference_date=date(2026, 11, 27))
    initial_bca = next(w["balance_idr"] for w in db["wallets"] if w["name"] == "BCA")

    # Missing wallet ("Bank Jago") withholds transaction_draft
    missing_res = ds132.tool_check_and_prepare_transaction(
        db,
        items=[{"title": "Makan Siang", "amount_idr": 45000, "type": "expense", "raw_category": "makan"}],
        default_wallet_hint="bank jago",
    )
    assert missing_res["status"] == "missing_wallet"
    assert missing_res["transaction_draft"] is None
    assert missing_res["wallet_creation_draft"]["institution_id"] == "jago"
    assert missing_res["wallet_creation_draft"]["institution_name"] == "Bank Jago"

    # Creating wallet unlocks the pending transaction draft
    unlocked = ds132.confirm_create_wallet_and_unlock_tx(
        db,
        missing_res["wallet_creation_draft"],
        initial_balance_idr=500000,
    )
    assert unlocked["status"] == "ready"
    assert unlocked["transaction_draft"]["total_amount_idr"] == 45000
    assert unlocked["transaction_draft"]["items"][0]["wallet_name"] == "Bank Jago"

    # Confirming transaction deducts wallet balance
    ds132.confirm_transaction_draft(db, unlocked["transaction_draft"])
    jago = next(w for w in db["wallets"] if w["name"] == "Bank Jago")
    assert jago["balance_idr"] == 455000

    # Existing wallet flow: multi-item via GoPay + Transfer from BCA
    ready_res = ds132.tool_check_and_prepare_transaction(
        db,
        items=[
            {"title": "Kopi Kenangan", "amount_idr": 25000, "type": "expense", "raw_category": "kopi"},
            {"title": "Parkir", "amount_idr": 5000, "type": "expense", "raw_category": "parkir"},
        ],
        default_wallet_hint="gopay",
    )
    assert ready_res["status"] == "ready"
    assert ready_res["transaction_draft"]["total_amount_idr"] == 30000
    assert ready_res["transaction_draft"]["item_count"] == 2
    assert len(db["wallets"]) == 4  # BCA unchanged
    assert next(w["balance_idr"] for w in db["wallets"] if w["name"] == "BCA") == initial_bca


def test_cashflow_summary_money_flow_and_coffee_breakdown():
    db = ds132.create_default_clarafin_db(reference_date=date(2026, 11, 27))

    flow = ds132.tool_get_cashflow_summary(
        db,
        period="last_month",
        group_by="income_to_expense_flow",
        today=date(2026, 11, 27),
    )
    assert flow["total_income_idr"] > 0
    assert flow["total_expense_idr"] > 0
    assert flow["net_cashflow_idr"] == flow["total_income_idr"] - flow["total_expense_idr"]
    assert len(flow["expense_categories"]) > 0

    coffee = ds132.tool_get_cashflow_summary(
        db,
        period="last_month",
        group_by="merchant",
        keyword_filter="kopi",
        today=date(2026, 11, 27),
    )
    assert coffee["total_amount_idr"] == 412000
    assert coffee["transaction_count"] == 4
    merchants = {r["merchant"] for r in coffee["rows"]}
    assert {"Kopi Kenangan", "Fore Coffee", "Starbucks", "Kopi Tuku"}.issubset(merchants)


def test_planning_drafts_and_confirmations():
    db = ds132.create_default_clarafin_db(reference_date=date(2026, 11, 27))

    goal_draft = ds132.tool_propose_goal_draft(
        db,
        title="Dana Nikah",
        target_amount_idr=60000000,
        months=12,
        priority="urgent",
    )
    assert goal_draft["monthly_saving_estimate_idr"] == 5000000
    ds132.confirm_goal_draft(db, goal_draft)
    assert any(g["title"] == "Dana Nikah" for g in db["goals"])

    budget_draft = ds132.tool_propose_budget_draft(
        db,
        category="makan",
        limit_amount_idr=1800000,
        today=date(2026, 11, 27),
    )
    assert budget_draft["category"] == "Food & Beverage"
    assert budget_draft["is_update"] is True
    ds132.confirm_budget_draft(db, budget_draft)
    assert next(b["limit_amount_idr"] for b in db["budgets"] if b["category"] == "Food & Beverage") == 1800000

    bill_draft = ds132.tool_propose_bill_draft(
        title="Wi-Fi IndiHome",
        amount_idr=385000,
        due_day=20,
        category="wifi",
        today=date(2026, 11, 27),
    )
    assert bill_draft["canonical_category"] == "Bills & Utilities \u2022 Internet & Wi-Fi"
    assert bill_draft["next_due_date"] == "2026-12-20"
    ds132.confirm_bill_draft(db, bill_draft)
    assert any(b["title"] == "Wi-Fi IndiHome" for b in db["bills"])


def test_match_experts_and_package_context_first():
    couple_match = ds132.tool_match_experts_and_package(
        target="couple",
        main_topic="house_wedding",
        specific_tags=["budget_nikah"],
        user_goal_summary="Persiapan rekening pasutri sebelum nikah",
    )
    assert couple_match["recommended_package"]["package_code"] == "couple_pre_marriage"
    consultant_ids = [c["consultant_id"] for c in couple_match["consultants"]]
    assert 1 <= len(consultant_ids) <= 3
    assert any(cid in ("c1", "c5") for cid in consultant_ids)

    umkm_match = ds132.tool_match_experts_and_package(
        target="business",
        main_topic="sme",
        specific_tags=["pajak_umkm", "kas_bisnis"],
        user_goal_summary="Pajak UMKM 0,5% dan pisahkan kas usaha",
    )
    assert umkm_match["recommended_package"]["package_code"] == "umkm_medium"
    umkm_ids = [c["consultant_id"] for c in umkm_match["consultants"]]
    assert any(cid in ("c2", "c6") for cid in umkm_ids)


def test_extract_text_from_message_handles_string_and_blocks():
    assert ds132.extract_text_from_message("Halo") == "Halo"
    assert ds132.extract_text_from_message([{"type": "text", "text": "Baris 1"}, {"type": "text", "text": "Baris 2"}]) == "Baris 1\nBaris 2"


def test_llm_client_has_bounded_timeout_and_retries():
    llm = ds132.build_chat_llm(api_key="dummy-key-for-config-check")
    assert llm.timeout is not None and llm.timeout <= 35.0
    assert llm.max_retries <= 2
    httpx_timeout = llm.client._api_client._httpx_client.timeout
    assert httpx_timeout.connect is not None
    assert httpx_timeout.read is not None

    llm_35 = ds132.build_chat_llm(api_key="dummy-key-for-config-check", model_name="gemini-3.5-flash-lite")
    assert llm_35.temperature is None
    assert llm_35.timeout is not None and llm_35.timeout <= 35.0

    # Gemini rejects X-Server-Timeout < 10s, so server timeout must stay >= 10s while client read timeout honors short bounds.
    llm_short = ds132.build_chat_llm(api_key="dummy-key-for-config-check", model_name="gemini-3.5-flash-lite", timeout_sec=3.0)
    assert llm_short.timeout >= 10.0
    assert llm_short.client._api_client._httpx_client.timeout.read == 3.0
    assert ds132._is_transient_llm_error(RuntimeError("[Errno 101] Network is unreachable")) is True


def test_run_bounded_web_search_does_not_block_past_timeout():
    import time

    def hung_search(_query: str):
        time.sleep(5.0)
        return [{"title": "late", "href": "https://example.com", "body": "late"}]

    t0 = time.perf_counter()
    ok, text = ds132.run_bounded_web_search("kurs rupiah", timeout_sec=0.25, search_fn=hung_search)
    elapsed = time.perf_counter() - t0
    assert ok is False
    assert elapsed < 1.2
    assert "tidak tersedia" in text.lower() or "prinsip umum" in text.lower()


def test_run_clarafin_turn_respects_wall_clock_deadline(monkeypatch):
    import time

    class HungAgent:
        def invoke(self, *_args, **_kwargs):
            time.sleep(5.0)
            return {"messages": [ds132.AIMessage(content="terlambat")]}

    monkeypatch.setattr(
        ds132,
        "create_clarafin_agent_and_artifacts",
        lambda **kwargs: (HungAgent(), {"thinking_steps": []}),
    )
    db = ds132.create_default_clarafin_db(reference_date=date(2026, 11, 27))

    t0 = time.perf_counter()
    try:
        ds132.run_clarafin_turn(
            "bagaimana cara mengatur keuangan saat kurs menurun?",
            [],
            db,
            api_key="dummy-key",
            turn_timeout_sec=0.3,
        )
        assert False, "Expected TimeoutError when agent hangs"
    except TimeoutError as exc:
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.2
        assert "batas waktu" in str(exc).lower()


def test_run_clarafin_turn_falls_back_on_deadline_exceeded(monkeypatch):
    models_called: list[str] = []

    class FakeAgent:
        def __init__(self, model_name: str):
            self.model_name = model_name

        def invoke(self, *_args, **_kwargs):
            models_called.append(self.model_name)
            if self.model_name == "gemini-3.1-flash-lite":
                raise RuntimeError("504 DEADLINE_EXCEEDED. {'error': {'code': 504, 'message': 'Deadline expired'}}")
            return {"messages": [ds132.AIMessage(content="Fokuskan dana darurat dan diversifikasi aset secara bertahap.")]}

    def fake_factory(*, db, api_key, model_name, timeout_sec=None):
        return FakeAgent(model_name), {"thinking_steps": []}

    monkeypatch.setattr(ds132, "create_clarafin_agent_and_artifacts", fake_factory)
    db = ds132.create_default_clarafin_db(reference_date=date(2026, 11, 27))

    res = ds132.run_clarafin_turn(
        "bagaimana cara mengatur keuangan dengan keadaan kurs indonesia sedang menurun?",
        [],
        db,
        api_key="dummy-key",
        model_name="gemini-3.1-flash-lite",
        turn_timeout_sec=5.0,
    )

    assert models_called == ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
    assert "dana darurat" in res["text"].lower()
    assert res["model_used"] == "gemini-3.5-flash-lite"
    assert any("fallback" in step["title"].lower() for step in res["artifacts"]["thinking_steps"])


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

    def raise_err(*_args, **_kwargs):
        raise RuntimeError("network")

    fallback_models = ds132.fetch_provider_models("groq", "gsk_dummy", http_get=raise_err)
    assert "openai/gpt-oss-120b" in fallback_models


def test_error_classification_and_fallback_chain_best_practice():
    assert ds132.classify_llm_error(RuntimeError("401 Invalid API Key"), "xai") == "auth_or_quota"
    assert ds132.classify_llm_error(RuntimeError("429 Too Many Requests TPM limit"), "groq") == "org_rate_limit"
    assert ds132.classify_llm_error(RuntimeError("413 Request entity too large"), "groq") == "model_rate_or_payload"
    assert ds132.classify_llm_error(RuntimeError("504 DEADLINE_EXCEEDED"), "google") == "transient"
    assert ds132.classify_llm_error(RuntimeError("tool_use_failed: invalid schema"), "groq") == "model_or_tool_error"

    keys = {"google": "g-key", "groq": "groq-key", "xai": ""}
    chain = ds132.build_fallback_chain("groq", "openai/gpt-oss-120b", keys)
    assert chain[0] == ("groq", "openai/gpt-oss-120b")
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
    ds132.record_provider_cooldown(cooldowns, "google", "gemini-3.1-flash-lite", "transient", now=now + 12.0)
    ds132.record_provider_cooldown(cooldowns, "google", "gemini-4-hydrogen", "transient", now=now + 14.0)
    chain_all_cooled = ds132.build_fallback_chain("groq", "openai/gpt-oss-120b", keys, cooldowns=cooldowns, now=now + 20.0)
    assert len(chain_all_cooled) >= 1
    assert chain_all_cooled[0] == ("google", "gemini-3.5-flash-lite")


def test_run_clarafin_turn_cross_provider_fallback_and_windowing(monkeypatch):
    calls: list[tuple[str, str, int, int]] = []

    class FakeAgent:
        def __init__(self, provider: str, model_name: str):
            self.provider = provider
            self.model_name = model_name

        def invoke(self, payload, *_args, **_kwargs):
            msgs = payload["messages"]
            max_hist_len = max((len(m.content) for m in msgs[:-1]), default=0)
            calls.append((self.provider, self.model_name, len(msgs), max_hist_len))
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

    res_groq = ds132.run_clarafin_turn(
        "bagaimana strategi dana darurat?",
        long_history,
        db,
        provider="groq",
        model_name="openai/gpt-oss-120b",
        provider_keys={"xai": "ok-xai", "groq": "ok-groq", "google": "ok-google"},
        cooldowns=cooldowns,
        turn_timeout_sec=10.0,
    )

    # Skips remaining Groq siblings on org TPM 429 and falls back to Google (higher priority than xAI)
    assert [c[0] for c in calls] == ["groq", "google"]
    # Groq receives trimmed 6-msg history (+1 current = 7) capped at 600 chars; Google receives 10 (+1 = 11)
    assert calls[0][2] == 7 and calls[0][3] <= 600
    assert calls[1][2] == 11 and calls[1][3] == 900
    assert res_groq["provider_used"] == "google"
    assert res_groq["model_used"] == "gemini-3.5-flash-lite"
    assert res_groq["fallback_reason"]

    # Also verify xAI 401 auth error skips remaining xAI siblings and jumps straight to Google
    calls.clear()
    res_xai = ds132.run_clarafin_turn(
        "bagaimana strategi dana darurat?",
        long_history,
        db,
        provider="xai",
        model_name="grok-4.3",
        provider_keys={"xai": "bad-xai", "groq": "ok-groq", "google": "ok-google"},
        cooldowns={},
        turn_timeout_sec=10.0,
    )
    assert [c[0] for c in calls] == ["xai", "google"]
    assert res_xai["provider_used"] == "google"


def test_run_clarafin_turn_missing_keys_and_tool_error_fallback(monkeypatch):
    db = ds132.create_default_clarafin_db(reference_date=date(2026, 11, 27))
    try:
        ds132.run_clarafin_turn(
            "cek saldo BCA",
            [],
            db,
            provider="groq",
            model_name="openai/gpt-oss-120b",
            provider_keys={"google": "", "groq": "", "xai": ""},
        )
        assert False, "Expected RuntimeError when all provider keys are empty"
    except RuntimeError as exc:
        assert "api key" in str(exc).lower()

    tried: list[str] = []

    class ToolErrAgent:
        def __init__(self, model_name: str):
            self.model_name = model_name

        def invoke(self, *_args, **_kwargs):
            tried.append(self.model_name)
            if self.model_name == "openai/gpt-oss-120b":
                raise RuntimeError("tool_use_failed: Failed to call a function")
            return {"messages": [ds132.AIMessage(content="Saldo BCA aman.")]}

    monkeypatch.setattr(
        ds132,
        "create_clarafin_agent_and_artifacts",
        lambda *, db, api_key, model_name, timeout_sec=None, provider=None: (ToolErrAgent(model_name), {"thinking_steps": []}),
    )
    res = ds132.run_clarafin_turn(
        "cek saldo BCA",
        [],
        db,
        provider="groq",
        model_name="openai/gpt-oss-120b",
        provider_keys={"google": "", "groq": "gsk_ok", "xai": ""},
        turn_timeout_sec=5.0,
    )
    assert tried == ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
    assert res["provider_used"] == "groq"
    assert res["model_used"] == "qwen/qwen3.8-27b"


def test_streamlit_sidebar_renders_multi_provider_controls():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "ds132.py"
    at = AppTest.from_file(str(app_path), default_timeout=20.0)
    at.run()
    assert not at.exception

    sb_labels = [sb.label for sb in at.sidebar.selectbox]
    assert "Provider AI" in sb_labels
    assert "Model AI" in sb_labels

    ti_labels = [ti.label for ti in at.sidebar.text_input]
    assert "Custom Model ID (opsional)" in ti_labels

    btn_labels = [b.label for b in at.sidebar.button]
    assert "Muat Model Live (Groq & xAI)" in btn_labels

    at.chat_input[0].set_value("halo clarafin").run()
    assert not at.exception
    assert at.session_state["chat_history"][-1]["model_used"] == "prefilter"


def test_run_clarafin_turn_preserves_explicit_google_provider_for_custom_models(monkeypatch):
    seen: list[tuple[str | None, str]] = []

    class FakeGoogleAgent:
        def invoke(self, *_args, **_kwargs):
            return {"messages": [ds132.AIMessage(content="Berhasil pakai custom Google model.")]}

    def fake_factory(*, db, api_key, model_name, timeout_sec=None, provider=None):
        seen.append((provider, model_name))
        return FakeGoogleAgent(), {"thinking_steps": []}

    monkeypatch.setattr(ds132, "create_clarafin_agent_and_artifacts", fake_factory)
    db = ds132.create_default_clarafin_db(reference_date=date(2026, 11, 27))
    res = ds132.run_clarafin_turn(
        "cek saldo BCA aku",
        [],
        db,
        provider="google",
        model_name="gemma-3-27b-it",
        provider_keys={"google": "gem-key", "groq": "", "xai": ""},
        turn_timeout_sec=5.0,
    )
    assert seen[0] == ("google", "gemma-3-27b-it")
    assert res["provider_used"] == "google"
    llm = ds132.build_chat_llm(api_key="gem-key", model_name="gemma-3-27b-it", provider="google")
    assert type(llm).__name__ == "ChatGoogleGenerativeAI"


def test_clear_provider_cooldowns_on_key_update():
    cooldowns = {
        "provider:xai": 2000.0,
        "model:xai:grok-4.3": 2000.0,
        "provider:groq": 2000.0,
    }
    ds132.clear_provider_cooldowns(cooldowns, "xai")
    assert "provider:xai" not in cooldowns
    assert "model:xai:grok-4.3" not in cooldowns
    assert cooldowns["provider:groq"] == 2000.0


def test_fallback_chain_caps_siblings_and_preserves_cross_provider_budget(monkeypatch):
    keys = {"google": "g-key", "groq": "groq-key", "xai": "xai-key"}
    chain = ds132.build_fallback_chain("google", "gemini-3.5-flash-lite", keys)
    google_entries = [c for c in chain if c[0] == "google"]
    assert len(google_entries) <= 2
    assert ("groq", "openai/gpt-oss-120b") in chain
    assert ("xai", "grok-4.3") in chain
    assert len(chain) <= 6

    recorded_timeouts: list[tuple[str, float]] = []

    class FakeAgent:
        def __init__(self, prov: str):
            self.prov = prov

        def invoke(self, *_args, **_kwargs):
            if self.prov == "google":
                raise RuntimeError("504 DEADLINE_EXCEEDED")
            return {"messages": [ds132.AIMessage(content="Sukses di Groq")]}

    def fake_factory(*, db, api_key, model_name, timeout_sec=None, provider=None):
        prov = ds132.infer_model_provider(model_name, provider)
        recorded_timeouts.append((prov, float(timeout_sec)))
        return FakeAgent(prov), {"thinking_steps": []}

    monkeypatch.setattr(ds132, "create_clarafin_agent_and_artifacts", fake_factory)
    db = ds132.create_default_clarafin_db(reference_date=date(2026, 11, 27))
    res = ds132.run_clarafin_turn(
        "cek arus kas bulan ini",
        [],
        db,
        provider="google",
        model_name="gemini-3.5-flash-lite",
        provider_keys=keys,
        turn_timeout_sec=60.0,
    )
    assert res["provider_used"] == "groq"
    assert all(t <= 20.0 for _, t in recorded_timeouts)


def test_google_429_with_billing_help_url_not_misclassified_as_auth():
    err = RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded. For more information, check your plan and billing details.")
    assert ds132.classify_llm_error(err, "google") == "model_rate_or_payload"


def test_multiple_prepare_tx_calls_in_same_turn_merge_instead_of_overwriting(monkeypatch):
    captured_tools: list = []

    def fake_create_agent(*, model, tools, system_prompt):
        captured_tools.extend(tools)
        return object()

    monkeypatch.setattr(ds132, "create_agent", fake_create_agent)
    db = ds132.create_default_clarafin_db(reference_date=date(2026, 11, 27))
    _, artifacts = ds132.create_clarafin_agent_and_artifacts(
        db=db,
        api_key="dummy-key",
        model_name="gemini-3.5-flash-lite",
        provider="google",
    )
    prepare_tool = next(t for t in captured_tools if t.name == "check_and_prepare_transaction")

    # Simulate an LLM splitting multi-item prompts across multiple tool invocations in one turn
    prepare_tool.invoke({
        "items": [
            {"title": "Ngopi Kenangan", "amount_idr": "25k", "type": "expense", "raw_category": "kopi"},
            {"title": "Parkir", "amount_idr": "goceng", "type": "expense", "raw_category": "parkir"},
        ],
        "default_wallet_hint": "gopay",
    })
    prepare_tool.invoke({
        "items": [
            {"title": "Ayam Geprek", "amount_idr": "noban", "type": "expense", "raw_category": "makan"},
        ],
        "default_wallet_hint": "gopay",
    })

    draft = artifacts["transaction_draft"]
    assert draft is not None
    assert draft["item_count"] == 3
    assert draft["total_amount_idr"] == 50000
    assert [it["title"] for it in draft["items"]] == ["Ngopi Kenangan", "Parkir", "Ayam Geprek"]


def test_windowed_messages_annotates_past_draft_status_within_char_limit():
    history = [
        {"role": "User", "text": "meja baru gopek pake gopay"},
        {
            "role": "AI",
            "text": "Draf transaksi Meja baru Rp 500.000 sudah siap. Apakah kamu ingin menyimpan transaksi ini?" + (" padding" * 80),
            "artifacts": {"transaction_draft": {"items": [{"title": "Meja baru"}], "item_count": 1, "total_amount_idr": 500000}},
            "card_states": {"tx": "confirmed"},
        },
        {"role": "User", "text": "catat makan siang 30k"},
        {
            "role": "AI",
            "text": "Draf makan siang siap.",
            "artifacts": {"transaction_draft": {"items": [{"title": "Makan siang"}], "item_count": 1, "total_amount_idr": 30000}},
            "card_states": {},
        },
    ]

    msgs = ds132._build_windowed_messages(history, "catat ngopi 25k pake gopay", provider="groq")
    ai_hist_1 = msgs[1].content
    ai_hist_2 = msgs[3].content
    assert len(ai_hist_1) <= 600
    assert "sudah dikonfirmasi" in ai_hist_1.lower()
    assert "giliran sebelumnya" in ai_hist_2.lower() or "jangan dibuat ulang" in ai_hist_2.lower()


def test_recover_leaked_tool_calls_executes_matching_and_strips_raw_call(monkeypatch):
    leaked_reply = (
        "Saya akan menghubungkan Anda dengan paket konsultasi resmi Clarafin serta 1-3 konsultan bersertifikat.\n\n"
        'match_experts_and_package({ "budget_tier": "", "main_topic": "debt_cashflow", "method": "online", '
        '"specific_tags": ["debt_repayment", "joint_account"], "target": "personal", '
        '"user_goal_summary": "Pelunasan SPayLater & sewa kos, persiapan rekening bersama, dan pencapaian goal dana nikah Rp 60 jt dalam 12 bulan." })'
    )

    class LeakingAgent:
        def invoke(self, *_args, **_kwargs):
            return {"messages": [ds132.AIMessage(content=leaked_reply)]}

    monkeypatch.setattr(
        ds132,
        "create_clarafin_agent_and_artifacts",
        lambda *, db, api_key, model_name, timeout_sec=None, provider=None: (LeakingAgent(), {"thinking_steps": []}),
    )
    db = ds132.create_default_clarafin_db(reference_date=date(2026, 11, 27))
    res = ds132.run_clarafin_turn(
        "cicilan SPayLater berat, siapin rekening bersama nikah",
        [],
        db,
        provider="groq",
        model_name="openai/gpt-oss-120b",
        provider_keys={"google": "", "groq": "gsk_dummy", "xai": ""},
        turn_timeout_sec=5.0,
    )

    assert "match_experts_and_package(" not in res["text"]
    assert "paket konsultasi resmi clarafin" in res["text"].lower()
    assert res["artifacts"]["matching"] is not None
    assert len(res["artifacts"]["matching"]["consultants"]) >= 1

    # Also handle nested braces (items=[{...}]) and XML <function=...> tag leaks cleanly
    nested_leaked = (
        "Berikut drafnya:\n"
        '```tool\ncheck_and_prepare_transaction({"items": [{"title": "Kopi", "amount_idr": "25k", "type": "expense"}], "default_wallet_hint": "gopay"})\n```'
    )
    art2: dict = {"thinking_steps": []}
    cleaned = ds132.recover_and_strip_leaked_tool_calls(nested_leaked, art2, db)
    assert "check_and_prepare_transaction" not in cleaned
    assert art2["transaction_draft"]["item_count"] == 1
    assert art2["transaction_draft"]["total_amount_idr"] == 25000





