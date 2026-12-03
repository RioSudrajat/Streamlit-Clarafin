# Desain Arsitektur Multi-Provider LLM (Gemini + Groq + xAI Grok) — Clarafin AI

- **Tanggal:** 2026-12-03
- **Pendekatan Terpilih:** Opsi 1 — Adapter Native LangChain Per-Provider (`langchain-google-genai`, `langchain-groq`, `langchain-xai`) + Orchestrator Registry + Fallback Lintas Provider Adaptif
- **Target File Utama:** `ds132.py`, `requirements.txt`, `.env.example`, `tests/test_clarafin.py`, `README.md`

---

## 1. Tujuan & Batasan (Goals, Non-Goals, Constraints)

### Intent & Goals
Pengguna ingin mencoba berbagai model LLM dari **Google Gemini**, **Groq** (tier gratis untuk model open-weight seperti GPT-OSS, Qwen, dan Llama yang tersedia), dan **xAI Grok** langsung dari sidebar Streamlit Clarafin AI, disertai mekanisme **fallback otomatis sesuai best practice** ketika sebuah model terkena limit (`429`), batas token per menit (`413` / TPM), gangguan jaringan/timeout (`503`/`504`), atau gagal memanggil tool.

### Non-Goals
- Tidak menambahkan database eksternal atau autentikasi multi-user (ledger tetap memakai `st.session_state["clarafin_db"]`).
- Tidak memakai gateway berbayar pihak ketiga (OpenRouter/LiteLLM) agar user bisa langsung memakai API key masing-masing provider (termasuk free tier Google AI Studio dan Groq).
- Tidak menyimpan API key yang diketik user lewat UI sidebar ke disk atau `.env` secara otomatis (hanya disimpan sementara di `st.session_state`).

### Constraints
1. **Groq Free Tier (`8.000 TPM`, `30 RPM`, `1.000 RPD`, `200.000 TPD`):** Limit TPM berlaku di level **organisasi** dan mudah terlampaui jika riwayat chat panjang dikirim bersama 9 skema `@tool`.
2. **Kompatibilitas Tool Calling:** Seluruh model di Clarafin harus mendukung `bind_tools` / LangChain `create_agent` (9 `@tool` Clarafin).
3. **Ketersediaan Key Dinamis:** Pengguna bisa mengisi 1, 2, atau 3 API key sekaligus (`GEMINI_API_KEY`, `GROQ_API_KEY`, `XAI_API_KEY`) melalui `.env` maupun input password di sidebar.
4. **Anti-Slug Kadaluarsa:** Beberapa model lama Groq/xAI cepat dipensiunkan (misalnya `llama-3.3-70b-versatile` di Groq Free tier dan `grok-3` di xAI). UI perlu mendukung **daftar kurasi aktif**, tombol **Muat Model Live dari API**, dan input **Custom Model ID**.

---

## 2. Arsitektur Komponen

```mermaid
flowchart TD
    UI["Sidebar UI<br/>Pilih Provider & Model / Custom ID / Tombol Muat Model Live / API Keys"]
    KEY["resolve_provider_api_keys<br/>Gabungkan .env + st.session_state sidebar"]
    COOLDOWN["Session Cooldown Tracker<br/>Catat model/provider yg kena 429/401/503 sementara"]
    PLAN["build_fallback_chain<br/>1) Pilihan User -> 2) Sibling Se-Provider -> 3) Lintas Provider (key aktif & non-cooldown)"]
    CLASSIFY["_classify_llm_error<br/>auth/quota vs rate_limit vs transient vs model/tool_error"]
    FACTORY["build_chat_llm<br/>ChatGoogleGenerativeAI | ChatGroq | ChatXAI"]
    TURN["run_clarafin_turn<br/>History window adaptif + ThreadPoolExecutor deadline 60 dtk"]

    UI --> KEY --> PLAN
    COOLDOWN --> PLAN
    PLAN --> TURN
    TURN --> FACTORY
    TURN -->|"Jika error"| CLASSIFY
    CLASSIFY -->|"Update cooldown & lompat kandidat"| COOLDOWN
    CLASSIFY -->|"Lanjut model/provider berikut"| PLAN
```

### A. Provider & Model Registry (`PROVIDER_CONFIGS` & `DEFAULT_MODEL_CATALOG`)
Setiap entry model direpresentasikan secara seragam:
- `provider`: `"google"` | `"groq"` | `"xai"`
- `model_id`: string slug resmi API (contoh: `gemini-3.5-flash-lite`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `grok-4.3`, `grok-4.7`)
- `label`: nama tampil ramah di dropdown UI (contoh: `[Groq] openai/gpt-oss-120b (Free • 500 t/s)`)
- `env_var`: `"GEMINI_API_KEY"` | `"GROQ_API_KEY"` | `"XAI_API_KEY"`
- `supports_tools`: `bool`
- `history_msg_limit` & `history_char_limit`: batas konteks (lebih ringkas untuk Groq Free Tier: 6 pesan x 600 karakter; standar untuk Gemini/xAI: 10 pesan x 1.000 karakter)
- `allow_temperature`: `bool` (khusus `gemini-3.5*` tetap menonaktifkan `temperature` agar tidak memicu warning SDK)

Daftar kurasi awal:
- **Google Gemini:** `gemini-3.5-flash-lite` (default cepat), `gemini-3.1-flash-lite`, `gemini-4-hydrogen`
- **Groq (Free Plan):** `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, `meta-models/muse-spark-open`, `minimaxai/minimax-m2.7`
- **xAI Grok:** `grok-4.3` (cepat & hemat), `grok-4.7` (flagship), `grok-4.20-0309-non-reasoning`, `grok-build-0.1`

Ditambah dukungan **Live Model Discovery (`fetch_provider_models`)**:
- Groq: `GET https://api.groq.com/openai/v1/models` (filter model non-chat seperti `whisper`, `safeguard`, `tts`).
- xAI: `GET https://api.x.ai/v1/models` (filter model text/chat).
- Plus opsi **Custom Model ID** di sidebar jika user ingin menguji model baru/khusus (mis. model preview atau model Enterprise Groq seperti `llama-3.3-70b-versatile`).

### B. Factory LLM Adapter (`build_chat_llm`)
Menggantikan factory tunggal Gemini menjadi dispatch per provider:
- **`google`** -> `ChatGoogleGenerativeAI(model=..., google_api_key=..., timeout=max(10.0, timeout_sec), max_retries=max_retries, client_args={"timeout": timeout_sec})`
- **`groq`** -> `ChatGroq(model=..., api_key=..., timeout=timeout_sec, max_retries=max_retries, temperature=0.2)`
- **`xai`** -> `ChatXAI(model=..., api_key=..., timeout=timeout_sec, max_retries=max_retries, temperature=0.2)`

Setiap adapter memakai `max_retries=1` (atau rendah) di level SDK agar error `429`/`503`/`504` langsung diserahkan ke orchestrator kita untuk fallback cepat tanpa tertahan backoff internal berpuluh detik.

### C. Best-Practice Fallback Chain & Error Classifier (`run_clarafin_turn`)

1. **Resolusi Kandidat & Filter Key Aktif (`build_fallback_chain`):**
   - Ambil model pilihan user sebagai posisi #1 (wajib punya API key aktif; jika kosong, UI menampilkan peringatan jelas dan langsung tawarkan tombol/auto-pick ke provider yang key-nya aktif).
   - Tambahkan **kandidat cadangan hanya untuk provider yang API key-nya tersedia**:
     - Prioritaskan 1 sibling cepat di provider yang sama (kecuali bila error menyentuh limit organisasi/auth), lalu lanjut ke urutan global lintas provider (`google` -> `groq` -> `xai`, dengan model utama masing-masing `gemini-3.5-flash-lite`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `grok-4.3`).
   - Pastikan urutan bebas duplikat (`provider`, `model_id`).

2. **Klasifikasi Error & Aksi Lompat (`_classify_llm_error`):**

| Kategori Error | Contoh Sinyal Error | Strategi Lompat | Cooldown di Session State |
| :--- | :--- | :--- | :--- |
| `auth_or_quota` | `401`, `403`, `402`, `invalid_api_key`, `insufficient_quota`, `billing`, `credits`, `permission_denied`, `rpd`, `tpd` | **Lewati seluruh sisa model di provider ini**, langsung lompat ke provider lain yang key-nya aktif | Provider dibekukan sementara (`300 dtk` atau sampai API key diubah di UI) |
| `org_rate_limit` | `429`, `rate limit`, `too many requests`, `tokens per minute`, `tpm`, `rpm` pada **Groq** (limit organisasi) atau `resource_exhausted` | **Langsung lompat ke provider berikutnya** agar tidak percuma menabrak kuota organisasi yang sama | Model & provider (untuk Groq RPM/TPM) cooldown `45 dtk` |
| `model_rate_or_payload` | `413` (*payload too large*), `429` khusus model tertentu | Coba sibling lebih ringan/hemat atau lintas provider | Model cooldown `45 dtk` |
| `transient` | `504`, `503`, `500`, `deadline_exceeded`, `ReadTimeout`, `ConnectError`, `TimeoutError`, `high demand` | Coba sibling cepat lalu lintas provider | Model cooldown `30 dtk` |
| `model_or_tool_error` | `404`, `decommissioned`, `model_not_found`, `tool_use_failed`, `failed_generation` | Lompat ke model fallback berikut yang stabil tool calling-nya (terutama ke Gemini / GPT-OSS / Grok) | Model cooldown `120 dtk` |
| `fatal_local` | Bug kode internal / seluruh provider tidak punya API key | Berhenti & tampilkan pesan error ramah berbahasa Indonesia | Tidak ada |

3. **Alokasi Deadline & Cooldown Bypass:**
   - Total batas waktu satu turn tetap terjaga di `turn_timeout_sec = 60.0` detik.
   - Setiap kandidat mendapat porsi waktu berimbang agar masih menyisakan cukup waktu bagi model cadangan berikutnya (mis. max 20 detik per LLM call, sisa budget dibagi proporsional).
   - Jika suatu saat **semua** kandidat ber-API key sedang dalam masa cooldown (misalnya user spam sangat cepat), sistem tetap mencoba model terakhir yang cooldown-nya paling cepat habis sebagai *graceful last resort* daripada langsung menyerah.

4. **Transparansi UI & Artefak:**
   - Pesan balasan AI menyimpan `provider_used`, `model_used`, dan `fallback_reason`.
   - Expander *"Berpikir X dtk • N langkah"* menampilkan langkah fallback bila terjadi perpindahan model/provider (misalnya *"Dialihkan dari Groq (openai/gpt-oss-120b) ke Google Gemini (gemini-3.5-flash-lite) karena limit 429"*).
   - Sidebar menampilkan status key 3 provider (`.env` / input manual / belum diisi) serta tombol **Muat Model Live**.

---

## 3. Dependensi & Keamanan

- **`requirements.txt`:** tambahkan `langchain-groq>=1.2.0` dan `langchain-xai>=1.4.0`.
- **`.env.example`:** dokumentasikan `GEMINI_API_KEY`, `GROQ_API_KEY`, dan `XAI_API_KEY`.
- **`.gitignore`:** sudah mengecualikan `.env` dan `.venv/`. Input key di sidebar menggunakan `type="password"` dan hanya disimpan di `st.session_state`.

---

## 4. Rencana Pengujian

1. Unit test mock factory `build_chat_llm` untuk provider `google`, `groq`, dan `xai` (verifikasi parameter `timeout`, `max_retries`, `temperature` rule untuk Gemini 3.5, dan error ketika key kosong).
2. Unit test `_classify_llm_error` & `build_fallback_chain` (verifikasi pemfilteran hanya provider yang punya API key, lompat langsung lintas provider saat `401` / Groq org `429` TPM, dan skip cooldown).
3. Unit test `run_clarafin_turn` untuk skenario fallback berantai: `Groq 429` -> `Gemini sukses`, `Grok 401` -> `skip seluruh Grok` -> `Groq/Gemini sukses`, `tool_use_failed` -> fallback sukses, dan kepatuhan `turn_timeout_sec`.
4. Unit test parser respons `/v1/models` untuk `fetch_provider_models` (memfilter model non-chat seperti `whisper` / image / video).
5. Verifikasi `AppTest` & `pytest` penuh setelah implementasi selesai.
