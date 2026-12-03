# Clarafin AI — Streamlit Multi-Provider Financial Co-Pilot

Implementasi chatbot AI domain **keuangan personal & konsultasi finansial bersertifikat** menggunakan **Streamlit**, **LangChain (`create_agent`)**, dan **Multi-Provider LLM** (**Google Gemini**, **Groq Free Tier**, dan **xAI Grok**). Proyek ini merupakan adaptasi domain keuangan dari lembar kerja Pertemuan 13 (`ds132.py`) yang mengacu pada arsitektur **Clarafin AI**.

- **Kelompok:** Campur Aduk (Rio, Salma, Salwa)
- **Aplikasi Utama:** `ds132.py`
- **Test Suite:** `tests/test_clarafin.py`

---

## Fitur Utama

1. **Pencatatan Transaksi Bahasa Slang Indonesia (`check_and_prepare_transaction`)**
   - Memahami format slang nominal Indonesia (`seceng`, `goceng`, `ceban`, `noban`, `gocap`, `cepek`, `gopek`, `sejuta`, serta suffix `rb`, `ribu`, `k`, `jt`, `juta`, `m`), multi-item dalam satu prompt, dan pemetaan kategori kanonik (`CanonicalCategory`).
2. **Validasi Prasyarat Dompet & Human-in-the-Loop**
   - AI **tidak pernah** langsung mengubah saldo. Jika dompet yang disebut user belum terdaftar (misalnya `Bank Jago`), draf transaksi ditahan dan UI menampilkan kartu **Prasyarat Dompet** (`+ Buat Dompet` atau alihkan ke dompet yang sudah ada dengan `0` kuota AI).
3. **Analisa Arus Kas & Rincian Pengeluaran (`get_cashflow_summary`)**
   - Mendukung tampilan **Money Flow** (pemasukan, pengeluaran, net cashflow, grafik batang, dan tabel persentase kategori) serta rincian pengeluaran per merchant atau kata kunci (misalnya total belanja kopi).
4. **Perencanaan Tabungan, Budget & Tagihan**
   - Menyusun draf interaktif **Goal Tabungan**, **Batas Budget Kategori**, dan **Pengingat Tagihan Rutin** yang baru masuk ke ledger saat user menekan tombol konfirmasi.
5. **Edukasi Netral & Pencocokan Konsultan (`match_experts_and_package`)**
   - Memberikan arahan finansial secara netral (tanpa mendikte merek/produk investasi) lalu mencocokkan masalah user dengan **15 paket resmi Clarafin** dan **1–3 dari 6 konsultan bersertifikat** (`CFP®`, `CFA®`, `QWP®`, `AWP®`, `CPA`, `BKP`, `AEPP®`).
6. **Multi-Provider LLM & Best-Practice Fallback Otomatis (`Google Gemini`, `Groq`, `xAI Grok`)**
   - Sapaan ringan dijawab deterministik (`0` kuota AI). Pengguna bebas memilih model dari **Google Gemini**, **Groq (Gratis: GPT-OSS, Qwen, Muse, dll.)**, atau **xAI Grok**, memasukkan **Custom Model ID**, maupun memuat daftar model live dari `/models`.
   - Jika model pilihan terkena rate limit (`429` / `8.000 TPM` Groq), kuota/auth error (`401`/`403`/`RPD`), timeout (`503`/`504`/`ReadTimeout`), atau `tool_use_failed`, `run_clarafin_turn` melakukan cooldown sesi & fallback berantai lintas provider yang API key-nya aktif.

---

## Arsitektur Sistem

Aplikasi dibangun dengan pendekatan **multi-lapis** dalam satu modul terstruktur (`ds132.py`) dengan penyimpanan in-memory di `st.session_state["clarafin_db"]`:

```mermaid
flowchart TD
    UI["Lapisan UI Streamlit<br/>main, Filter Provider/Model, Custom Model, Live Refresh, Session API Keys"]
    PRE["Deterministic Pre-Filter<br/>match_pure_greeting (0 Kuota AI)"]
    ORCH["Turn Orchestrator & Fallback<br/>run_clarafin_turn, build_fallback_chain, Cooldown Tracker (Timeout 60 dtk)"]
    CLASS["Error Classifier<br/>classify_llm_error (auth_or_quota, org_rate_limit, transient, model_or_tool_error)"]
    AGENT["LangChain Agent<br/>create_clarafin_agent_and_artifacts (create_agent + recursion_limit 10)"]
    LLM["Multi-Provider LLM Factory (build_chat_llm)<br/>ChatGoogleGenerativeAI | ChatGroq | ChatXAI"]
    TOOLS["9 LangChain @tool<br/>Validasi, Agregasi, Draft Proposal, Expert Matching, Web Search"]
    ENGINE["Engine Deterministik & Katalog<br/>parse_indonesian_amount, normalize_canonical_category, tool_*, confirm_*"]
    STATE["Session State Ledger<br/>clarafin_db: wallets, transactions, budgets, goals, bills"]

    UI -->|"Input User / Quick Prompt"| PRE
    PRE -->|"Sapaan murni / tanya fitur"| UI
    PRE -->|"Pertanyaan / aksi finansial"| ORCH
    ORCH -->|"Windowing adaptif per provider"| AGENT
    AGENT <-->|"Reasoning & Function Calling"| LLM
    AGENT -->|"Panggil Tool"| TOOLS
    TOOLS --> ENGINE
    ENGINE -->|"Read-only / Siapkan Draft"| STATE
    TOOLS -->|"Kumpulkan artifacts per turn"| UI
    ORCH -->|"Jika error/limit"| CLASS
    CLASS -->|"Cooldown & lompat ke kandidat aktif berikut"| ORCH
    UI -->|"Klik tombol Konfirmasi User"| ENGINE
    ENGINE -->|"Mutasi Saldo & Simpan Record (0 Kuota)"| STATE
```

### Rincian Tiap Lapisan

| Lapisan | Komponen Kunci | Tanggung Jawab |
| :--- | :--- | :--- |
| **UI & Rendering** | `main()`, `_init_session_state()`, `_build_sidebar_model_options()`, `_render_ai_message()`, `_render_analytical_cards()`, `_render_action_cards()` | Menampilkan chat, sidebar kuota AI, pemilih **Provider + Model** (termasuk `Custom Model ID`, tombol `Muat Model Live`, dan input password API key sesi yang tidak ditulis ke disk), badge model/alasan fallback, grafik `st.bar_chart`, `st.dataframe`, serta tombol konfirmasi interaktif. |
| **Orkestrasi & Ketahanan** | `match_pure_greeting()`, `build_fallback_chain()`, `classify_llm_error()`, `record_provider_cooldown()`, `run_clarafin_turn()` | Menyaring sapaan ringan tanpa memanggil API, menyaring kandidat fallback hanya untuk provider yang API key-nya terisi, membatasi riwayat percakapan secara adaptif (`6` pesan x `600` karakter untuk Groq `8K TPM`, `10` x `1.000` untuk Gemini/xAI), dan melompat otomatis saat galat auth/limit/timeout/tool-call. |
| **LLM Factory & Live Discovery** | `PROVIDER_CONFIGS`, `DEFAULT_MODEL_CATALOG`, `build_chat_llm()`, `fetch_provider_models()`, `resolve_provider_api_keys()` | Menginisialisasi `ChatGoogleGenerativeAI` (server `timeout >= 10s`), `ChatGroq`, atau `ChatXAI` dengan `max_retries=1` dan timeout terikat, serta mendukung pengambilan daftar model chat aktif dari `/openai/v1/models` (Groq) dan `/v1/models` (xAI). |
| **Tools & Engine Deterministik** | `create_clarafin_agent_and_artifacts()`, `tool_*`, `confirm_*`, `run_bounded_web_search()` | Menyediakan 9 `@tool` untuk agen, mengisi `artifacts` per turn untuk dirender UI, membatasi pencarian web `DDGS` ke `4.0` detik secara non-blocking, dan memisahkan tahap *drafting* (AI) dari *commit/mutasi* (klik tombol user). |
| **Data & Katalog** | `create_default_clarafin_db()`, `CLARAFIN_CATALOG_PACKAGES`, `CLARAFIN_CONSULTANTS` | Menyimpan portofolio demo (3 dompet awal: `BCA`, `GoPay`, `Cash`; transaksi bulan lalu & berjalan; 3 budget; 1 goal; 2 tagihan rutin) serta 15 paket layanan dan 6 profil konsultan. |

---

## Alur Eksekusi (Flow)

### 1. Siklus Satu Giliran Percakapan & Konfirmasi Aksi

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI (main)
    participant Pre as match_pure_greeting
    participant Orch as run_clarafin_turn
    participant Agent as LangChain Agent (Gemini / Groq / xAI)
    participant Tools as Clarafin @tool & Engine
    participant DB as clarafin_db (session_state)

    User->>UI: Kirim pesan / klik contoh prompt
    UI->>Pre: Cek apakah sapaan murni / tanya kemampuan
    alt Sapaan murni
        Pre-->>UI: Balas deterministik (quota_cost = 0)
    else Butuh penalaran AI
        UI->>Orch: Kirim prompt + model/provider terpilih + provider_keys + cooldowns
        Orch->>Agent: agent.invoke(..., recursion_limit=10) dalam ThreadPoolExecutor (60 dtk)
        opt Error / Rate Limit (429 TPM, 401/403 Auth, 503/504 Timeout, tool_use_failed)
            Orch->>Agent: Catat cooldown & fallback berantai ke model/provider aktif berikut
        end
        loop Tool Calling
            Agent->>Tools: Panggil @tool sesuai konteks
            Tools->>DB: Baca saldo/transaksi/budget atau validasi dompet
            Tools-->>Agent: Hasil terstruktur + simpan ke artifacts
        end
        Agent-->>Orch: AIMessage final
        Orch-->>UI: Normalisasi Rp X.XXX + kembalikan text & artifacts
        UI-->>User: Tampilkan thinking steps, jawaban, grafik/tabel, dan kartu draf
        opt User klik tombol aksi pada kartu
            User->>UI: Klik "Konfirmasi & Catat" / "+ Buat Dompet" / "Pakai ..." / "+ Buat Goal Ini"
            UI->>DB: Panggil confirm_* / rebind_pending_tx_to_wallet (0 kuota AI)
            UI->>User: st.rerun() dengan saldo & sidebar terbaru
        end
    end
```

### 2. Alur Prasyarat Dompet Baru
Saat user mengetik *"abis makan 45rb pake bank jago"* tetapi `Bank Jago` belum ada di `clarafin_db["wallets"]`:
1. `check_and_prepare_transaction` mengembalikan `status="missing_wallet"`, `transaction_draft=None`, dan `wallet_creation_draft`.
2. UI merender kartu **Prasyarat Dompet** berisi input saldo awal + tombol `+ Buat Dompet Bank Jago` serta tombol cepat `Pakai BCA`, `Pakai GoPay`, `Pakai Cash`.
3. Jika user membuat dompet baru (`confirm_create_wallet_and_unlock_tx`) atau memindahkan dompet (`rebind_pending_tx_to_wallet`), sistem langsung membuka **Draf Transaksi** siap konfirmasi tanpa memotong kuota AI lagi.

---

## Daftar Function Calls (`@tool` LangChain & Engine)

### A. LangChain Tools yang Tersedia untuk Agen (`create_clarafin_agent_and_artifacts`)

| Nama `@tool` | Parameter Utama | Engine di Baliknya | Output / Efek Artifact ke UI |
| :--- | :--- | :--- | :--- |
| `get_user_wallets` | *(tanpa parameter)* | `tool_get_user_wallets(db)` | Daftar seluruh dompet aktif (`BCA`, `GoPay`, `Cash`, dll.), saldo IDR, persentase porsi, dan total saldo. |
| `get_cashflow_summary` | `period` (`this_month`, `last_month`, `last_30_days`, `last_90_days`, `YYYY-MM`), `group_by` (`category`, `merchant`, `wallet`, `income_to_expense_flow`), `keyword_filter` | `tool_get_cashflow_summary(db, ...)` | Agregasi pemasukan, pengeluaran, transfer, net cashflow. Mengisi `artifacts["money_flow_card"]` (untuk `income_to_expense_flow`) atau `artifacts["spending_breakdown_table"]` (untuk rincian merchant/dompet/filter kata kunci seperti `"kopi"`). |
| `get_budget_and_bills_status` | *(tanpa parameter)* | `tool_get_budget_and_bills_status(db)` | Status anggaran bulan berjalan (terpakai, sisa, persentase, flag `is_over_budget`), daftar `goals`, dan `upcoming_bills`. |
| `check_and_prepare_transaction` | `items` (`title`, `amount_idr`, `type`, `raw_category`, `wallet_hint`, `target_wallet_hint`), `default_wallet_hint` | `tool_check_and_prepare_transaction(db, ...)` | Memvalidasi nominal slang, kategori kanonik, dan keberadaan dompet. Mengisi `artifacts["transaction_draft"]` jika dompet valid, atau `artifacts["wallet_creation_draft"]` jika dompet belum ada. |
| `propose_goal_draft` | `title`, `target_amount_idr`, `months=6`, `priority='needs'`, `saved_amount_idr=0` | `tool_propose_goal_draft(db, ...)` | Menghitung estimasi tabungan bulanan dan tanggal target, lalu mengisi `artifacts["goal_draft"]`. |
| `propose_budget_draft` | `category`, `limit_amount_idr` | `tool_propose_budget_draft(db, ...)` | Memetakan kategori induk kanonik dan membandingkannya dengan pengeluaran bulan berjalan, lalu mengisi `artifacts["budget_draft"]`. |
| `propose_bill_draft` | `title`, `amount_idr`, `due_day`, `category=''`, `frequency='monthly'` | `tool_propose_bill_draft(...)` | Menghitung tanggal jatuh tempo berikutnya (`_compute_next_due_date` WIB) dan mengisi `artifacts["bill_draft"]`. |
| `match_experts_and_package` | `target`, `main_topic`, `budget_tier`, `method='online'`, `specific_tags`, `user_goal_summary` | `tool_match_experts_and_package(...)` | Memberi skor deterministik ke 15 paket dan 6 konsultan Clarafin; mengisi `artifacts["matching"]` (1 paket + 1–3 konsultan terbaik + ringkasan intake). |
| `search_financial_knowledge` | `query` | `run_bounded_web_search(query, timeout_sec=4.0)` | Mencari ringkasan via `DDGS` maksimal 3 hasil dalam batas waktu 4 detik (non-blocking). Hanya dipakai bila user meminta angka/kurs/regulasi terkini; jika gagal/timeout mengembalikan instruksi fallback netral. |

### B. Fungsi Konfirmasi UI (Human-in-the-Loop, 0 Kuota AI)

| Fungsi | Pemicu di UI | Efek Mutasi ke `clarafin_db` |
| :--- | :--- | :--- |
| `confirm_create_wallet_and_unlock_tx(db, wallet_draft, initial_balance_idr)` | Tombol `+ Buat Dompet <Nama>` | Menambahkan dompet baru ke `db["wallets"]` dan mengubah item tertunda menjadi `transaction_draft` siap konfirmasi. |
| `rebind_pending_tx_to_wallet(db, pending_items, wallet_id)` | Tombol `Pakai <Dompet>` | Mengikat ulang item transaksi tertunda ke dompet yang sudah ada tanpa memanggil LLM. |
| `confirm_transaction_draft(db, tx_draft)` | Tombol `Konfirmasi & Catat` | Menyimpan transaksi ke `db["transactions"]` dan memperbarui `balance_idr` pada dompet asal (dan tujuan untuk transfer). |
| `confirm_goal_draft(db, goal_draft)` | Tombol `+ Buat Goal Ini` | Menambahkan goal baru ke `db["goals"]`. |
| `confirm_budget_draft(db, budget_draft)` | Tombol `+ Pasang Budget` | Memperbarui atau menambah batas budget kategori bulan berjalan di `db["budgets"]`. |
| `confirm_bill_draft(db, bill_draft)` | Tombol `+ Aktifkan Pengingat` | Menambahkan pengingat tagihan rutin baru ke `db["bills"]`. |

### C. Utilitas Parsing, Normalisasi & Orkestrasi Penting

- `load_env_file(env_path)` — Memuat `GEMINI_API_KEY`, `GROQ_API_KEY`, `XAI_API_KEY` dari `.env` ke `os.environ`.
- `resolve_provider_api_keys(session_keys)` — Menggabungkan key dari input sesi sidebar dengan `.env` tanpa menimpa disk.
- `fetch_provider_models(provider, api_key, timeout_sec=5.0)` — Memuat model chat aktif dari `/models` Groq atau xAI dan menyaring model non-chat (`whisper`, `safeguard`, `image`, `video`).
- `classify_llm_error(exc, provider)`, `build_fallback_chain(...)`, & `clear_provider_cooldowns(...)` — Mengklasifikasikan galat (`auth_or_quota`, `org_rate_limit`, `model_rate_or_payload`, `transient`, `model_or_tool_error`), membangun rantai fallback terikat (maks 2 model per provider, `google -> groq -> xai`), serta mereset cooldown saat API key diubah di UI.
- `_merge_transaction_draft(...)`, `_build_draft_history_note(...)`, & `recover_and_strip_leaked_tool_calls(...)` — Menggabungkan draf transaksi jika dipanggil beberapa kali dalam 1 giliran, memberi catatan status draf pada riwayat chat agar tidak terulang, serta mengeksekusi & membersihkan sintaks tool yang bocor ke teks balasan model open-weight.
- `parse_indonesian_amount(value)` — Mengonversi slang nominal Rupiah (`25k`, `45rb`, `1,5jt`, `goceng`, `ceban`, `gocap`, `cepek`) menjadi bilangan bulat `int`.
- `normalize_canonical_category(raw_category, tx_type, context_hint)` — Memetakan kata kunci bebas ke tipe (`income` / `expense` / `transfer`) dan kategori kanonik Clarafin.
- `format_idr(amount)` & `normalize_narrative_idr(text)` — Memformat seluruh nominal ke `Rp X.XXX` (tanpa `,00`) dan membersihkan karakter em dash (`—`).
- `build_chat_llm(api_key, model_name, timeout_sec=20.0, max_retries=1, provider=None)` — Factory adapter native `ChatGoogleGenerativeAI`, `ChatGroq`, dan `ChatXAI`.
- `run_clarafin_turn(...)` — Entry point eksekusi 1 giliran percakapan lengkap dengan windowing adaptif, deadline 60 detik, cooldown, dan fallback lintas provider otomatis.

---

## Struktur Repositori

```text
.
├── ds132.py                 # Aplikasi utama Streamlit + Agent LangChain + Tools & Katalog Clarafin
├── tests/
│   └── test_clarafin.py     # Unit test & regression test (parsing slang, tools, timeout & fallback)
├── requirements.txt         # Dependensi Python proyek
├── .env.example             # Template environment variable (GEMINI_API_KEY, GROQ_API_KEY, XAI_API_KEY)
├── .gitignore               # Mengecualikan .env, .venv, __pycache__, dan cache lokal
├── ds13.docx                # Lembar kerja Pertemuan 13 (kelompok Campur Aduk)
├── Langchain.ipynb          # Notebook referensi LangChain kelas
└── setup_and_verify.ipynb   # Notebook setup & verifikasi environment kelas
```

---

## Cara Menjalankan Secara Lokal

### 1. Siapkan Environment & Dependensi
Disarankan memakai Python 3.11+ dalam virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Konfigurasi API Key (Gemini / Groq / xAI Grok)
Salin template `.env.example` menjadi `.env`, lalu isi minimal satu key (`GEMINI_API_KEY`, `GROQ_API_KEY` gratis dari `console.groq.com`, dan/atau `XAI_API_KEY` dari `console.x.ai`):

```bash
cp .env.example .env
# Edit .env dan isi GEMINI_API_KEY / GROQ_API_KEY / XAI_API_KEY
```

Atau kamu juga bisa menempelkan API key sementara langsung melalui panel **"API Keys Provider (.env / Sesi)"** di sidebar aplikasi Streamlit.

### 3. Jalankan Aplikasi Streamlit

```bash
.venv/bin/streamlit run ds132.py
```

Aplikasi akan berjalan secara default di `http://localhost:8501`.

### 4. Jalankan Pengujian (`pytest`)

```bash
.venv/bin/pytest tests/test_clarafin.py -v
```
