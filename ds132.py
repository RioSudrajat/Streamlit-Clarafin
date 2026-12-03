"""
Clarafin AI — Asisten Keuangan Personal & Konsultasi Bersertifikat (Streamlit + LangChain + Gemini)
Adaptasi domain keuangan dari starter template Multazam (Pertemuan 13) mengacu pada arsitektur Clarafin AI.

Cara jalankan:
    .venv/bin/streamlit run ds132.py
"""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import date, datetime, timedelta, timezone
import inspect
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import uuid

from ddgs import DDGS
import httpx
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_xai import ChatXAI
import pandas as pd
import streamlit as st

WIB_TZ = timezone(timedelta(hours=7))
DEFAULT_MODEL_NAME = "gemini-3.5-flash-lite"
FALLBACK_MODEL_NAME = "gemini-3.5-flash-lite"
DEFAULT_LLM_TIMEOUT_SEC = 20.0
DEFAULT_WEB_SEARCH_TIMEOUT_SEC = 4.0
DEFAULT_TURN_TIMEOUT_SEC = 60.0

PROVIDER_PRIORITY: tuple[str, ...] = ("google", "groq", "xai")

PROVIDER_CONFIGS: dict[str, dict[str, Any]] = {
    "google": {
        "label": "Google Gemini",
        "env_var": "GEMINI_API_KEY",
        "default_model": "gemini-3.5-flash-lite",
        "models_url": "",
        "history_msg_limit": 10,
        "history_char_limit": 1000,
    },
    "groq": {
        "label": "Groq (Gratis)",
        "env_var": "GROQ_API_KEY",
        "default_model": "openai/gpt-oss-120b",
        "models_url": "https://api.groq.com/openai/v1/models",
        "history_msg_limit": 6,
        "history_char_limit": 600,
    },
    "xai": {
        "label": "xAI Grok",
        "env_var": "XAI_API_KEY",
        "default_model": "grok-4.3",
        "models_url": "https://api.x.ai/v1/models",
        "history_msg_limit": 10,
        "history_char_limit": 1000,
    },
}

DEFAULT_MODEL_CATALOG: list[dict[str, Any]] = [
    {"provider": "google", "model_id": "gemini-3.5-flash-lite", "tier_note": "Cepat • Default", "supports_tools": True},
    {"provider": "google", "model_id": "gemini-3.1-flash-lite", "tier_note": "Flash Lite", "supports_tools": True},
    {"provider": "google", "model_id": "gemini-4-hydrogen", "tier_note": "Eksperimental", "supports_tools": True},
    {"provider": "groq", "model_id": "openai/gpt-oss-120b", "tier_note": "Free Plan • Tool Use", "supports_tools": True},
    {"provider": "groq", "model_id": "qwen/qwen3.8-27b", "tier_note": "Free Plan • Parallel Tools", "supports_tools": True},
    {"provider": "groq", "model_id": "openai/gpt-oss-20b", "tier_note": "Free Plan • Ultra Cepat", "supports_tools": True},
    {"provider": "groq", "model_id": "meta-models/muse-spark-open", "tier_note": "Free Plan • Parallel Tools", "supports_tools": True},
    {"provider": "groq", "model_id": "minimaxai/minimax-m2.7", "tier_note": "Free Plan • Parallel Tools", "supports_tools": True},
    {"provider": "xai", "model_id": "grok-4.3", "tier_note": "Cepat & Hemat", "supports_tools": True},
    {"provider": "xai", "model_id": "grok-4.7", "tier_note": "Flagship Grok", "supports_tools": True},
    {"provider": "xai", "model_id": "grok-4.20-0309-non-reasoning", "tier_note": "1M Context", "supports_tools": True},
    {"provider": "xai", "model_id": "grok-build-0.1", "tier_note": "Ekonomis", "supports_tools": True},
]

AVAILABLE_MODELS = [item["model_id"] for item in DEFAULT_MODEL_CATALOG]

QUOTA_PLANS: dict[str, dict[str, Any]] = {
    "free": {"label": "Free", "limit": 40, "price_idr": 0},
    "pro_monthly": {"label": "Pro Bulanan", "limit": 400, "price_idr": 49_000},
    "unlimited": {"label": "Unlimited", "limit": -1, "price_idr": 99_000},
}


def load_env_file(env_path: Path | str = ".env") -> dict[str, str]:
    """Load key=value pairs from .env into os.environ without failing when absent."""
    path = Path(env_path)
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        clean_key = key.strip()
        clean_val = value.strip().strip('"').strip("'")
        os.environ[clean_key] = clean_val
        loaded[clean_key] = clean_val
    return loaded


def format_idr(amount: int) -> str:
    """Format an integer Rupiah amount with Indonesian thousand dots (Rp X.XXX)."""
    value = int(round(amount))
    sign = "-" if value < 0 else ""
    digits = f"{abs(value):,}".replace(",", ".")
    return f"{sign}Rp {digits}"


def sanitize_no_em_dash(text: str) -> str:
    """Replace em/en dashes with standard punctuation per Clarafin copy rules."""
    cleaned = text.replace("\u2014", ", ").replace("\u2013", "-")
    cleaned = re.sub(r"\s+,", ",", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned)
    return cleaned.strip()


def normalize_narrative_idr(text: str) -> str:
    """Normalize plain Rupiah figures in narrative prose to integer Rp X.XXX without ,00."""
    cleaned = sanitize_no_em_dash(text)
    cleaned = re.sub(r"(?i)\b(?:rp\.?|idr)\s*([0-9][0-9.]*)(?:,00|\.00)\b", lambda m: format_idr(int(m.group(1).replace(".", ""))), cleaned)
    return cleaned


_SLANG_AMOUNT_WORDS: dict[str, int] = {
    "seceng": 1_000,
    "goceng": 5_000,
    "ceban": 10_000,
    "noban": 20_000,
    "gocap": 50_000,
    "cepek": 100_000,
    "gopek": 500_000,
    "sejuta": 1_000_000,
}

_SCALE_MULTIPLIERS: dict[str, int] = {
    "rb": 1_000,
    "ribu": 1_000,
    "k": 1_000,
    "jt": 1_000_000,
    "juta": 1_000_000,
    "m": 1_000_000_000,
}


def parse_indonesian_amount(value: str | int | float) -> int:
    """Parse Indonesian slang/formatted Rupiah expressions into integer IDR."""
    if isinstance(value, (int, float)):
        return int(round(value))
    raw = str(value).strip().lower()
    if not raw:
        raise ValueError("Nominal tidak boleh kosong")

    for word, amount in _SLANG_AMOUNT_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", raw):
            return amount

    cleaned = re.sub(r"(?i)\b(?:rp\.?|idr)\b", "", raw).strip()
    scale_match = re.match(r"^([0-9]+(?:[.,][0-9]+)?)\s*(rb|ribu|k|jt|juta|m)\b", cleaned)
    if scale_match:
        num_str = scale_match.group(1).replace(",", ".")
        unit = scale_match.group(2)
        return int(round(float(num_str) * _SCALE_MULTIPLIERS[unit]))

    digits_only = re.sub(r"[^0-9]", "", re.sub(r"(?:,00|\.00)$", "", cleaned))
    if not digits_only:
        raise ValueError(f"Nominal tidak dikenali: {value!r}")
    return int(digits_only)


# ---------------------------------------------------------------------------
# Layer 1: Deterministic Greeting Prefilter (0 AI Quota)
# ---------------------------------------------------------------------------

_BLOCKED_FINANCIAL_TOKENS = {
    "saldo", "uang", "duit", "kopi", "makan", "belanja", "cicilan", "paylater",
    "paylaterku", "kpr", "budget", "goal", "goals", "tagihan", "dompet",
    "wallet", "transaksi", "pengeluaran", "pemasukan", "gaji", "gajian",
    "catat", "hitung", "rekomendasi", "konsultan", "advisor", "praktisi",
    "investasi", "beli", "bayar", "transfer", "pinjol", "utang", "hutang",
    "pajak", "tabungan", "nabung", "rupiah", "rp", "idr", "goceng", "gocap",
    "cepek", "seceng", "ribu", "juta", "berapa", "gimana", "bagaimana",
    "kenapa", "mengapa", "apa", "siapa", "kapan", "tolong", "bantu", "cek",
    "lihat", "buat", "buatin", "hapus", "edit", "nikah", "umkm", "pensiun",
}

_SINGLE_WORD_GREETINGS = {
    "halo": "general", "hallo": "general", "helo": "general", "hello": "general",
    "hai": "general", "hi": "general", "hey": "general", "hei": "general",
    "pagi": "pagi", "siang": "siang", "sore": "sore", "malam": "malam",
    "malem": "malam", "assalamualaikum": "salam", "waalaikumsalam": "salam",
    "makasih": "thanks", "makasi": "thanks", "terimakasih": "thanks",
    "thanks": "thanks", "thx": "thanks", "tq": "thanks",
    "ok": "ack", "oke": "ack", "okay": "ack", "okey": "ack", "sip": "ack",
    "siap": "ack", "mantap": "ack", "baik": "ack", "noted": "ack", "bye": "ack",
}

_GREETING_PAIRS = {
    ("selamat", "pagi"): "pagi",
    ("selamat", "siang"): "siang",
    ("selamat", "sore"): "sore",
    ("selamat", "malam"): "malam",
    ("selamat", "malem"): "malam",
    ("assalamu", "alaikum"): "salam",
    ("terima", "kasih"): "thanks",
    ("thank", "you"): "thanks",
    ("sama", "sama"): "ack",
    ("sampai", "jumpa"): "ack",
}

_ALLOWED_FILLERS = {
    "ya", "yah", "yaa", "dong", "deh", "nih", "kak", "min", "clarafin",
    "clara", "ai", "bang", "mas", "mba", "mbak", "bro", "sis", "banyak",
    "banget", "bgt", "sekali", "juga", "semua",
}

_CAPABILITY_HELP_PHRASES = {
    "apa yang kamu bisa lakukan",
    "apa yang bisa kamu lakukan",
    "kamu bisa apa",
    "kamu bisa apa aja",
    "kamu bisa bantu apa",
    "kamu bisa bantu apa aja",
    "bisa bantu apa",
    "bisa bantu apa aja",
    "fitur apa saja",
    "fitur apa aja",
    "fitur clarafin",
    "cara pakai clarafin",
    "cara pakai",
    "bantuan",
    "help",
}

_CAPABILITY_REPLY = (
    "Halo! Aku **Clarafin AI**, asisten keuangan pribadimu. Ini yang bisa aku bantu:\n\n"
    "1. **Catat transaksi & buat dompet** (misal: \"kopi kenangan 25k + parkir goceng pake gopay\")\n"
    "2. **Analisa arus kas & rincian pengeluaran** (misal: \"uangku lari ke mana aja bulan lalu?\")\n"
    "3. **Buat target/goal, budget & pengingat tagihan** rutin dalam satu kalimat\n"
    "4. **Edukasi keuangan netral & rekomendasi konsultan** bersertifikat sesuai masalahmu\n\n"
    "Langsung ketik saja transaksi atau pertanyaan keuanganmu!"
)

_GREETING_REPLIES = {
    "salam": "Waalaikumsalam! Ada yang bisa Clarafin AI bantu hari ini? Kamu bisa catat transaksi, cek saldo dompet, atau tanya rencana keuanganmu.",
    "pagi": "Selamat pagi! Ada yang bisa Clarafin AI bantu hari ini? Kamu bisa catat pengeluaran, cek ringkasan kas, atau buat target keuangan.",
    "siang": "Selamat siang! Ada yang bisa Clarafin AI bantu? Ketik transaksi yang ingin dicatat atau tanyakan kondisi keuanganmu.",
    "sore": "Selamat sore! Ada yang bisa Clarafin AI bantu? Kamu bisa catat transaksi harian atau cek progres anggaranmu di sini.",
    "malam": "Selamat malam! Ada yang bisa Clarafin AI bantu hari ini? Kamu bisa catat pengeluaran hari ini atau tanyakan rincian keuanganmu.",
    "thanks": "Sama-sama! Kabari saja kalau ada transaksi yang mau dicatat atau hal keuangan lain yang ingin kamu cek.",
    "ack": "Siap! Kalau ada transaksi atau pertanyaan keuangan lain, langsung tulis di sini ya.",
    "general": "Halo! Aku Clarafin AI. Kamu bisa langsung ketik transaksi untuk dicatat, cek saldo dan anggaran, atau tanya topik keuangan.",
}


def match_pure_greeting(text: str) -> str | None:
    """Return a zero-quota deterministic reply for pure greetings or capability queries."""
    trimmed = text.strip()
    if not trimmed or len(trimmed) > 140:
        return None
    if any(ch.isdigit() or ch in "%$=<>/" for ch in trimmed):
        return None

    normalized = trimmed.lower().replace("'", "").replace("\u2019", "")
    tokens = [tok for tok in re.split(r"[^a-z]+", normalized) if tok]
    if not tokens:
        return None

    joined = " ".join(tokens)
    if joined in _CAPABILITY_HELP_PHRASES:
        return _CAPABILITY_REPLY

    if len(trimmed) > 80 or len(tokens) > 6:
        return None
    if any(tok in _BLOCKED_FINANCIAL_TOKENS for tok in tokens):
        return None

    detected: str | None = None
    idx = 0
    while idx < len(tokens):
        if idx + 1 < len(tokens) and (tokens[idx], tokens[idx + 1]) in _GREETING_PAIRS:
            cat = _GREETING_PAIRS[(tokens[idx], tokens[idx + 1])]
            if detected in (None, "general") or (detected == "ack" and cat == "thanks"):
                detected = cat
            idx += 2
            continue
        tok = tokens[idx]
        if tok in _SINGLE_WORD_GREETINGS:
            cat = _SINGLE_WORD_GREETINGS[tok]
            if detected in (None, "general") or (detected == "ack" and cat == "thanks"):
                detected = cat
            idx += 1
            continue
        if tok in _ALLOWED_FILLERS:
            idx += 1
            continue
        return None

    return _GREETING_REPLIES.get(detected) if detected else None


# ---------------------------------------------------------------------------
# Canonical Categories & Institutions (aligned with Clarafin category_mapper.go)
# ---------------------------------------------------------------------------

CANONICAL_CATEGORY_RULES: list[tuple[str, str, str, list[str]]] = [
    # Income
    ("income", "Income", "Salary", ["gaji", "gajian", "salary", "payroll", "upah", "thr", "tunjangan", "honor", "gaji bulanan"]),
    ("income", "Income", "Bonus", ["bonus", "insentif", "komisi"]),
    ("income", "Income", "Pocket Money", ["uang saku", "uang jajan", "kiriman orang tua"]),
    ("income", "Business", "Sales Revenue", ["penjualan", "omzet", "omset", "jualan", "pendapatan toko"]),
    ("income", "Business", "Freelance & Client", ["freelance", "klien", "fee proyek", "honor proyek"]),
    ("income", "Investment", "Dividends", ["dividen", "bagi hasil"]),
    ("income", "Investment", "Bank Interest", ["bunga bank", "bunga deposito", "kupon sbn"]),
    ("income", "Gift", "Rewards / Cashback", ["cashback", "reward", "hadiah"]),
    # Expense: Daily Needs
    ("expense", "Food & Beverage", "Coffee Shop", ["kopi", "coffee", "kopi kenangan", "kenangan", "starbucks", "fore", "fore coffee", "janji jiwa", "tuku", "kopi tuku", "point coffee", "tomoro", "chatime", "mixue", "boba", "ngopi", "kafe"]),
    ("expense", "Food & Beverage", "Food delivery", ["gofood", "grabfood", "shopeefood", "food delivery", "pesan makan"]),
    ("expense", "Food & Beverage", "Restaurant", ["makan", "makan siang", "makan malam", "sarapan", "warteg", "restoran", "resto", "nasi padang", "bakso", "mie ayam", "gacoan", "ayam geprek", "soto", "sate"]),
    ("expense", "Food & Beverage", "Fast Food", ["mcd", "kfc", "hokben", "burger", "pizza"]),
    ("expense", "Food & Beverage", "Bakery & Cake Shop", ["roti", "kue", "bakery", "martabak", "donat"]),
    ("expense", "Transportation", "Parking & Toll", ["parkir", "parking", "tol", "e-toll", "etoll"]),
    ("expense", "Transportation", "Ride Hailing / Taxi", ["ojol", "ojek", "gojek", "goride", "gocar", "grab", "maxim", "taksi", "transportasi"]),
    ("expense", "Transportation", "Public Transport", ["krl", "commuter", "mrt", "lrt", "transjakarta", "kereta", "busway"]),
    ("expense", "Transportation", "Fuel & Gas", ["bensin", "bbm", "pertamax", "pertalite", "spbu"]),
    # Expense: Household & Bills
    ("expense", "Household Needs", "Rent / Sewa", ["kos", "kost", "kontrakan", "sewa", "sewa rumah", "apartemen", "ipl"]),
    ("expense", "Household Needs", "Groceries / Belanja Dapur", ["groceries", "belanja dapur", "belanja bulanan", "indomaret", "alfamart", "superindo", "sembako", "beras"]),
    ("expense", "Bills & Utilities", "Internet & Wi-Fi", ["wifi", "wi-fi", "internet", "indihome", "biznet", "myrepublic", "firstmedia"]),
    ("expense", "Bills & Utilities", "Electricity / Listrik PLN", ["listrik", "pln", "token listrik", "tagihan listrik"]),
    ("expense", "Bills & Utilities", "Water / Air PDAM", ["pdam", "air pdam", "tagihan air"]),
    ("expense", "Bills & Utilities", "Phone & Mobile Data", ["pulsa", "kuota", "paket data", "telkomsel"]),
    ("expense", "Bills & Utilities", "Digital Subscriptions", ["netflix", "spotify", "youtube premium", "icloud", "langganan"]),
    # Expense: Personal & Finance
    ("expense", "Shopping", "Clothing & Fashion", ["baju", "celana", "kaos", "sepatu", "uniqlo", "belanja", "shopee", "tokopedia"]),
    ("expense", "Health & Sports", "Doctor & Hospital", ["dokter", "rumah sakit", "klinik", "bpjs kesehatan"]),
    ("expense", "Health & Sports", "Medicine & Pharmacy", ["obat", "apotek", "vitamin"]),
    ("expense", "Education", "Courses & Certification", ["kursus", "bootcamp", "buku", "kuliah", "spp", "ukt"]),
    ("expense", "Entertainment", "Cinema & Movies", ["bioskop", "nonton", "xxi", "cgv", "konser", "game", "hiburan"]),
    ("expense", "Loans", "Mortgage / KPR", ["kpr", "cicilan rumah", "angsuran rumah"]),
    ("expense", "Loans", "Personal Loan", ["paylater", "spaylater", "gopaylater", "kredivo", "pinjol", "cicilan", "kartu kredit", "utang", "hutang"]),
    ("expense", "Investment", "Mutual Funds / Reksadana", ["reksadana", "reksa dana", "bibit", "saham", "stockbit", "emas", "antam", "investasi"]),
    ("expense", "Business", "Inventory & Supplies", ["supplier", "bahan baku", "kulakan", "stok barang", "operasional bisnis"]),
    ("expense", "Other Financial Expenses", "Taxes / Pajak", ["pajak", "pph", "ppn", "asuransi", "premi"]),
]

EXPENSE_PARENT_CATEGORIES = sorted({row[1] for row in CANONICAL_CATEGORY_RULES if row[0] == "expense"} | {"Others"})

INSTITUTION_CATALOG: list[dict[str, Any]] = [
    {"id": "bca", "name": "BCA", "type": "bank", "aliases": ["bca", "bank central asia", "bank bca"]},
    {"id": "mandiri", "name": "Mandiri", "type": "bank", "aliases": ["mandiri", "bank mandiri", "livin"]},
    {"id": "bri", "name": "BRI", "type": "bank", "aliases": ["bri", "bank bri", "brimo"]},
    {"id": "bni", "name": "BNI", "type": "bank", "aliases": ["bni", "bank bni", "wondr"]},
    {"id": "bsi", "name": "BSI", "type": "bank", "aliases": ["bsi", "bank bsi", "byond"]},
    {"id": "jago", "name": "Bank Jago", "type": "bank", "aliases": ["jago", "bank jago", "kantong jago"]},
    {"id": "jenius", "name": "Jenius", "type": "bank", "aliases": ["jenius", "bank jenius"]},
    {"id": "seabank", "name": "SeaBank", "type": "bank", "aliases": ["seabank", "sea bank"]},
    {"id": "blu", "name": "blu by BCA Digital", "type": "bank", "aliases": ["blu", "blu bca"]},
    {"id": "cimb", "name": "CIMB Niaga", "type": "bank", "aliases": ["cimb", "cimb niaga", "octo"]},
    {"id": "gopay", "name": "GoPay", "type": "ewallet", "aliases": ["gopay", "go pay"]},
    {"id": "dana", "name": "DANA", "type": "ewallet", "aliases": ["dana", "dompet dana"]},
    {"id": "ovo", "name": "OVO", "type": "ewallet", "aliases": ["ovo"]},
    {"id": "shopeepay", "name": "ShopeePay", "type": "ewallet", "aliases": ["shopeepay", "shopee pay", "spay"]},
    {"id": "linkaja", "name": "LinkAja", "type": "ewallet", "aliases": ["linkaja", "link aja"]},
    {"id": "bibit", "name": "Bibit Reksadana", "type": "mutual_fund", "aliases": ["bibit", "bibit reksadana"]},
    {"id": "stockbit", "name": "Stockbit Saham", "type": "stock", "aliases": ["stockbit"]},
    {"id": "cash", "name": "Cash", "type": "cash", "aliases": ["cash", "tunai", "uang tunai", "kas"]},
]


def _tokenize(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", text.lower().strip()) if t]


def _has_phrase(tokens: list[str], phrase: str) -> bool:
    needle = _tokenize(phrase)
    if not needle or len(needle) > len(tokens):
        return False
    return any(tokens[i : i + len(needle)] == needle for i in range(len(tokens) - len(needle) + 1))


def normalize_canonical_category(raw_category: str, tx_type: str = "", context_hint: str = "") -> dict[str, str]:
    """Map raw category strings and Indonesian colloquialisms to Clarafin canonical categories."""
    norm_type = tx_type.strip().lower()
    if norm_type == "transfer" or raw_category.strip().lower() in ("transfer", "topup", "top up"):
        return {
            "canonical_category": "Transfer",
            "canonical_main_category": "Transfer",
            "type": "transfer",
        }

    for candidate in (raw_category, context_hint):
        tokens = _tokenize(candidate)
        if not tokens:
            continue
        best_score = -1
        best_rule: tuple[str, str, str, list[str]] | None = None
        for rule in CANONICAL_CATEGORY_RULES:
            r_type, main_name, sub_name, aliases = rule
            if norm_type in ("income", "expense") and r_type != norm_type:
                continue
            full_label = f"{main_name} • {sub_name}".lower()
            if candidate.strip().lower() == full_label or candidate.strip().lower() == sub_name.lower():
                return {
                    "canonical_category": f"{main_name} • {sub_name}",
                    "canonical_main_category": main_name,
                    "type": r_type,
                }
            if candidate.strip().lower() == main_name.lower():
                return {
                    "canonical_category": f"{main_name} • {sub_name}",
                    "canonical_main_category": main_name,
                    "type": r_type,
                }
            for alias in aliases:
                if _has_phrase(tokens, alias):
                    score = len(_tokenize(alias)) * 100 + (1 if r_type == "expense" else 0)
                    if score > best_score:
                        best_score = score
                        best_rule = rule
        if best_rule is not None:
            r_type, main_name, sub_name, _ = best_rule
            return {
                "canonical_category": f"{main_name} • {sub_name}",
                "canonical_main_category": main_name,
                "type": r_type,
            }

    if norm_type == "income":
        return {
            "canonical_category": "Income \u2022 Additional Income",
            "canonical_main_category": "Income",
            "type": "income",
        }
    return {
        "canonical_category": "Others \u2022 General Uncategorized",
        "canonical_main_category": "Others",
        "type": "expense",
    }


# ---------------------------------------------------------------------------
# 15 Official Packages & 6 Canonical Consultants (katalog-paket-dan-harga.md)
# ---------------------------------------------------------------------------

CLARAFIN_CATALOG_PACKAGES: list[dict[str, Any]] = [
    {"package_code": "personal_basic", "service_category": "Individu", "category_tag": "Personal Advisory \u2022 Basic", "tier": "basic", "participant_type": "solo", "package_title": "Fondasi Arus Kas & Utang", "short_desc": "Rapikan gaji bulanan, strategi lunasi PayLater/utang ringan, dan bentuk dana darurat pertama.", "online_price_idr": 199_000, "offline_price_idr": 349_000, "topics": ["cashflow", "debt_cashflow", "debt"], "tags": ["cashflow", "pinjol", "paylater", "dana_darurat"]},
    {"package_code": "personal_medium", "service_category": "Individu", "category_tag": "Personal Advisory \u2022 Medium", "tier": "medium", "participant_type": "solo", "package_title": "Optimalisasi Aset & Proteksi", "short_desc": "Alokasi investasi reksadana/SBN/saham, audit polis asuransi, serta simulasi KPR pertama.", "online_price_idr": 299_000, "offline_price_idr": 449_000, "topics": ["investment", "protection", "house_wedding", "kpr"], "tags": ["kpr", "investasi", "asuransi", "portofolio"]},
    {"package_code": "personal_premium", "service_category": "Individu", "category_tag": "Personal Advisory \u2022 Premium", "tier": "premium", "participant_type": "solo", "package_title": "Menuju Kebebasan Finansial", "short_desc": "Peta jalan FIRE/pensiun dini, passive income dividen/properti, efisiensi pajak pribadi, dan restrukturisasi utang berat.", "online_price_idr": 399_000, "offline_price_idr": 599_000, "topics": ["retirement", "wealth", "fire"], "tags": ["pensiun", "fire", "pajak_pribadi", "wealth"]},
    {"package_code": "couple_pre_marriage", "service_category": "Couple & Keluarga", "category_tag": "Couple Advisory \u2022 Pre-Marriage", "tier": "medium", "participant_type": "couple", "package_title": "Siap Menikah Tanpa Drama Finansial", "short_desc": "Buka-bukaan gaji & utang sebelum akad, budget pernikahan tanpa PayLater, dan kesepakatan rekening pasutri.", "online_price_idr": 349_000, "offline_price_idr": 529_000, "topics": ["house_wedding", "couple"], "tags": ["budget_nikah", "pranikah", "rekening_pasutri"]},
    {"package_code": "couple_marriage", "service_category": "Couple & Keluarga", "category_tag": "Couple Advisory \u2022 Marriage", "tier": "medium", "participant_type": "couple", "package_title": "Satu Visi Bangun Aset Keluarga", "short_desc": "Atur gaji 1 atau 2 pintu, keluar dari himpitan generasi sandwich, dana pendidikan anak, dan percepatan KPR.", "online_price_idr": 399_000, "offline_price_idr": 599_000, "topics": ["family", "couple"], "tags": ["sandwich", "dana_anak", "keluarga"]},
    {"package_code": "couple_premium", "service_category": "Couple & Keluarga", "category_tag": "Couple Advisory \u2022 Premium", "tier": "premium", "participant_type": "couple", "package_title": "Mapan Finansial Lintas Generasi", "short_desc": "Proteksi penghasilan pencari nafkah, dana studi luar negeri, dan penataan waris/hibah bebas konflik.", "online_price_idr": 549_000, "offline_price_idr": 799_000, "topics": ["legacy", "couple"], "tags": ["waris", "hibah", "studi_luar_negeri"]},
    {"package_code": "umkm_basic", "service_category": "UMKM & Bisnis", "category_tag": "UMKM Advisory \u2022 Basic", "tier": "basic", "participant_type": "business", "package_title": "Omzet Ramai, Untung Nyata di Rekening", "short_desc": "Pisahkan kas toko dari uang dapur, hitung HPP yang akurat, dan tetapkan gaji pemilik usaha.", "online_price_idr": 349_000, "offline_price_idr": 549_000, "topics": ["sme_basic"], "tags": ["hpp", "umkm_dasar"]},
    {"package_code": "umkm_medium", "service_category": "UMKM & Bisnis", "category_tag": "UMKM Advisory \u2022 Medium", "tier": "medium", "participant_type": "business", "package_title": "Ekspansi Cabang & Aman Pajak Bisnis", "short_desc": "Perapian pajak UMKM (PPh Final 0,5% vs PKP), pemisahan kas bisnis, dan kelayakan kredit modal kerja.", "online_price_idr": 549_000, "offline_price_idr": 799_000, "topics": ["sme", "tax"], "tags": ["pajak_umkm", "kas_bisnis", "ekspansi"]},
    {"package_code": "umkm_premium", "service_category": "UMKM & Bisnis", "category_tag": "UMKM Advisory \u2022 Premium", "tier": "premium", "participant_type": "business", "package_title": "Perpanjang Runway & Siap Pendanaan Investor", "short_desc": "Kendalikan burn rate, perbaiki unit economics CAC/LTV, dan susun proyeksi keuangan untuk investor.", "online_price_idr": 849_000, "offline_price_idr": 1_199_000, "topics": ["startup", "fundraising"], "tags": ["runway", "investor", "startup"]},
    {"package_code": "corporate_basic", "service_category": "Corporate", "category_tag": "Corporate Wellness \u2022 Basic", "tier": "basic", "participant_type": "corporate", "package_title": "Karyawan Produktif Bebas Jerat Pinjol", "short_desc": "Workshop interaktif mengelola gaji bulanan karyawan dan memutus siklus kasbon/pinjol.", "online_price_idr": 2_500_000, "offline_price_idr": 4_500_000, "topics": ["corporate_wellness"], "tags": ["hrd", "webinar_karyawan"]},
    {"package_code": "corporate_medium", "service_category": "Corporate", "category_tag": "Corporate Wellness \u2022 Medium", "tier": "medium", "participant_type": "corporate", "package_title": "Klinik Finansial Privat & Retensi Talenta", "short_desc": "Bundling 5 slot konsultasi 1-on-1 rahasia bagi karyawan untuk solusi utang, KPR, dan dana sekolah.", "online_price_idr": 1_490_000, "offline_price_idr": 2_250_000, "topics": ["corporate_clinic"], "tags": ["benefit_karyawan"]},
    {"package_code": "corporate_premium", "service_category": "Corporate", "category_tag": "Corporate Advisory \u2022 Premium", "tier": "premium", "participant_type": "corporate", "package_title": "Optimalisasi Kas Korporasi & Pajak Eksekutif", "short_desc": "Pengelolaan kas korporasi menganggur, efisiensi pajak badan, dan skema kompensasi direksi.", "online_price_idr": 1_490_000, "offline_price_idr": 2_190_000, "topics": ["corporate_treasury"], "tags": ["treasury", "pajak_badan"]},
    {"package_code": "checkup_basic", "service_category": "Tes Finansial", "category_tag": "Financial Check-Up \u2022 Basic", "tier": "basic", "participant_type": "solo", "package_title": "Bongkar Bocor Halus & Skor Keuanganmu", "short_desc": "Rapor 4 rasio keuangan utama plus resep perbaikan arus kas 30 hari.", "online_price_idr": 149_000, "offline_price_idr": 279_000, "topics": ["checkup"], "tags": ["bocor_halus", "checkup"]},
    {"package_code": "checkup_medium", "service_category": "Tes Finansial", "category_tag": "Financial Check-Up \u2022 Medium", "tier": "medium", "participant_type": "solo", "package_title": "Bedah Tuntas Portofolio & Polis Asuransi", "short_desc": "Audit menyeluruh polis asuransi dan evaluasi kinerja portofolio investasi.", "online_price_idr": 279_000, "offline_price_idr": 429_000, "topics": ["portfolio_audit"], "tags": ["audit_asuransi", "audit_portofolio"]},
    {"package_code": "checkup_premium", "service_category": "Tes Finansial", "category_tag": "Financial Check-Up \u2022 Premium", "tier": "premium", "participant_type": "solo", "package_title": "Peta Jalan Kekayaan & Pensiun Dini (360\u00b0)", "short_desc": "Dokumen blueprint proyeksi kekayaan bersih 10 tahun dan angka pasti pensiun dini.", "online_price_idr": 499_000, "offline_price_idr": 699_000, "topics": ["blueprint_360"], "tags": ["pensiun_dini", "blueprint"]},
]

CLARAFIN_CONSULTANTS: list[dict[str, Any]] = [
    {
        "consultant_id": "c3",
        "display_name": "Rian Pratama, S.Ak., QWP\u00ae, AWP\u00ae",
        "title_headline": "Associate Planner Spesialis Cashflow, Gaji & Utang Ringan",
        "certifications": ["QWP\u00ae", "AWP\u00ae"],
        "tier": "Basic",
        "tier_rank": 1,
        "city": "Surabaya",
        "rating": 4.8,
        "total_sessions_completed": 195,
        "next_available_slot_label": "Besok, 19:00 WIB",
        "packages": ["personal_basic", "umkm_basic", "checkup_basic"],
        "tags": ["cashflow", "pinjol", "paylater", "dana_darurat", "bocor_halus", "checkup", "umkm_dasar"],
        "online_price_idr": 199_000,
    },
    {
        "consultant_id": "c1",
        "display_name": "Chrysan Gomargana, S.E., CFP\u00ae",
        "title_headline": "Senior Planner Keuangan Individu, Pasangan Pranikah & KPR",
        "certifications": ["CFP\u00ae"],
        "tier": "Medium",
        "tier_rank": 2,
        "city": "Jakarta Selatan",
        "rating": 4.9,
        "total_sessions_completed": 388,
        "next_available_slot_label": "Besok, 10:00 WIB",
        "packages": ["personal_medium", "couple_pre_marriage", "couple_marriage", "checkup_medium"],
        "tags": ["budget_nikah", "pranikah", "rekening_pasutri", "kpr", "investasi", "asuransi", "audit_asuransi", "dana_anak"],
        "online_price_idr": 299_000,
    },
    {
        "consultant_id": "c6",
        "display_name": "Budi Santoso, S.E., Ak., CPA, CFP\u00ae",
        "title_headline": "Akuntan & Senior Planner UMKM, Pajak Usaha & Pemisahan Kas",
        "certifications": ["CPA", "CFP\u00ae", "Brevet AB"],
        "tier": "Medium",
        "tier_rank": 2,
        "city": "Yogyakarta",
        "rating": 4.85,
        "total_sessions_completed": 346,
        "next_available_slot_label": "Lusa, 14:00 WIB",
        "packages": ["umkm_basic", "umkm_medium", "personal_medium", "corporate_basic", "corporate_medium"],
        "tags": ["pajak_umkm", "kas_bisnis", "ekspansi", "hpp", "kpr", "umkm_dasar"],
        "online_price_idr": 299_000,
    },
    {
        "consultant_id": "c2",
        "display_name": "Nurhuzaifah Amini, M.M., CFP\u00ae, BKP",
        "title_headline": "Principal Planner & Konsultan Pajak (Restrukturisasi Utang, KPR & UMKM)",
        "certifications": ["CFP\u00ae", "BKP"],
        "tier": "Premium",
        "tier_rank": 3,
        "city": "Tangerang Selatan",
        "rating": 4.95,
        "total_sessions_completed": 524,
        "next_available_slot_label": "Besok, 16:00 WIB",
        "packages": ["personal_premium", "personal_medium", "umkm_medium", "umkm_premium", "checkup_premium"],
        "tags": ["pinjol", "paylater", "kpr", "pajak_umkm", "kas_bisnis", "pajak_pribadi", "cashflow"],
        "online_price_idr": 399_000,
    },
    {
        "consultant_id": "c5",
        "display_name": "Nadia Kusuma, S.Psi., CFP\u00ae, AEPP\u00ae",
        "title_headline": "Principal Family & Couple Financial Advisor (Pranikah, Sandwich & Waris)",
        "certifications": ["CFP\u00ae", "AEPP\u00ae"],
        "tier": "Premium",
        "tier_rank": 3,
        "city": "Bandung",
        "rating": 4.92,
        "total_sessions_completed": 612,
        "next_available_slot_label": "Besok, 20:00 WIB",
        "packages": ["couple_pre_marriage", "couple_marriage", "couple_premium", "personal_premium", "checkup_medium"],
        "tags": ["budget_nikah", "pranikah", "rekening_pasutri", "sandwich", "dana_anak", "waris", "hibah"],
        "online_price_idr": 349_000,
    },
    {
        "consultant_id": "c4",
        "display_name": "Dr. Hendra Wijaya, MBA, CFA\u00ae, CFP\u00ae",
        "title_headline": "Principal Wealth, FIRE, Portofolio Saham & Startup Runway Advisor",
        "certifications": ["CFA\u00ae", "CFP\u00ae"],
        "tier": "Premium",
        "tier_rank": 3,
        "city": "Jakarta Pusat",
        "rating": 4.96,
        "total_sessions_completed": 855,
        "next_available_slot_label": "Lusa, 10:00 WIB",
        "packages": ["personal_premium", "umkm_premium", "corporate_premium", "checkup_premium"],
        "tags": ["pensiun", "fire", "pensiun_dini", "portofolio", "investasi", "runway", "startup", "treasury"],
        "online_price_idr": 399_000,
    },
]


# ---------------------------------------------------------------------------
# Demo Financial Portfolio (In-Memory / st.session_state Ledger)
# ---------------------------------------------------------------------------

def create_default_clarafin_db(reference_date: date | None = None) -> dict[str, Any]:
    """Build a realistic Indonesian personal finance demo ledger for Clarafin AI."""
    ref = reference_date or datetime.now(WIB_TZ).date()
    curr_ym = ref.strftime("%Y-%m")
    prev_month_last_day = ref.replace(day=1) - timedelta(days=1)
    prev_ym = prev_month_last_day.strftime("%Y-%m")

    wallets = [
        {"id": "w_bca", "name": "BCA", "type": "bank", "institution_code": "bca", "balance_idr": 8_500_000},
        {"id": "w_gopay", "name": "GoPay", "type": "ewallet", "institution_code": "gopay", "balance_idr": 650_000},
        {"id": "w_cash", "name": "Cash", "type": "cash", "institution_code": "cash", "balance_idr": 350_000},
    ]

    transactions = [
        # Bulan lalu (prev_ym) — mendukung demo Money Flow & Spending Breakdown Kopi
        {"id": "tx_p1", "title": "Gaji Bulanan", "merchant": "PT Karya Digital", "amount_idr": 10_230_000, "type": "income", "canonical_category": "Income \u2022 Salary", "canonical_main_category": "Income", "wallet_id": "w_bca", "wallet_name": "BCA", "occurred_date": f"{prev_ym}-01"},
        {"id": "tx_p2", "title": "Bunga Tabungan", "merchant": "BCA", "amount_idr": 90_000, "type": "income", "canonical_category": "Investment \u2022 Bank Interest", "canonical_main_category": "Investment", "wallet_id": "w_bca", "wallet_name": "BCA", "occurred_date": f"{prev_ym}-28"},
        {"id": "tx_p3", "title": "Sewa Kos Bulanan", "merchant": "Kos Melati", "amount_idr": 2_450_000, "type": "expense", "canonical_category": "Household Needs \u2022 Rent / Sewa", "canonical_main_category": "Household Needs", "wallet_id": "w_bca", "wallet_name": "BCA", "occurred_date": f"{prev_ym}-03"},
        {"id": "tx_p4", "title": "Belanja Dapur Indomaret", "merchant": "Indomaret", "amount_idr": 675_000, "type": "expense", "canonical_category": "Household Needs \u2022 Groceries / Belanja Dapur", "canonical_main_category": "Household Needs", "wallet_id": "w_bca", "wallet_name": "BCA", "occurred_date": f"{prev_ym}-07"},
        {"id": "tx_p5", "title": "Kopi Kenangan Mantan", "merchant": "Kopi Kenangan", "amount_idr": 195_000, "type": "expense", "canonical_category": "Food & Beverage \u2022 Coffee Shop", "canonical_main_category": "Food & Beverage", "wallet_id": "w_gopay", "wallet_name": "GoPay", "occurred_date": f"{prev_ym}-10"},
        {"id": "tx_p6", "title": "Fore Coffee Latte", "merchant": "Fore Coffee", "amount_idr": 84_000, "type": "expense", "canonical_category": "Food & Beverage \u2022 Coffee Shop", "canonical_main_category": "Food & Beverage", "wallet_id": "w_bca", "wallet_name": "BCA", "occurred_date": f"{prev_ym}-14"},
        {"id": "tx_p7", "title": "Starbucks Meeting", "merchant": "Starbucks", "amount_idr": 78_000, "type": "expense", "canonical_category": "Food & Beverage \u2022 Coffee Shop", "canonical_main_category": "Food & Beverage", "wallet_id": "w_bca", "wallet_name": "BCA", "occurred_date": f"{prev_ym}-18"},
        {"id": "tx_p8", "title": "Kopi Tuku Susu Tetangga", "merchant": "Kopi Tuku", "amount_idr": 55_000, "type": "expense", "canonical_category": "Food & Beverage \u2022 Coffee Shop", "canonical_main_category": "Food & Beverage", "wallet_id": "w_gopay", "wallet_name": "GoPay", "occurred_date": f"{prev_ym}-22"},
        {"id": "tx_p9", "title": "Makan Siang & GoFood", "merchant": "GoFood", "amount_idr": 837_000, "type": "expense", "canonical_category": "Food & Beverage \u2022 Food delivery", "canonical_main_category": "Food & Beverage", "wallet_id": "w_gopay", "wallet_name": "GoPay", "occurred_date": f"{prev_ym}-15"},
        {"id": "tx_p10", "title": "GoRide & KRL Harian", "merchant": "Gojek", "amount_idr": 468_000, "type": "expense", "canonical_category": "Transportation \u2022 Ride Hailing / Taxi", "canonical_main_category": "Transportation", "wallet_id": "w_gopay", "wallet_name": "GoPay", "occurred_date": f"{prev_ym}-20"},
        {"id": "tx_p11", "title": "Listrik PLN & Wi-Fi", "merchant": "PLN & IndiHome", "amount_idr": 1_100_000, "type": "expense", "canonical_category": "Bills & Utilities \u2022 Internet & Wi-Fi", "canonical_main_category": "Bills & Utilities", "wallet_id": "w_bca", "wallet_name": "BCA", "occurred_date": f"{prev_ym}-21"},
        # Bulan berjalan (curr_ym)
        {"id": "tx_c1", "title": "Gaji Bulan Ini", "merchant": "PT Karya Digital", "amount_idr": 9_500_000, "type": "income", "canonical_category": "Income \u2022 Salary", "canonical_main_category": "Income", "wallet_id": "w_bca", "wallet_name": "BCA", "occurred_date": f"{curr_ym}-01"},
        {"id": "tx_c2", "title": "Sewa Kos Bulanan", "merchant": "Kos Melati", "amount_idr": 2_450_000, "type": "expense", "canonical_category": "Household Needs \u2022 Rent / Sewa", "canonical_main_category": "Household Needs", "wallet_id": "w_bca", "wallet_name": "BCA", "occurred_date": f"{curr_ym}-03"},
        {"id": "tx_c3", "title": "Cicilan SPayLater", "merchant": "ShopeePayLater", "amount_idr": 1_250_000, "type": "expense", "canonical_category": "Loans \u2022 Personal Loan", "canonical_main_category": "Loans", "wallet_id": "w_bca", "wallet_name": "BCA", "occurred_date": f"{curr_ym}-05"},
        {"id": "tx_c4", "title": "Makan Siang & Kopi", "merchant": "Warteg & Kopi Kenangan", "amount_idr": 1_420_000, "type": "expense", "canonical_category": "Food & Beverage \u2022 Restaurant", "canonical_main_category": "Food & Beverage", "wallet_id": "w_gopay", "wallet_name": "GoPay", "occurred_date": f"{curr_ym}-10"},
        {"id": "tx_c5", "title": "Kopi Tuku Sore", "merchant": "Kopi Tuku", "amount_idr": 64_000, "type": "expense", "canonical_category": "Food & Beverage \u2022 Coffee Shop", "canonical_main_category": "Food & Beverage", "wallet_id": "w_gopay", "wallet_name": "GoPay", "occurred_date": f"{curr_ym}-12"},
        {"id": "tx_c6", "title": "GoRide & Bensin", "merchant": "Gojek & Pertamina", "amount_idr": 410_000, "type": "expense", "canonical_category": "Transportation \u2022 Ride Hailing / Taxi", "canonical_main_category": "Transportation", "wallet_id": "w_gopay", "wallet_name": "GoPay", "occurred_date": f"{curr_ym}-14"},
        {"id": "tx_c7", "title": "Belanja Fashion Shopee", "merchant": "Shopee", "amount_idr": 520_000, "type": "expense", "canonical_category": "Shopping \u2022 Clothing & Fashion", "canonical_main_category": "Shopping", "wallet_id": "w_bca", "wallet_name": "BCA", "occurred_date": f"{curr_ym}-16"},
    ]

    budgets = [
        {"category": "Food & Beverage", "month_year": curr_ym, "limit_amount_idr": 1_500_000},
        {"category": "Transportation", "month_year": curr_ym, "limit_amount_idr": 600_000},
        {"category": "Shopping", "month_year": curr_ym, "limit_amount_idr": 800_000},
    ]

    goals = [
        {
            "id": "goal_1",
            "title": "Dana Darurat 6 Bulan",
            "target_amount_idr": 15_000_000,
            "saved_amount_idr": 4_500_000,
            "remaining_amount_idr": 10_500_000,
            "months_remaining": 7,
            "monthly_saving_estimate_idr": 1_500_000,
            "priority": "urgent",
            "target_date": (ref + timedelta(days=210)).strftime("%Y-%m-%d"),
        }
    ]

    bills = [
        {
            "id": "bill_1",
            "title": "Cicilan SPayLater",
            "canonical_category": "Loans \u2022 Personal Loan",
            "canonical_main_category": "Loans",
            "amount_idr": 1_250_000,
            "due_day": 5,
            "next_due_date": _compute_next_due_date(ref, 5, "monthly"),
            "frequency": "monthly",
            "auto_pay": False,
        },
        {
            "id": "bill_2",
            "title": "Listrik PLN Pascabayar",
            "canonical_category": "Bills & Utilities \u2022 Electricity / Listrik PLN",
            "canonical_main_category": "Bills & Utilities",
            "amount_idr": 420_000,
            "due_day": 20,
            "next_due_date": _compute_next_due_date(ref, 20, "monthly"),
            "frequency": "monthly",
            "auto_pay": False,
        },
    ]

    return {
        "wallets": wallets,
        "transactions": transactions,
        "budgets": budgets,
        "goals": goals,
        "bills": bills,
    }


def _compute_next_due_date(today: date, due_day: int, frequency: str = "monthly") -> str:
    safe_day = max(1, min(28, int(due_day)))
    if frequency == "weekly":
        return (today + timedelta(days=7)).strftime("%Y-%m-%d")
    if frequency == "yearly":
        try:
            cand = today.replace(month=today.month, day=safe_day)
        except ValueError:
            cand = today.replace(day=28)
        if cand <= today:
            cand = cand.replace(year=today.year + 1)
        return cand.strftime("%Y-%m-%d")
    # monthly
    cand = today.replace(day=safe_day)
    if cand < today:
        next_month_start = (today.replace(day=28) + timedelta(days=4)).replace(day=1)
        cand = next_month_start.replace(day=safe_day)
    return cand.strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Deterministic Financial, Action, & Matching Tool Engines
# ---------------------------------------------------------------------------

def tool_get_user_wallets(db: dict[str, Any]) -> dict[str, Any]:
    """Return active wallets and exact total IDR balance from db."""
    wallets = db.get("wallets", [])
    total = sum(int(w["balance_idr"]) for w in wallets)
    enriched = []
    for w in wallets:
        bal = int(w["balance_idr"])
        share = round((bal * 100.0) / total, 1) if total > 0 and bal > 0 else 0.0
        enriched.append({**w, "share_pct": share})
    return {"wallets": enriched, "total_balance_idr": total, "wallet_count": len(enriched)}


def _resolve_period_bounds(period: str, today: date) -> tuple[str, str, date, date]:
    p = (period or "this_month").strip().lower()
    if p == "this_month":
        start = today.replace(day=1)
        end = (today.replace(day=28) + timedelta(days=4)).replace(day=1)
        return "this_month", start.strftime("%B %Y"), start, end
    if p == "last_month":
        end = today.replace(day=1)
        start = (end - timedelta(days=1)).replace(day=1)
        return "last_month", start.strftime("%B %Y"), start, end
    if p == "last_30_days":
        start = today - timedelta(days=29)
        end = today + timedelta(days=1)
        return "last_30_days", f"{start:%Y-%m-%d} s/d {today:%Y-%m-%d}", start, end
    if p == "last_90_days":
        start = today - timedelta(days=89)
        end = today + timedelta(days=1)
        return "last_90_days", f"{start:%Y-%m-%d} s/d {today:%Y-%m-%d}", start, end
    if re.match(r"^\d{4}-\d{2}$", p):
        year, month = map(int, p.split("-"))
        start = date(year, month, 1)
        end = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
        return p, start.strftime("%B %Y"), start, end
    start = today.replace(day=1)
    end = (today.replace(day=28) + timedelta(days=4)).replace(day=1)
    return "this_month", start.strftime("%B %Y"), start, end


_KEYWORD_SYNONYMS: dict[str, tuple[str, ...]] = {
    "kopi": ("kopi", "coffee", "espresso", "latte", "starbucks", "kenangan", "fore", "tuku"),
    "coffee": ("kopi", "coffee", "espresso", "latte", "starbucks", "kenangan", "fore", "tuku"),
    "ojol": ("ojol", "ojek", "gojek", "goride", "gocar", "grab", "maxim"),
    "makan": ("makan", "restaurant", "food", "warteg", "gofood", "grabfood"),
    "listrik": ("listrik", "pln", "electricity"),
    "wifi": ("wifi", "wi-fi", "internet", "indihome", "biznet"),
    "kos": ("kos", "kost", "rent", "sewa"),
}


def _matches_keyword(haystack: str, keyword: str) -> bool:
    terms = _KEYWORD_SYNONYMS.get(keyword, (keyword,))
    return any(term in haystack for term in terms)


def tool_get_cashflow_summary(
    db: dict[str, Any],
    period: str = "this_month",
    group_by: str = "category",
    keyword_filter: str = "",
    today: date | None = None,
) -> dict[str, Any]:
    """Compute exact cashflow aggregations (category, merchant, wallet, or income_to_expense_flow)."""
    ref = today or datetime.now(WIB_TZ).date()
    norm_period, label, start_dt, end_dt = _resolve_period_bounds(period, ref)
    norm_group = (group_by or "category").strip().lower()
    kw = (keyword_filter or "").strip().lower()

    matched_txs: list[dict[str, Any]] = []
    for tx in db.get("transactions", []):
        tx_date = date.fromisoformat(tx["occurred_date"])
        if not (start_dt <= tx_date < end_dt):
            continue
        if kw:
            haystack = f"{tx.get('title', '')} {tx.get('merchant', '')} {tx.get('canonical_category', '')}".lower()
            if not _matches_keyword(haystack, kw):
                continue
        matched_txs.append(tx)

    total_income = sum(int(t["amount_idr"]) for t in matched_txs if t["type"] == "income")
    total_expense = sum(int(t["amount_idr"]) for t in matched_txs if t["type"] == "expense")
    total_transfer = sum(int(t["amount_idr"]) for t in matched_txs if t["type"] == "transfer")

    cat_map: dict[tuple[str, str], dict[str, Any]] = {}
    merchant_map: dict[str, dict[str, Any]] = {}
    wallet_map: dict[str, dict[str, Any]] = {}
    wallets_used: set[str] = set()
    cats_used: set[str] = set()

    for tx in matched_txs:
        amt = int(tx["amount_idr"])
        tx_type = tx["type"]
        cat = tx["canonical_category"]
        w_name = tx["wallet_name"]
        merchant = tx.get("merchant") or tx["title"]

        wallets_used.add(w_name)
        cats_used.add(cat)

        ck = (tx_type, cat)
        if ck not in cat_map:
            cat_map[ck] = {"tx_type": tx_type, "category": cat, "tx_count": 0, "total_amount": 0}
        cat_map[ck]["tx_count"] += 1
        cat_map[ck]["total_amount"] += amt

        if tx_type == "expense":
            if merchant not in merchant_map:
                merchant_map[merchant] = {"merchant": merchant, "tx_count": 0, "total_amount": 0, "wallet_names": set(), "categories": set()}
            merchant_map[merchant]["tx_count"] += 1
            merchant_map[merchant]["total_amount"] += amt
            merchant_map[merchant]["wallet_names"].add(w_name)
            merchant_map[merchant]["categories"].add(cat)

        if w_name not in wallet_map:
            wallet_map[w_name] = {"wallet_name": w_name, "income_idr": 0, "expense_idr": 0, "transfer_idr": 0, "tx_count": 0}
        wallet_map[w_name]["tx_count"] += 1
        if tx_type == "income":
            wallet_map[w_name]["income_idr"] += amt
        elif tx_type == "expense":
            wallet_map[w_name]["expense_idr"] += amt
        else:
            wallet_map[w_name]["transfer_idr"] += amt

    income_sources = []
    expense_categories = []
    for row in sorted(cat_map.values(), key=lambda r: r["total_amount"], reverse=True):
        if row["tx_type"] == "income":
            share = round((row["total_amount"] * 100.0) / total_income, 1) if total_income > 0 else 0.0
            income_sources.append({"category": row["category"], "amount": row["total_amount"], "share_pct": share, "tx_count": row["tx_count"]})
        elif row["tx_type"] == "expense":
            share = round((row["total_amount"] * 100.0) / total_expense, 1) if total_expense > 0 else 0.0
            expense_categories.append({"category": row["category"], "amount": row["total_amount"], "share_pct": share, "tx_count": row["tx_count"]})

    merchant_rows = [
        {
            "merchant": r["merchant"],
            "tx_count": r["tx_count"],
            "total_amount": r["total_amount"],
            "wallet_names": sorted(r["wallet_names"]),
            "categories": sorted(r["categories"]),
        }
        for r in sorted(merchant_map.values(), key=lambda x: x["total_amount"], reverse=True)
    ]

    return {
        "period": norm_period,
        "period_label": label,
        "group_by": norm_group,
        "keyword_filter": kw,
        "total_income_idr": total_income,
        "total_expense_idr": total_expense,
        "total_transfer_idr": total_transfer,
        "net_cashflow_idr": total_income - total_expense,
        "transaction_count": len(matched_txs),
        "total_amount_idr": total_expense if kw or norm_group == "merchant" else total_expense,
        "income_sources": income_sources,
        "expense_categories": expense_categories,
        "rows": merchant_rows,
        "wallet_rows": list(wallet_map.values()),
        "source_wallets": sorted(wallets_used),
        "categories_used": sorted(cats_used),
    }


def tool_get_budget_and_bills_status(db: dict[str, Any], today: date | None = None) -> dict[str, Any]:
    """Return current month budgets with actual spend, active goals, and upcoming bills."""
    ref = today or datetime.now(WIB_TZ).date()
    curr_ym = ref.strftime("%Y-%m")
    summary = tool_get_cashflow_summary(db, period=curr_ym, group_by="category", today=ref)

    budgets_out = []
    for b in db.get("budgets", []):
        if b.get("month_year") != curr_ym:
            continue
        spent = sum(
            c["amount"]
            for c in summary["expense_categories"]
            if c["category"].split(" \u2022 ")[0].lower() == b["category"].lower()
        )
        limit_amt = int(b["limit_amount_idr"])
        usage_pct = round((spent * 100.0) / limit_amt, 1) if limit_amt > 0 else 0.0
        budgets_out.append({
            **b,
            "spent_amount_idr": spent,
            "remaining_amount_idr": limit_amt - spent,
            "usage_pct": usage_pct,
            "is_over_budget": spent > limit_amt,
        })

    return {
        "month_year": curr_ym,
        "budgets": budgets_out,
        "goals": list(db.get("goals", [])),
        "upcoming_bills": list(db.get("bills", [])),
    }


def _match_wallet_by_hint(hint: str, wallets: list[dict[str, Any]]) -> dict[str, Any] | None:
    clean = hint.strip().lower()
    if not clean:
        return None
    for w in wallets:
        if w["name"].strip().lower() == clean or (w.get("institution_code") or "").lower() == clean:
            return w
    for w in wallets:
        if clean in w["name"].strip().lower() or w["name"].strip().lower() in clean:
            return w
    for inst in INSTITUTION_CATALOG:
        if clean == inst["id"] or clean == inst["name"].lower() or clean in inst["aliases"]:
            for w in wallets:
                if (w.get("institution_code") or "").lower() == inst["id"] or inst["name"].lower() in w["name"].lower():
                    return w
    return None


def _build_missing_wallet_draft(wallet_hint: str, existing_wallets: list[dict[str, Any]], pending_items: list[dict[str, Any]]) -> dict[str, Any]:
    clean = wallet_hint.strip().lower()
    matched_inst = None
    for inst in INSTITUTION_CATALOG:
        if clean == inst["id"] or clean == inst["name"].lower() or any(a in clean or clean in a for a in inst["aliases"]):
            matched_inst = inst
            break
    if matched_inst is None:
        slug = re.sub(r"[^a-z0-9]+", "_", clean).strip("_") or "custom"
        matched_inst = {"id": slug, "name": wallet_hint.strip().title() or "Dompet Baru", "type": "bank"}

    return {
        "institution_id": matched_inst["id"],
        "institution_name": matched_inst["name"],
        "institution_type": matched_inst["type"],
        "missing_wallet_hint": wallet_hint.strip(),
        "existing_wallets": [
            {"id": w["id"], "name": w["name"], "type": w["type"], "balance_idr": int(w["balance_idr"])}
            for w in existing_wallets
        ],
        "pending_items": pending_items,
    }


def tool_check_and_prepare_transaction(
    db: dict[str, Any],
    items: list[dict[str, Any]],
    default_wallet_hint: str = "",
) -> dict[str, Any]:
    """Validate wallets against active ledger first; withhold transaction_draft if wallet missing."""
    if not items:
        raise ValueError("Minimal 1 item transaksi harus disertakan")

    wallets = db.get("wallets", [])
    today_str = datetime.now(WIB_TZ).date().isoformat()
    pending_items: list[dict[str, Any]] = []
    draft_items: list[dict[str, Any]] = []
    missing_hint: str | None = None

    for item in items:
        title = str(item.get("title", "")).strip() or "Transaksi"
        amount = parse_indonesian_amount(item.get("amount_idr", 0))
        if amount <= 0:
            raise ValueError(f"Nominal untuk '{title}' harus lebih dari 0")

        raw_type = str(item.get("type", "")).strip().lower()
        raw_cat = str(item.get("raw_category") or item.get("category") or "").strip()
        cat_res = normalize_canonical_category(raw_cat, raw_type, title)
        tx_type = raw_type if raw_type in ("income", "expense", "transfer") else cat_res["type"]

        wallet_hint = str(item.get("wallet_hint") or default_wallet_hint or "").strip()
        target_hint = str(item.get("target_wallet_hint") or "").strip()

        pending_entry = {
            "title": title,
            "merchant": str(item.get("merchant") or title).strip(),
            "amount_idr": amount,
            "type": tx_type,
            "canonical_category": cat_res["canonical_category"],
            "canonical_main_category": cat_res["canonical_main_category"],
            "requested_wallet_hint": wallet_hint,
            "requested_target_wallet_hint": target_hint,
            "occurred_date": today_str,
        }
        pending_items.append(pending_entry)

        if wallet_hint:
            src_wallet = _match_wallet_by_hint(wallet_hint, wallets)
            if src_wallet is None:
                missing_hint = missing_hint or wallet_hint
                continue
        elif wallets:
            src_wallet = wallets[0]
        else:
            missing_hint = missing_hint or "cash"
            continue

        dst_wallet = None
        if tx_type == "transfer":
            if not target_hint:
                raise ValueError("Transaksi transfer membutuhkan dompet tujuan")
            dst_wallet = _match_wallet_by_hint(target_hint, wallets)
            if dst_wallet is None:
                missing_hint = missing_hint or target_hint
                continue
            if dst_wallet["id"] == src_wallet["id"]:
                raise ValueError("Dompet tujuan transfer harus berbeda dari dompet asal")

        draft_items.append({
            "title": title,
            "merchant": pending_entry["merchant"],
            "amount_idr": amount,
            "type": tx_type,
            "canonical_category": cat_res["canonical_category"],
            "canonical_main_category": cat_res["canonical_main_category"],
            "wallet_id": src_wallet["id"],
            "wallet_name": src_wallet["name"],
            "target_wallet_id": dst_wallet["id"] if dst_wallet else None,
            "target_wallet_name": dst_wallet["name"] if dst_wallet else None,
            "occurred_date": today_str,
        })

    if missing_hint is not None:
        return {
            "status": "missing_wallet",
            "transaction_draft": None,
            "wallet_creation_draft": _build_missing_wallet_draft(missing_hint, wallets, pending_items),
            "pending_items": pending_items,
        }

    return {
        "status": "ready",
        "transaction_draft": {
            "items": draft_items,
            "total_amount_idr": sum(it["amount_idr"] for it in draft_items),
            "item_count": len(draft_items),
        },
        "wallet_creation_draft": None,
    }


def confirm_create_wallet_and_unlock_tx(
    db: dict[str, Any],
    wallet_draft: dict[str, Any],
    initial_balance_idr: int = 0,
) -> dict[str, Any]:
    """Create missing wallet in db and unlock pending_items into a ready TransactionDraft."""
    inst_id = wallet_draft["institution_id"]
    new_wallet = {
        "id": f"w_{inst_id}_{uuid.uuid4().hex[:6]}",
        "name": wallet_draft["institution_name"],
        "type": wallet_draft["institution_type"],
        "institution_code": inst_id,
        "balance_idr": max(0, int(initial_balance_idr)),
    }
    db["wallets"].append(new_wallet)
    return rebind_pending_tx_to_wallet(db, wallet_draft.get("pending_items", []), new_wallet["id"])


def rebind_pending_tx_to_wallet(
    db: dict[str, Any],
    pending_items: list[dict[str, Any]],
    wallet_id: str,
) -> dict[str, Any]:
    """Bind pending items to an existing wallet without spending AI quota."""
    wallet = next((w for w in db["wallets"] if w["id"] == wallet_id), None)
    if wallet is None:
        raise ValueError(f"Dompet dengan ID {wallet_id} tidak ditemukan")

    rebound_inputs = [
        {
            "title": it["title"],
            "merchant": it.get("merchant", it["title"]),
            "amount_idr": it["amount_idr"],
            "type": it["type"],
            "raw_category": it["canonical_category"],
            "wallet_hint": wallet["name"],
            "target_wallet_hint": it.get("requested_target_wallet_hint", ""),
        }
        for it in pending_items
    ]
    return tool_check_and_prepare_transaction(db, rebound_inputs, default_wallet_hint=wallet["name"])


def confirm_transaction_draft(db: dict[str, Any], tx_draft: dict[str, Any]) -> list[dict[str, Any]]:
    """Persist confirmed transaction items and mutate wallet balances."""
    saved: list[dict[str, Any]] = []
    for item in tx_draft.get("items", []):
        src = next(w for w in db["wallets"] if w["id"] == item["wallet_id"])
        amt = int(item["amount_idr"])
        if item["type"] == "income":
            src["balance_idr"] += amt
        elif item["type"] == "expense":
            src["balance_idr"] -= amt
        elif item["type"] == "transfer":
            src["balance_idr"] -= amt
            dst = next(w for w in db["wallets"] if w["id"] == item["target_wallet_id"])
            dst["balance_idr"] += amt

        tx_record = {
            "id": f"tx_{uuid.uuid4().hex[:8]}",
            "title": item["title"],
            "merchant": item.get("merchant", item["title"]),
            "amount_idr": amt,
            "type": item["type"],
            "canonical_category": item["canonical_category"],
            "canonical_main_category": item["canonical_main_category"],
            "wallet_id": item["wallet_id"],
            "wallet_name": item["wallet_name"],
            "occurred_date": item.get("occurred_date") or datetime.now(WIB_TZ).date().isoformat(),
        }
        db["transactions"].append(tx_record)
        saved.append(tx_record)
    return saved


def tool_propose_goal_draft(
    db: dict[str, Any],
    title: str,
    target_amount_idr: int | str,
    months: int = 6,
    priority: str = "needs",
    saved_amount_idr: int | str = 0,
) -> dict[str, Any]:
    """Prepare a deterministic savings goal draft with monthly saving estimate."""
    target_val = parse_indonesian_amount(target_amount_idr)
    saved_val = parse_indonesian_amount(saved_amount_idr) if saved_amount_idr else 0
    months_rem = max(1, int(months))
    remaining = max(0, target_val - saved_val)
    monthly = (remaining + months_rem - 1) // months_rem if remaining > 0 else 0
    norm_prio = priority.strip().lower() if priority.strip().lower() in ("urgent", "needs", "wants") else "needs"
    target_date = (datetime.now(WIB_TZ).date() + timedelta(days=30 * months_rem)).strftime("%Y-%m-%d")
    return {
        "title": title.strip() or "Target Keuangan",
        "target_amount_idr": target_val,
        "saved_amount_idr": saved_val,
        "remaining_amount_idr": remaining,
        "months_remaining": months_rem,
        "monthly_saving_estimate_idr": monthly,
        "priority": norm_prio,
        "target_date": target_date,
    }


def confirm_goal_draft(db: dict[str, Any], goal_draft: dict[str, Any]) -> dict[str, Any]:
    goal = {"id": f"goal_{uuid.uuid4().hex[:6]}", **goal_draft}
    db["goals"].append(goal)
    return goal


def tool_propose_budget_draft(
    db: dict[str, Any],
    category: str,
    limit_amount_idr: int | str,
    today: date | None = None,
) -> dict[str, Any]:
    """Prepare a monthly parent-category budget draft compared against current spend."""
    ref = today or datetime.now(WIB_TZ).date()
    curr_ym = ref.strftime("%Y-%m")
    cat_res = normalize_canonical_category(category, "expense", category)
    main_cat = cat_res["canonical_main_category"]
    limit_val = parse_indonesian_amount(limit_amount_idr)

    summary = tool_get_cashflow_summary(db, period=curr_ym, group_by="category", today=ref)
    curr_spend = sum(
        c["amount"] for c in summary["expense_categories"] if c["category"].split(" \u2022 ")[0].lower() == main_cat.lower()
    )
    existing = next((b for b in db.get("budgets", []) if b["category"].lower() == main_cat.lower() and b["month_year"] == curr_ym), None)
    return {
        "category": main_cat,
        "month_year": curr_ym,
        "limit_amount_idr": limit_val,
        "current_month_spend_idr": curr_spend,
        "existing_limit_idr": existing["limit_amount_idr"] if existing else None,
        "is_update": existing is not None,
    }


def confirm_budget_draft(db: dict[str, Any], budget_draft: dict[str, Any]) -> dict[str, Any]:
    for b in db["budgets"]:
        if b["category"].lower() == budget_draft["category"].lower() and b["month_year"] == budget_draft["month_year"]:
            b["limit_amount_idr"] = budget_draft["limit_amount_idr"]
            return b
    new_b = {
        "category": budget_draft["category"],
        "month_year": budget_draft["month_year"],
        "limit_amount_idr": budget_draft["limit_amount_idr"],
    }
    db["budgets"].append(new_b)
    return new_b


def tool_propose_bill_draft(
    title: str,
    amount_idr: int | str,
    due_day: int,
    category: str = "",
    frequency: str = "monthly",
    auto_pay: bool = False,
    today: date | None = None,
) -> dict[str, Any]:
    """Prepare a recurring bill reminder draft with computed WIB next due date."""
    ref = today or datetime.now(WIB_TZ).date()
    amt = parse_indonesian_amount(amount_idr)
    cat_res = normalize_canonical_category(category or title, "expense", title)
    freq = frequency.strip().lower() if frequency.strip().lower() in ("weekly", "monthly", "yearly") else "monthly"
    safe_day = max(1, min(31, int(due_day)))
    return {
        "title": title.strip() or "Tagihan Rutin",
        "canonical_category": cat_res["canonical_category"],
        "canonical_main_category": cat_res["canonical_main_category"],
        "amount_idr": amt,
        "due_day": safe_day,
        "next_due_date": _compute_next_due_date(ref, safe_day, freq),
        "frequency": freq,
        "auto_pay": bool(auto_pay),
    }


def confirm_bill_draft(db: dict[str, Any], bill_draft: dict[str, Any]) -> dict[str, Any]:
    bill = {"id": f"bill_{uuid.uuid4().hex[:6]}", **bill_draft}
    db["bills"].append(bill)
    return bill


def tool_match_experts_and_package(
    target: str = "personal",
    main_topic: str = "cashflow",
    budget_tier: str = "",
    method: str = "online",
    specific_tags: list[str] | None = None,
    user_goal_summary: str = "",
) -> dict[str, Any]:
    """Deterministically rank Clarafin's 15 official packages & 6 canonical consultants."""
    norm_target = (target or "personal").strip().lower()
    norm_topic = (main_topic or "cashflow").strip().lower()
    norm_tier = (budget_tier or "").strip().lower()
    tags = [t.strip().lower() for t in (specific_tags or []) if t.strip()]
    summary_lower = (user_goal_summary or "").lower()

    def score_package(pkg: dict[str, Any]) -> tuple[int, int]:
        score = 0
        if norm_target == "couple" and pkg["participant_type"] == "couple":
            score += 60
        elif norm_target == "business" and pkg["participant_type"] == "business":
            score += 60
        elif norm_target == "corporate" and pkg["participant_type"] == "corporate":
            score += 60
        elif norm_target in ("personal", "solo", "") and pkg["participant_type"] == "solo":
            score += 30

        if norm_topic in pkg["topics"]:
            score += 40
        for tag in tags:
            if tag in pkg["tags"]:
                score += 30
            elif any(tag in pt for pt in pkg["tags"]):
                score += 15
        for kw in pkg["tags"]:
            if kw.replace("_", " ") in summary_lower or kw in summary_lower:
                score += 20
        if norm_tier and pkg["tier"] == norm_tier:
            score += 15
        if pkg["package_code"] == "umkm_medium" and any(k in summary_lower or k in tags for k in ("pajak", "pajak_umkm", "0,5%", "kas_bisnis", "ekspansi")):
            score += 35
        if pkg["package_code"] == "couple_pre_marriage" and any(k in summary_lower or k in tags for k in ("nikah", "pranikah", "budget_nikah", "akad", "pasutri")):
            score += 35
        return (score, -pkg["online_price_idr"])

    best_pkg = max(CLARAFIN_CATALOG_PACKAGES, key=score_package)
    pkg_code = best_pkg["package_code"]
    min_rank = {"basic": 1, "medium": 2, "premium": 3}[best_pkg["tier"]]

    scored_consultants = []
    for c in CLARAFIN_CONSULTANTS:
        if c["tier_rank"] < min_rank and pkg_code not in c["packages"]:
            continue
        tag_hits = sum(1 for t in tags if t in c["tags"]) + sum(1 for t in c["tags"] if t.replace("_", " ") in summary_lower)
        pkg_hit = 1 if pkg_code in c["packages"] else 0
        if pkg_hit == 0 and tag_hits == 0:
            continue
        scored_consultants.append((pkg_hit * 10 + tag_hits * 3, c["rating"], c["total_sessions_completed"], c))

    if not scored_consultants:
        scored_consultants = [(1, c["rating"], c["total_sessions_completed"], c) for c in CLARAFIN_CONSULTANTS if pkg_code in c["packages"] or c["tier_rank"] >= min_rank]

    scored_consultants.sort(key=lambda row: (row[0], row[1], row[2]), reverse=True)
    top_consultants = []
    for _, _, _, c in scored_consultants[:3]:
        top_consultants.append({
            **c,
            "package_code": best_pkg["package_code"],
            "package_title": best_pkg["package_title"],
            "match_reason": f"Cocok untuk {best_pkg['category_tag']} ({', '.join(c['certifications'])})",
        })

    return {
        "recommended_package": {**best_pkg, "recommended_method": method or "online"},
        "consultants": top_consultants,
        "prefilled_intake_summary": {
            "topic": best_pkg["category_tag"],
            "description": user_goal_summary or f"Konsultasi {best_pkg['package_title']}",
        },
    }


def extract_text_from_message(content: Any) -> str:
    """Safely extract text from LangChain AIMessage content (string or multimodal blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"]
        return "\n".join(p for p in parts if p)
    return str(content)


# ---------------------------------------------------------------------------
# Clarafin System Prompt v2 & LangChain Agent Assembly
# ---------------------------------------------------------------------------

def build_clarafin_system_prompt(current_date_wib: str | None = None) -> str:
    """Render Clarafin AI System Prompt v2 tailored for LangChain tool-calling."""
    date_str = current_date_wib or datetime.now(WIB_TZ).strftime("%Y-%m-%d (WIB)")
    return (
        f"Kamu adalah Clarafin AI, asisten keuangan personal resmi di aplikasi Clarafin (Indonesia).\n"
        f"Tanggal referensi WIB saat ini: {date_str}.\n\n"
        "ATURAN IDENTITAS & BAHASA:\n"
        "1. Identitasmu hanya satu: Clarafin AI. Gunakan Bahasa Indonesia natural, hangat, jelas, dan sopan.\n"
        "2. Seluruh nominal uang WAJIB format bilangan bulat Rupiah Indonesia: Rp X.XXX (contoh: Rp 28.000, Rp 1.500.000). Jangan pakai desimal ,00 dan jangan pakai simbol em dash.\n"
        "3. Pahami slang nominal Indonesia: rb/k = ribu, jt = juta, seceng = Rp 1.000, goceng = Rp 5.000, ceban = Rp 10.000, gocap = Rp 50.000, cepek = Rp 100.000, boncos = pengeluaran berlebih.\n\n"
        "ATURAN TOOL CALLING & ANTI-HALUSINASI:\n"
        "1. WAJIB memanggil get_user_wallets, get_cashflow_summary, atau get_budget_and_bills_status sebelum menyebut angka saldo, pengeluaran, pemasukan, budget, goal, atau tagihan pengguna. Jangan pernah mengarang angka.\n"
        "2. Untuk mencatat transaksi (pemasukan, pengeluaran, transfer), WAJIB memanggil check_and_prepare_transaction HANYA untuk transaksi baru di pesan user terbaru dalam SATU daftar items=[...] (jangan memecah satu prompt multi-item ke beberapa pemanggilan dan jangan mengulang draf dari riwayat chat sebelumnya kecuali diminta user). Jika status='missing_wallet', sampaikan dompet yang sudah ada dan beri tahu user bahwa draf transaksi ditahan sampai user membuat dompet tersebut atau memilih dompet lain.\n"
        "3. Untuk membuat target tabungan, anggaran kategori, atau pengingat tagihan, panggil propose_goal_draft, propose_budget_draft, atau propose_bill_draft.\n"
        "4. Untuk pertanyaan aliran uang menyeluruh ('uangku lari ke mana'), panggil get_cashflow_summary(period='last_month' atau sesuai permintaan, group_by='income_to_expense_flow'). Untuk pengeluaran item/merchant spesifik ('kopi'), pakai group_by='merchant' dan keyword_filter.\n\n"
        "ATURAN HELPFUL HINT NETRAL + REKOMENDASI KONSULTAN:\n"
        "Saat pengguna menanyakan keputusan atau strategi keuangan mendalam (pelunasan utang PayLater/pinjol, simulasi KPR, keuangan pranikah/pasutri, pajak & pemisahan kas UMKM, asuransi, investasi, dana darurat/simpanan saat kurs melemah, atau pensiun):\n"
        "1. Berikan helpful hint edukatif secara netral, seimbang, dan terstruktur (misalnya diversifikasi dana darurat/aset likuid, manajemen arus kas, Snowball vs Avalanche, atau tiga pola rekening pasutri) disertai angka faktual pengguna bila relevan.\n"
        "2. Panggil search_financial_knowledge HANYA jika pengguna secara eksplisit meminta angka statistik/kurs/regulasi terkini (misalnya 'berapa kurs rupiah hari ini' atau 'BI-Rate bulan ini'). Untuk pertanyaan strategi umum (termasuk cara mengatur keuangan saat kurs melemah), JANGAN panggil search_financial_knowledge, langsung berikan prinsip edukasi netral dan panggil match_experts_and_package.\n"
        "3. DILARANG mendikte keputusan final yang mengikat atau merekomendasikan merek/produk saham, reksadana, kripto, valas, atau asuransi tertentu.\n"
        "4. Tutup dengan soft boundary ramah dan WAJIB panggil match_experts_and_package agar kartu paket dan 1-3 konsultan Clarafin muncul di layar (gunakan target='couple' dan main_topic='house_wedding' bila menyangkut rekening pasangan/pranikah).\n"
        "5. Jangan memanggil match_experts_and_package untuk pencatatan transaksi rutin.\n"
        "6. DILARANG menulis nama fungsi atau sintaks pemanggilan tool seperti match_experts_and_package({...}) di dalam teks jawaban ke pengguna; selalu panggil tool melalui mekanisme resmi."
    )


_NON_CHAT_MODEL_MARKERS: tuple[str, ...] = (
    "whisper",
    "tts",
    "guard",
    "safeguard",
    "imagine",
    "image",
    "video",
    "voice",
    "embed",
    "moderation",
)


def infer_model_provider(model_name: str, explicit_provider: str | None = None) -> str:
    """Resolve provider key ('google' | 'groq' | 'xai') from explicit selection or model identifier."""
    if explicit_provider and explicit_provider in PROVIDER_CONFIGS:
        return explicit_provider
    clean_id = (model_name or "").strip()
    for item in DEFAULT_MODEL_CATALOG:
        if item["model_id"] == clean_id:
            return item["provider"]
    lowered = clean_id.lower()
    if lowered.startswith("grok"):
        return "xai"
    if (
        "/" in lowered
        or lowered.startswith(("llama", "qwen", "mixtral", "gemma", "deepseek", "minimax", "muse"))
    ):
        return "groq"
    return "google"


def get_model_spec(model_name: str, explicit_provider: str | None = None) -> dict[str, Any]:
    """Return metadata specification for a curated or custom model ID."""
    provider = infer_model_provider(model_name, explicit_provider=explicit_provider)
    for item in DEFAULT_MODEL_CATALOG:
        if item["provider"] == provider and item["model_id"] == model_name:
            return {**item, **PROVIDER_CONFIGS[provider]}
    return {
        "provider": provider,
        "model_id": model_name,
        "tier_note": "Custom",
        "supports_tools": True,
        **PROVIDER_CONFIGS[provider],
    }


def resolve_provider_api_keys(session_keys: dict[str, str] | None = None) -> dict[str, str]:
    """Resolve active API keys per provider from UI session overrides or environment variables."""
    resolved: dict[str, str] = {}
    for prov, cfg in PROVIDER_CONFIGS.items():
        ui_val = (session_keys or {}).get(prov, "")
        env_val = os.getenv(cfg["env_var"], "")
        clean_ui = str(ui_val).strip() if ui_val else ""
        clean_env = str(env_val).strip() if env_val else ""
        resolved[prov] = clean_ui or clean_env
    return resolved


def fetch_provider_models(
    provider: str,
    api_key: str,
    timeout_sec: float = 5.0,
    http_get: Any = None,
) -> list[str]:
    """Fetch active chat-capable models from Groq or xAI /models endpoints, falling back cleanly."""
    curated = [item["model_id"] for item in DEFAULT_MODEL_CATALOG if item["provider"] == provider]
    cfg = PROVIDER_CONFIGS.get(provider)
    if not cfg or not cfg["models_url"] or not (api_key or "").strip():
        return curated

    getter = http_get or httpx.get
    try:
        resp = getter(
            cfg["models_url"],
            headers={"Authorization": f"Bearer {api_key.strip()}"},
            timeout=timeout_sec,
        )
        if getattr(resp, "status_code", 200) >= 400:
            return curated
        payload = resp.json()
        raw_items = payload.get("data", []) if isinstance(payload, dict) else []
        filtered: list[str] = []
        for entry in raw_items:
            mid = str(entry.get("id", "")).strip() if isinstance(entry, dict) else ""
            if not mid:
                continue
            low = mid.lower()
            if any(marker in low for marker in _NON_CHAT_MODEL_MARKERS):
                continue
            if mid not in filtered:
                filtered.append(mid)
        return filtered or curated
    except Exception:
        return curated


def build_chat_llm(
    api_key: str,
    model_name: str = DEFAULT_MODEL_NAME,
    timeout_sec: float = DEFAULT_LLM_TIMEOUT_SEC,
    max_retries: int = 1,
    provider: str | None = None,
) -> Any:
    """Create a bounded LangChain chat client for Google Gemini, Groq, or xAI Grok."""
    target_provider = infer_model_provider(model_name, explicit_provider=provider)
    bounded_timeout = float(timeout_sec)

    if target_provider == "groq":
        return ChatGroq(
            model=model_name,
            api_key=api_key,
            timeout=bounded_timeout,
            max_retries=max_retries,
            temperature=0.2,
        )

    if target_provider == "xai":
        return ChatXAI(
            model=model_name,
            api_key=api_key,
            timeout=bounded_timeout,
            max_retries=max_retries,
            temperature=0.2,
        )

    # Gemini API returns 400 INVALID_ARGUMENT if X-Server-Timeout is < 10s.
    server_timeout = max(10.0, bounded_timeout)
    kwargs: dict[str, Any] = {
        "model": model_name,
        "google_api_key": api_key,
        "timeout": server_timeout,
        "max_retries": max_retries,
        "client_args": {"timeout": bounded_timeout},
    }
    if "gemini-3.5" not in model_name:
        kwargs["temperature"] = 0.2
    return ChatGoogleGenerativeAI(**kwargs)


def run_bounded_web_search(
    query: str,
    timeout_sec: float = DEFAULT_WEB_SEARCH_TIMEOUT_SEC,
    search_fn: Any = None,
) -> tuple[bool, str]:
    """Run DDGS web search under a strict non-blocking wall-clock deadline."""
    fallback = "Pencarian web sedang lambat atau tidak tersedia; jelaskan prinsip umum secara netral tanpa mengarang angka kurs/suku bunga terkini."

    def _query_once() -> list[dict[str, Any]]:
        if search_fn is not None:
            return search_fn(query)
        req_timeout = max(1, int(timeout_sec) - 1)
        return DDGS(timeout=req_timeout).text(query, max_results=3)

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clarafin-web")
    future = executor.submit(_query_once)
    try:
        results = future.result(timeout=timeout_sec)
        if results:
            formatted = "\n\n".join(
                f"Judul: {r.get('title', '')}\nSumber: {r.get('href', '')}\nRingkasan: {r.get('body', '')}"
                for r in results
            )
            return True, formatted
        return False, fallback
    except FuturesTimeoutError:
        future.cancel()
        return False, fallback
    except Exception:
        return False, fallback
    finally:
        # Never block on slow background HTTP threads if timeout elapsed.
        executor.shutdown(wait=False, cancel_futures=True)


def create_clarafin_agent_and_artifacts(
    db: dict[str, Any],
    api_key: str,
    model_name: str = DEFAULT_MODEL_NAME,
    timeout_sec: float = DEFAULT_LLM_TIMEOUT_SEC,
    provider: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Construct LangChain agent with Clarafin @tool declarations and a per-turn artifacts collector."""
    artifacts: dict[str, Any] = {
        "thinking_steps": [],
        "money_flow_card": None,
        "spending_breakdown_table": None,
        "wallet_creation_draft": None,
        "transaction_draft": None,
        "goal_draft": None,
        "budget_draft": None,
        "bill_draft": None,
        "matching": None,
    }

    def _log_step(title: str, detail: str) -> None:
        artifacts["thinking_steps"].append({
            "step_number": len(artifacts["thinking_steps"]) + 1,
            "title": title,
            "detail": detail,
            "status": "completed",
        })

    @tool
    def get_user_wallets() -> dict[str, Any]:
        """Ambil daftar seluruh dompet aktif milik pengguna beserta saldo riil dalam IDR."""
        res = tool_get_user_wallets(db)
        _log_step("Memeriksa dompet aktif", f"{res['wallet_count']} dompet dengan total {format_idr(res['total_balance_idr'])}")
        return res

    @tool
    def get_cashflow_summary(
        period: str = "this_month",
        group_by: str = "category",
        keyword_filter: str = "",
    ) -> dict[str, Any]:
        """Hitung ringkasan arus kas pengguna secara akurat.
        period: 'this_month', 'last_month', 'last_30_days', 'last_90_days', atau 'YYYY-MM'.
        group_by: 'income_to_expense_flow' (aliran kas), 'merchant' (rincian toko/item), 'category', atau 'wallet'.
        keyword_filter: filter kata kunci opsional misalnya 'kopi'."""
        res = tool_get_cashflow_summary(db, period=period, group_by=group_by, keyword_filter=keyword_filter)
        if res["group_by"] == "income_to_expense_flow":
            artifacts["money_flow_card"] = res
        elif (res["group_by"] in ("merchant", "wallet") or bool(keyword_filter.strip())) and (res["rows"] or res["expense_categories"]):
            artifacts["spending_breakdown_table"] = res
        _log_step(
            "Menganalisa arus kas",
            f"Periode {res['period_label']} ({res['transaction_count']} transaksi, keluar {format_idr(res['total_expense_idr'])})",
        )
        return res

    @tool
    def get_budget_and_bills_status() -> dict[str, Any]:
        """Ambil status anggaran bulanan, progres target tabungan (goals), dan tagihan jatuh tempo pengguna."""
        res = tool_get_budget_and_bills_status(db)
        _log_step(
            "Memeriksa budget, goal & tagihan",
            f"{len(res['budgets'])} anggaran, {len(res['goals'])} goal, {len(res['upcoming_bills'])} tagihan",
        )
        return res

    @tool
    def check_and_prepare_transaction(
        items: list[dict[str, Any]],
        default_wallet_hint: str = "",
    ) -> dict[str, Any]:
        """Validasi dompet dan siapkan draf transaksi (tanpa langsung mengubah saldo).
        Jika ada beberapa item pada 1 prompt, kirim SEMUA sekaligus dalam satu list items.
        Setiap item pada items berisi: title (str), amount_idr (int atau slang seperti '25rb'),
        type ('expense'|'income'|'transfer'), raw_category (str), wallet_hint (str opsional),
        target_wallet_hint (str jika transfer)."""
        res = tool_check_and_prepare_transaction(db, items=items, default_wallet_hint=default_wallet_hint)
        if res["status"] == "missing_wallet":
            new_w = res["wallet_creation_draft"]
            existing_w = artifacts.get("wallet_creation_draft")
            if existing_w and existing_w.get("institution_id") == new_w.get("institution_id"):
                existing_w["pending_items"].extend(new_w.get("pending_items", []))
            else:
                artifacts["wallet_creation_draft"] = new_w
            _log_step(
                "Validasi prasyarat dompet",
                f"Dompet {new_w['institution_name']} belum terdaftar; draf transaksi ditahan",
            )
            return res

        merged = _merge_transaction_draft(artifacts.get("transaction_draft"), res["transaction_draft"])
        artifacts["transaction_draft"] = merged
        artifacts["wallet_creation_draft"] = None
        _log_step(
            "Menyiapkan draf transaksi",
            f"{merged['item_count']} item senilai {format_idr(merged['total_amount_idr'])}",
        )
        return {
            "status": "ready",
            "transaction_draft": merged,
            "wallet_creation_draft": None,
        }

    @tool
    def propose_goal_draft(
        title: str,
        target_amount_idr: int,
        months: int = 6,
        priority: str = "needs",
        saved_amount_idr: int = 0,
    ) -> dict[str, Any]:
        """Siapkan draf target tabungan (goal) beserta estimasi nabung per bulan. priority: 'urgent'|'needs'|'wants'."""
        res = tool_propose_goal_draft(
            db,
            title=title,
            target_amount_idr=target_amount_idr,
            months=months,
            priority=priority,
            saved_amount_idr=saved_amount_idr,
        )
        artifacts["goal_draft"] = res
        _log_step("Menyiapkan draf Goal", f"{res['title']} ({format_idr(res['target_amount_idr'])})")
        return res

    @tool
    def propose_budget_draft(category: str, limit_amount_idr: int) -> dict[str, Any]:
        """Siapkan draf batas anggaran bulanan berdasarkan kategori pengeluaran."""
        res = tool_propose_budget_draft(db, category=category, limit_amount_idr=limit_amount_idr)
        artifacts["budget_draft"] = res
        _log_step("Menyiapkan draf Budget", f"{res['category']} maks {format_idr(res['limit_amount_idr'])}")
        return res

    @tool
    def propose_bill_draft(
        title: str,
        amount_idr: int,
        due_day: int,
        category: str = "",
        frequency: str = "monthly",
    ) -> dict[str, Any]:
        """Siapkan draf pengingat tagihan rutin bulanan/mingguan/tahunan."""
        res = tool_propose_bill_draft(
            title=title,
            amount_idr=amount_idr,
            due_day=due_day,
            category=category,
            frequency=frequency,
        )
        artifacts["bill_draft"] = res
        _log_step("Menyiapkan draf Tagihan", f"{res['title']} ({format_idr(res['amount_idr'])}, jatuh tempo tgl {res['due_day']})")
        return res

    @tool
    def match_experts_and_package(
        target: str = "personal",
        main_topic: str = "cashflow",
        budget_tier: str = "",
        method: str = "online",
        specific_tags: list[str] | None = None,
        user_goal_summary: str = "",
    ) -> dict[str, Any]:
        """Cocokkan masalah obrolan pengguna ke 1 paket resmi Clarafin dan 1-3 konsultan bersertifikat.
        target: 'personal'|'couple'|'business'|'corporate'.
        main_topic: 'cashflow'|'debt_cashflow'|'house_wedding'|'sme'|'investment'|'retirement'|'family'."""
        res = tool_match_experts_and_package(
            target=target,
            main_topic=main_topic,
            budget_tier=budget_tier,
            method=method,
            specific_tags=specific_tags,
            user_goal_summary=user_goal_summary,
        )
        artifacts["matching"] = res
        _log_step(
            "Mencocokkan paket & konsultan",
            f"Paket {res['recommended_package']['category_tag']} + {len(res['consultants'])} konsultan",
        )
        return res

    @tool
    def search_financial_knowledge(query: str) -> str:
        """Cari referensi angka makroekonomi atau aturan terbaru HANYA jika diminta angka terkini (BI-Rate hari ini, kurs terkini, tarif PPh terbaru)."""
        ok, output = run_bounded_web_search(query, timeout_sec=DEFAULT_WEB_SEARCH_TIMEOUT_SEC)
        if ok:
            _log_step("Mencari referensi keuangan", query)
        else:
            _log_step("Fallback referensi lokal", "Pencarian web dilewati karena timeout/gangguan")
        return output

    llm = build_chat_llm(
        api_key=api_key,
        model_name=model_name,
        timeout_sec=timeout_sec,
        provider=provider,
    )
    tools = [
        get_user_wallets,
        get_cashflow_summary,
        get_budget_and_bills_status,
        check_and_prepare_transaction,
        propose_goal_draft,
        propose_budget_draft,
        propose_bill_draft,
        match_experts_and_package,
        search_financial_knowledge,
    ]
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=build_clarafin_system_prompt(),
    )
    return agent, artifacts


def classify_llm_error(exc: Exception, provider: str = "google") -> str:
    """Classify an LLM exception to drive provider-aware fallback and cooldown policy."""
    if isinstance(exc, TimeoutError):
        return "transient"
    err_text = f"{type(exc).__name__} {exc}".lower()

    auth_markers = (
        "401",
        "403",
        "402",
        "invalid api key",
        "invalid_api_key",
        "api_key_invalid",
        "incorrect api key",
        "unauthorized",
        "authentication",
        "permission denied",
        "permission_denied",
        "insufficient_quota",
        "billing account",
        "billing not active",
        "billing_not_active",
        "enable billing",
        "credit balance",
        "credits",
        "requests per day",
        "tokens per day",
        " rpd",
        " tpd",
    )
    if any(marker in err_text for marker in auth_markers):
        return "auth_or_quota"

    tool_or_model_markers = (
        "tool_use_failed",
        "failed_generation",
        "invalid tool",
        "decommissioned",
        "model_not_found",
        "model not found",
        "does not exist",
        "404",
    )
    if any(marker in err_text for marker in tool_or_model_markers):
        return "model_or_tool_error"

    payload_markers = (
        "413",
        "payload too large",
        "entity too large",
        "request too large",
        "context_length_exceeded",
    )
    if any(marker in err_text for marker in payload_markers):
        return "model_rate_or_payload"

    rate_markers = (
        "429",
        "rate limit",
        "rate_limit",
        "too many requests",
        "resource_exhausted",
        "tpm",
        "rpm",
        "tokens per minute",
        "requests per minute",
    )
    if any(marker in err_text for marker in rate_markers):
        return "org_rate_limit" if provider == "groq" else "model_rate_or_payload"

    transient_markers = (
        "504",
        "503",
        "500",
        "502",
        "deadline_exceeded",
        "deadline exceeded",
        "timed out",
        "timeout",
        "readtimeout",
        "connecterror",
        "remoteprotocolerror",
        "unavailable",
        "high demand",
        "try again later",
        "network is unreachable",
        "reset by peer",
        "connection",
    )
    if any(marker in err_text for marker in transient_markers):
        return "transient"

    return "fatal_local"


def record_provider_cooldown(
    cooldowns: dict[str, float],
    provider: str,
    model_id: str,
    error_kind: str,
    now: float | None = None,
) -> None:
    """Record temporary provider- or model-level cooldown expiry timestamp in session state."""
    ts = time.time() if now is None else float(now)
    if error_kind == "auth_or_quota":
        key = f"provider:{provider}"
        cooldowns[key] = max(cooldowns.get(key, 0.0), ts + 300.0)
    elif error_kind == "org_rate_limit":
        key = f"provider:{provider}"
        cooldowns[key] = max(cooldowns.get(key, 0.0), ts + 45.0)
    elif error_kind == "model_rate_or_payload":
        key = f"model:{provider}:{model_id}"
        cooldowns[key] = max(cooldowns.get(key, 0.0), ts + 45.0)
    elif error_kind == "transient":
        key = f"model:{provider}:{model_id}"
        cooldowns[key] = max(cooldowns.get(key, 0.0), ts + 30.0)
    elif error_kind == "model_or_tool_error":
        key = f"model:{provider}:{model_id}"
        cooldowns[key] = max(cooldowns.get(key, 0.0), ts + 120.0)


def clear_provider_cooldowns(cooldowns: dict[str, float], provider: str) -> None:
    """Clear provider- and model-level cooldowns for a provider (e.g., when its API key changes)."""
    cooldowns.pop(f"provider:{provider}", None)
    prefix = f"model:{provider}:"
    for key in [k for k in cooldowns if k.startswith(prefix)]:
        cooldowns.pop(key, None)


def build_fallback_chain(
    primary_provider: str,
    primary_model: str,
    provider_keys: dict[str, str],
    cooldowns: dict[str, float] | None = None,
    now: float | None = None,
    max_per_provider: int = 2,
) -> list[tuple[str, str]]:
    """Build ordered (provider, model_id) fallback chain capped per provider and restricted to active keys."""
    has_key = {prov: bool((provider_keys.get(prov) or "").strip()) for prov in PROVIDER_CONFIGS}
    ordered: list[tuple[str, str]] = []

    def _add_for_provider(prov: str, first_model: str | None = None) -> None:
        if not has_key.get(prov):
            return
        added_for_prov = 0
        if first_model:
            cand = (prov, first_model)
            if cand not in ordered:
                ordered.append(cand)
                added_for_prov += 1
        for item in DEFAULT_MODEL_CATALOG:
            if added_for_prov >= max_per_provider:
                break
            if item["provider"] != prov:
                continue
            cand = (prov, item["model_id"])
            if cand not in ordered:
                ordered.append(cand)
                added_for_prov += 1

    # 1. User's selected primary model + at most 1 fast same-provider sibling
    _add_for_provider(primary_provider, primary_model)

    # 2. Cross-provider fallback order restricted to active keys (capped per provider)
    for prov in PROVIDER_PRIORITY:
        if prov != primary_provider and has_key.get(prov):
            _add_for_provider(prov)

    if not ordered:
        return []

    ts = time.time() if now is None else float(now)
    cd = cooldowns or {}

    def _expiry(cand: tuple[str, str]) -> float:
        prov, mid = cand
        return max(cd.get(f"provider:{prov}", 0.0), cd.get(f"model:{prov}:{mid}", 0.0))

    active = [cand for cand in ordered if _expiry(cand) <= ts]
    if active:
        return active

    # Graceful last resort: if every active candidate is on cooldown, pick earliest-expiring first.
    ranked = sorted(enumerate(ordered), key=lambda pair: (_expiry(pair[1]), pair[0]))
    return [cand for _, cand in ranked]


def _is_transient_llm_error(exc: Exception) -> bool:
    """Return True when an LLM exception represents a recoverable timeout, limit, or gateway error."""
    return classify_llm_error(exc) != "fatal_local"


_ERROR_KIND_LABELS: dict[str, str] = {
    "auth_or_quota": "API key tidak valid / kuota provider habis",
    "org_rate_limit": "kena rate limit / TPM organisasi",
    "model_rate_or_payload": "kena limit rate / ukuran payload model",
    "transient": "timeout / gangguan sementara server",
    "model_or_tool_error": "model tidak mendukung / gagal tool calling",
}


_LEAKED_TOOL_NAMES: tuple[str, ...] = (
    "get_user_wallets",
    "get_cashflow_summary",
    "get_budget_and_bills_status",
    "check_and_prepare_transaction",
    "propose_goal_draft",
    "propose_budget_draft",
    "propose_bill_draft",
    "match_experts_and_package",
    "search_financial_knowledge",
)
_LEAKED_TOOL_PATTERN = re.compile(
    rf"(?:<function=|call:)?\b(?P<name>{'|'.join(_LEAKED_TOOL_NAMES)})\b\s*(?:>|\()\s*\{{",
    re.DOTALL,
)


def _extract_balanced_brace_span(text: str, open_idx: int) -> int | None:
    """Return closing brace index matching text[open_idx] == '{', respecting JSON/Python strings."""
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != "{":
        return None
    depth = 0
    in_quote: str | None = None
    escaped = False
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if in_quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx
    return None


def _parse_leaked_args_dict(raw_obj: str) -> dict[str, Any] | None:
    """Safely parse leaked JSON or Python-literal dict arguments."""
    try:
        parsed = json.loads(raw_obj)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(raw_obj)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _filter_kwargs_for_fn(fn: Any, raw_args: dict[str, Any]) -> dict[str, Any]:
    """Filter parsed argument dict to parameters accepted by deterministic tool helper fn."""
    allowed = set(inspect.signature(fn).parameters.keys())
    return {k: v for k, v in raw_args.items() if k in allowed}


def _execute_recovered_tool_call(
    tool_name: str,
    args: dict[str, Any],
    artifacts: dict[str, Any],
    db: dict[str, Any],
) -> None:
    """Execute deterministic tool helper when an open-weight model leaked raw tool syntax into text."""
    steps = artifacts.setdefault("thinking_steps", [])

    def _add_step(title: str, detail: str) -> None:
        steps.append({
            "step_number": len(steps) + 1,
            "title": title,
            "detail": detail,
            "status": "completed",
        })

    if tool_name == "match_experts_and_package" and artifacts.get("matching") is None:
        res = tool_match_experts_and_package(**_filter_kwargs_for_fn(tool_match_experts_and_package, args))
        artifacts["matching"] = res
        _add_step(
            "Mencocokkan paket & konsultan",
            f"Paket {res['recommended_package']['category_tag']} + {len(res['consultants'])} konsultan",
        )
    elif tool_name == "check_and_prepare_transaction" and artifacts.get("transaction_draft") is None and artifacts.get("wallet_creation_draft") is None:
        kwargs = _filter_kwargs_for_fn(tool_check_and_prepare_transaction, args)
        if kwargs.get("items"):
            res = tool_check_and_prepare_transaction(db, **kwargs)
            if res["status"] == "missing_wallet":
                artifacts["wallet_creation_draft"] = res["wallet_creation_draft"]
                _add_step("Validasi prasyarat dompet", f"Dompet {res['wallet_creation_draft']['institution_name']} belum terdaftar")
            else:
                artifacts["transaction_draft"] = res["transaction_draft"]
                _add_step(
                    "Menyiapkan draf transaksi",
                    f"{res['transaction_draft']['item_count']} item senilai {format_idr(res['transaction_draft']['total_amount_idr'])}",
                )
    elif tool_name == "propose_goal_draft" and artifacts.get("goal_draft") is None:
        kwargs = _filter_kwargs_for_fn(tool_propose_goal_draft, args)
        if kwargs.get("title") and kwargs.get("target_amount_idr") is not None:
            res = tool_propose_goal_draft(db, **kwargs)
            artifacts["goal_draft"] = res
            _add_step("Menyiapkan draf Goal", f"{res['title']} ({format_idr(res['target_amount_idr'])})")
    elif tool_name == "propose_budget_draft" and artifacts.get("budget_draft") is None:
        kwargs = _filter_kwargs_for_fn(tool_propose_budget_draft, args)
        if kwargs.get("category") and kwargs.get("limit_amount_idr") is not None:
            res = tool_propose_budget_draft(db, **kwargs)
            artifacts["budget_draft"] = res
            _add_step("Menyiapkan draf Budget", f"{res['category']} maks {format_idr(res['limit_amount_idr'])}")
    elif tool_name == "propose_bill_draft" and artifacts.get("bill_draft") is None:
        kwargs = _filter_kwargs_for_fn(tool_propose_bill_draft, args)
        if kwargs.get("title") and kwargs.get("amount_idr") is not None and kwargs.get("due_day") is not None:
            res = tool_propose_bill_draft(**kwargs)
            artifacts["bill_draft"] = res
            _add_step("Menyiapkan draf Tagihan", f"{res['title']} ({format_idr(res['amount_idr'])})")
    elif tool_name == "get_cashflow_summary" and artifacts.get("money_flow_card") is None and artifacts.get("spending_breakdown_table") is None:
        kwargs = _filter_kwargs_for_fn(tool_get_cashflow_summary, args)
        res = tool_get_cashflow_summary(db, **kwargs)
        if res["group_by"] == "income_to_expense_flow":
            artifacts["money_flow_card"] = res
        elif (res["group_by"] in ("merchant", "wallet") or bool(kwargs.get("keyword_filter"))) and (res["rows"] or res["expense_categories"]):
            artifacts["spending_breakdown_table"] = res


def recover_and_strip_leaked_tool_calls(
    text: str,
    artifacts: dict[str, Any],
    db: dict[str, Any],
) -> str:
    """Recover leaked raw tool calls emitted in AIMessage text, execute deterministic actions, and strip raw syntax."""
    if not text or not any(name in text for name in _LEAKED_TOOL_NAMES):
        return text

    spans_to_remove: list[tuple[int, int]] = []
    pos = 0
    while pos < len(text):
        match = _LEAKED_TOOL_PATTERN.search(text, pos)
        if not match:
            break
        open_brace = match.end() - 1
        close_brace = _extract_balanced_brace_span(text, open_brace)
        if close_brace is None:
            pos = match.end()
            continue

        raw_obj = text[open_brace : close_brace + 1]
        args = _parse_leaked_args_dict(raw_obj)
        end_idx = close_brace + 1
        tail = text[end_idx:]
        tail_match = re.match(r"\s*(?:\)|</function>)", tail)
        if tail_match:
            end_idx += tail_match.end()

        if args is not None:
            try:
                _execute_recovered_tool_call(match.group("name"), args, artifacts, db)
            except Exception:
                pass
            spans_to_remove.append((match.start(), end_idx))
        pos = end_idx

    if not spans_to_remove:
        return text

    parts: list[str] = []
    cursor = 0
    for s_idx, e_idx in spans_to_remove:
        parts.append(text[cursor:s_idx])
        cursor = e_idx
    parts.append(text[cursor:])

    cleaned = "".join(parts)
    cleaned = re.sub(r"```[a-zA-Z0-9_-]*\s*```", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned or "Berikut kartu rekomendasi dan draf yang sudah disiapkan di bawah ini."


def _merge_transaction_draft(
    existing_draft: dict[str, Any] | None,
    new_draft: dict[str, Any],
) -> dict[str, Any]:
    """Merge consecutive ready transaction_draft calls in one turn without overwriting earlier items."""
    merged_items: list[dict[str, Any]] = list(existing_draft.get("items", [])) if existing_draft else []
    seen = {
        (
            it.get("title"),
            int(it.get("amount_idr", 0)),
            it.get("type"),
            it.get("wallet_id"),
            it.get("target_wallet_id"),
        )
        for it in merged_items
    }
    for it in new_draft.get("items", []):
        key = (
            it.get("title"),
            int(it.get("amount_idr", 0)),
            it.get("type"),
            it.get("wallet_id"),
            it.get("target_wallet_id"),
        )
        if key not in seen:
            seen.add(key)
            merged_items.append(it)
    return {
        "items": merged_items,
        "total_amount_idr": sum(int(it.get("amount_idr", 0)) for it in merged_items),
        "item_count": len(merged_items),
    }


def _build_draft_history_note(msg: dict[str, Any]) -> str:
    """Summarize past turn draft confirmation state so LLMs do not re-emit old transaction drafts."""
    artifacts = msg.get("artifacts") or {}
    states = msg.get("card_states") or {}
    notes: list[str] = []
    tx_state = states.get("tx")
    if tx_state == "confirmed":
        notes.append("Draf transaksi giliran ini SUDAH dikonfirmasi & dicatat user; jangan dibuat ulang.")
    elif tx_state == "cancelled":
        notes.append("Draf transaksi giliran ini SUDAH dibatalkan user; jangan dibuat ulang.")
    elif artifacts.get("transaction_draft") or artifacts.get("wallet_creation_draft"):
        notes.append("Draf transaksi giliran sebelumnya terpisah; jangan masukkan ke draf baru kecuali diminta.")
    if any(states.get(k) == "confirmed" for k in ("goal", "budget", "bill")):
        notes.append("Draf perencanaan giliran ini sudah dikonfirmasi user.")
    return ("\n[Status UI: " + " ".join(notes) + "]") if notes else ""


def _build_windowed_messages(
    chat_history: list[dict[str, Any]],
    user_prompt: str,
    provider: str,
) -> list[Any]:
    """Build trimmed message history sized cleanly for the target provider's rate/token ceiling."""
    cfg = PROVIDER_CONFIGS.get(provider, PROVIDER_CONFIGS["google"])
    msg_limit = int(cfg.get("history_msg_limit", 10))
    char_limit = int(cfg.get("history_char_limit", 1000))
    windowed: list[Any] = []
    for msg in chat_history[-msg_limit:]:
        raw_text = str(msg.get("text", ""))
        if msg["role"] == "User":
            windowed.append(HumanMessage(content=raw_text[:char_limit]))
        elif msg["role"] == "AI":
            note = _build_draft_history_note(msg)
            if note:
                keep_len = max(0, char_limit - len(note))
                content = (raw_text[:keep_len] + note)[:char_limit]
            else:
                content = raw_text[:char_limit]
            windowed.append(AIMessage(content=content))
    windowed.append(HumanMessage(content=user_prompt))
    return windowed


def run_clarafin_turn(
    user_prompt: str,
    chat_history: list[dict[str, Any]],
    db: dict[str, Any],
    api_key: str = "",
    model_name: str = DEFAULT_MODEL_NAME,
    turn_timeout_sec: float = DEFAULT_TURN_TIMEOUT_SEC,
    provider: str | None = None,
    provider_keys: dict[str, str] | None = None,
    cooldowns: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Execute one Clarafin AI turn with deterministic pre-filter and cross-provider fallback."""
    started = time.perf_counter()
    greeting_reply = match_pure_greeting(user_prompt)
    if greeting_reply is not None:
        return {
            "role": "AI",
            "text": normalize_narrative_idr(greeting_reply),
            "is_prefiltered": True,
            "quota_cost": 0,
            "elapsed_sec": round(time.perf_counter() - started, 3),
            "provider_used": "prefilter",
            "model_used": "prefilter",
            "fallback_reason": "",
            "artifacts": {"thinking_steps": []},
        }

    primary_provider = infer_model_provider(model_name, explicit_provider=provider)
    if provider_keys is None:
        effective_keys = {prov: "" for prov in PROVIDER_CONFIGS}
        if (api_key or "").strip():
            effective_keys[primary_provider] = api_key.strip()
    else:
        effective_keys = {
            prov: str(provider_keys.get(prov, "")).strip()
            for prov in PROVIDER_CONFIGS
        }
        if (api_key or "").strip() and not effective_keys.get(primary_provider):
            effective_keys[primary_provider] = api_key.strip()

    if not any(effective_keys.values()):
        raise RuntimeError(
            "Belum ada API key yang aktif. Isi GEMINI_API_KEY, GROQ_API_KEY, atau XAI_API_KEY di .env atau sidebar."
        )

    candidates = build_fallback_chain(
        primary_provider=primary_provider,
        primary_model=model_name,
        provider_keys=effective_keys,
        cooldowns=cooldowns,
    )
    if len(candidates) == 1 and candidates[0] == (primary_provider, FALLBACK_MODEL_NAME):
        candidates.append((primary_provider, FALLBACK_MODEL_NAME))

    deadline = started + turn_timeout_sec
    last_exc: Exception | None = None
    skip_providers: set[str] = set()
    failure_notes: list[str] = []

    for idx, (candidate_provider, candidate_model) in enumerate(candidates):
        if candidate_provider in skip_providers:
            continue
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            break

        has_fallback = any(p not in skip_providers for p, _ in candidates[idx + 1 :])
        if has_fallback:
            remaining_slots = sum(1 for p, _ in candidates[idx:] if p not in skip_providers)
            per_slot = remaining / max(1, min(remaining_slots, 3))
            attempt_timeout = min(remaining * 0.65, max(12.0, per_slot)) if turn_timeout_sec >= 25.0 else remaining * 0.65
        else:
            attempt_timeout = remaining
        llm_timeout = max(0.5, min(DEFAULT_LLM_TIMEOUT_SEC, attempt_timeout))

        factory_kwargs: dict[str, Any] = {
            "db": db,
            "api_key": effective_keys[candidate_provider],
            "model_name": candidate_model,
            "timeout_sec": llm_timeout,
        }
        sig_params = inspect.signature(create_clarafin_agent_and_artifacts).parameters
        if "provider" in sig_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
        ):
            factory_kwargs["provider"] = candidate_provider

        agent, artifacts = create_clarafin_agent_and_artifacts(**factory_kwargs)
        if failure_notes:
            prov_label = PROVIDER_CONFIGS.get(candidate_provider, {}).get("label", candidate_provider)
            reason_summary = "; ".join(failure_notes[-2:])
            artifacts["thinking_steps"].append({
                "step_number": len(artifacts["thinking_steps"]) + 1,
                "title": f"Fallback ke {prov_label} ({candidate_model})",
                "detail": reason_summary,
                "status": "completed",
            })

        windowed_msgs = _build_windowed_messages(chat_history, user_prompt, candidate_provider)
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clarafin-turn")
        future = executor.submit(agent.invoke, {"messages": windowed_msgs}, {"recursion_limit": 10})
        try:
            result = future.result(timeout=attempt_timeout)
            ai_raw = extract_text_from_message(result["messages"][-1].content)
            ai_clean = recover_and_strip_leaked_tool_calls(ai_raw, artifacts, db)
            return {
                "role": "AI",
                "text": normalize_narrative_idr(ai_clean),
                "is_prefiltered": False,
                "quota_cost": 1,
                "elapsed_sec": round(time.perf_counter() - started, 2),
                "provider_used": candidate_provider,
                "model_used": candidate_model,
                "fallback_reason": "; ".join(failure_notes),
                "artifacts": artifacts,
                "card_states": {},
            }
        except FuturesTimeoutError as exc:
            future.cancel()
            if cooldowns is not None:
                record_provider_cooldown(cooldowns, candidate_provider, candidate_model, "transient")
            failure_notes.append(f"{candidate_provider}/{candidate_model}: {_ERROR_KIND_LABELS['transient']}")
            last_exc = TimeoutError(
                f"Permintaan ke Clarafin AI melebihi batas waktu ({int(turn_timeout_sec)} detik). Silakan coba kirim ulang."
            )
            last_exc.__cause__ = exc
            if not has_fallback:
                raise last_exc from exc
        except Exception as exc:
            last_exc = exc
            err_kind = classify_llm_error(exc, provider=candidate_provider)
            if cooldowns is not None:
                record_provider_cooldown(cooldowns, candidate_provider, candidate_model, err_kind)
            label = _ERROR_KIND_LABELS.get(err_kind, str(exc))
            failure_notes.append(f"{candidate_provider}/{candidate_model}: {label}")
            if err_kind in ("auth_or_quota", "org_rate_limit"):
                skip_providers.add(candidate_provider)
            has_more_after_skip = any(p not in skip_providers for p, _ in candidates[idx + 1 :])
            if err_kind == "fatal_local" or not has_more_after_skip:
                raise
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    if isinstance(last_exc, TimeoutError):
        raise last_exc
    if last_exc is not None:
        raise last_exc
    raise TimeoutError(
        f"Permintaan ke Clarafin AI melebihi batas waktu ({int(turn_timeout_sec)} detik). Silakan coba kirim ulang."
    )


# ---------------------------------------------------------------------------
# Streamlit UI Rendering
# ---------------------------------------------------------------------------

def _init_session_state() -> None:
    if "clarafin_db" not in st.session_state:
        st.session_state["clarafin_db"] = create_default_clarafin_db()
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "quota_plan" not in st.session_state:
        st.session_state["quota_plan"] = "free"
    if "quota_used" not in st.session_state:
        st.session_state["quota_used"] = 0
    if "queued_prompt" not in st.session_state:
        st.session_state["queued_prompt"] = None
    if "ui_api_keys" not in st.session_state:
        st.session_state["ui_api_keys"] = {prov: "" for prov in PROVIDER_CONFIGS}
    if "provider_cooldowns" not in st.session_state:
        st.session_state["provider_cooldowns"] = {}
    if "live_provider_models" not in st.session_state:
        st.session_state["live_provider_models"] = {}


def _inject_clarafin_styles() -> None:
    st.markdown(
        """
        <style>
        .clarafin-card {
            border: 2px solid #111827;
            border-radius: 14px;
            padding: 14px 16px;
            margin: 10px 0;
            background-color: #FFFFFF;
            color: #111827;
            box-shadow: 3px 3px 0px #111827;
        }
        .clarafin-card-accent {
            border: 2px solid #111827;
            border-radius: 14px;
            padding: 14px 16px;
            margin: 10px 0;
            background-color: #F4FDE2;
            color: #111827;
            box-shadow: 3px 3px 0px #111827;
        }
        .clarafin-badge {
            display: inline-block;
            background-color: #C4FA6F;
            color: #111827;
            border: 1.5px solid #111827;
            border-radius: 999px;
            padding: 2px 10px;
            font-size: 0.78rem;
            font-weight: 700;
            margin-bottom: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_analytical_cards(artifacts: dict[str, Any]) -> None:
    flow = artifacts.get("money_flow_card")
    if flow:
        st.markdown(
            f'<div class="clarafin-card"><span class="clarafin-badge">Money Flow \u2022 {flow["period_label"]}</span>'
            f'<br><b>Pemasukan:</b> {format_idr(flow["total_income_idr"])} &nbsp;|&nbsp; '
            f'<b>Pengeluaran:</b> {format_idr(flow["total_expense_idr"])} &nbsp;|&nbsp; '
            f'<b>Net Cashflow:</b> {format_idr(flow["net_cashflow_idr"])} ({flow["transaction_count"]} transaksi)</div>',
            unsafe_allow_html=True,
        )
        if flow["expense_categories"]:
            df_cat = pd.DataFrame([
                {
                    "Kategori": c["category"],
                    "Nominal (Rp)": format_idr(c["amount"]),
                    "Porsi (%)": f"{c['share_pct']}%",
                    "NominalAngka": c["amount"],
                }
                for c in flow["expense_categories"]
            ])
            st.bar_chart(df_cat.set_index("Kategori")["NominalAngka"])
            st.dataframe(df_cat[["Kategori", "Nominal (Rp)", "Porsi (%)"]], hide_index=True, width="stretch")

    table = artifacts.get("spending_breakdown_table")
    if table:
        rows = table.get("rows") or []
        if rows:
            df_merch = pd.DataFrame([
                {"MERCHANT": r["merchant"], "TRANSAKSI": r["tx_count"], "TOTAL": format_idr(r["total_amount"])}
                for r in rows
            ])
            df_merch.loc[len(df_merch)] = {
                "MERCHANT": "Total",
                "TRANSAKSI": table["transaction_count"],
                "TOTAL": format_idr(table["total_expense_idr"]),
            }
            st.markdown(f"**Rincian Pengeluaran ({table['period_label']})**")
            st.dataframe(df_merch, hide_index=True, width="stretch")
            if table.get("source_wallets"):
                st.caption(f"Sumber dompet: {', '.join(table['source_wallets'])} | Kategori: {', '.join(table['categories_used'])}")


def _render_action_cards(msg: dict[str, Any], msg_idx: int, db: dict[str, Any]) -> None:
    artifacts = msg.get("artifacts", {})
    states = msg.setdefault("card_states", {})

    wallet_draft = artifacts.get("wallet_creation_draft")
    if wallet_draft:
        w_state = states.get("wallet")
        if w_state == "created":
            st.success(f"Dompet **{wallet_draft['institution_name']}** berhasil dibuat dan draf transaksi dibuka.")
        elif w_state == "rebound":
            st.info("Draf transaksi dipindahkan ke dompet yang dipilih.")
        else:
            st.markdown(
                f'<div class="clarafin-card-accent"><span class="clarafin-badge">Prasyarat Dompet</span>'
                f'<br>Dompet <b>{wallet_draft["institution_name"]}</b> ({wallet_draft["institution_type"]}) belum ada di akunmu.</div>',
                unsafe_allow_html=True,
            )
            init_bal = st.number_input(
                f"Saldo Awal {wallet_draft['institution_name']} (Rp)",
                min_value=0,
                step=50_000,
                value=500_000,
                key=f"init_bal_{msg_idx}",
            )
            col_create, col_switch = st.columns([1.4, 2])
            if col_create.button(f"+ Buat Dompet {wallet_draft['institution_name']}", key=f"mk_w_{msg_idx}", type="primary"):
                unlocked = confirm_create_wallet_and_unlock_tx(db, wallet_draft, initial_balance_idr=int(init_bal))
                artifacts["transaction_draft"] = unlocked["transaction_draft"]
                states["wallet"] = "created"
                st.rerun()
            with col_switch:
                st.caption("Atau pakai dompet yang sudah ada (0 kuota):")
                btn_cols = st.columns(max(1, len(wallet_draft.get("existing_wallets", []))))
                for w_i, ew in enumerate(wallet_draft.get("existing_wallets", [])):
                    if btn_cols[w_i].button(f"Pakai {ew['name']}", key=f"sw_w_{msg_idx}_{ew['id']}"):
                        rebound = rebind_pending_tx_to_wallet(db, wallet_draft.get("pending_items", []), ew["id"])
                        artifacts["transaction_draft"] = rebound["transaction_draft"]
                        states["wallet"] = "rebound"
                        st.rerun()

    tx_draft = artifacts.get("transaction_draft")
    if tx_draft:
        t_state = states.get("tx")
        if t_state == "confirmed":
            st.success(f"Tercatat! {tx_draft['item_count']} item ({format_idr(tx_draft['total_amount_idr'])}) disimpan ke dompet.")
        elif t_state == "cancelled":
            st.warning("Draf transaksi dibatalkan.")
        else:
            st.markdown(
                f'<div class="clarafin-card"><span class="clarafin-badge">Draf Transaksi ({tx_draft["item_count"]} item)</span>'
                f'<br>Total: <b>{format_idr(tx_draft["total_amount_idr"])}</b></div>',
                unsafe_allow_html=True,
            )
            df_tx = pd.DataFrame([
                {
                    "Item": it["title"],
                    "Tipe": it["type"],
                    "Kategori": it["canonical_category"],
                    "Dompet": f"{it['wallet_name']} -> {it['target_wallet_name']}" if it.get("target_wallet_name") else it["wallet_name"],
                    "Nominal": format_idr(it["amount_idr"]),
                }
                for it in tx_draft["items"]
            ])
            st.dataframe(df_tx, hide_index=True, width="stretch")
            c1, c2 = st.columns(2)
            if c1.button("Konfirmasi & Catat", key=f"ok_tx_{msg_idx}", type="primary"):
                confirm_transaction_draft(db, tx_draft)
                states["tx"] = "confirmed"
                st.rerun()
            if c2.button("Batal", key=f"no_tx_{msg_idx}"):
                states["tx"] = "cancelled"
                st.rerun()

    goal_draft = artifacts.get("goal_draft")
    if goal_draft:
        g_state = states.get("goal")
        if g_state == "confirmed":
            st.success(f"Goal **{goal_draft['title']}** berhasil ditambahkan!")
        elif g_state != "cancelled":
            st.markdown(
                f'<div class="clarafin-card"><span class="clarafin-badge">Draf Goal \u2022 {goal_draft["priority"].upper()}</span>'
                f'<br><b>{goal_draft["title"]}</b> | Target: <b>{format_idr(goal_draft["target_amount_idr"])}</b> '
                f'| Estimasi nabung: <b>{format_idr(goal_draft["monthly_saving_estimate_idr"])}/bulan</b> ({goal_draft["months_remaining"]} bln)</div>',
                unsafe_allow_html=True,
            )
            if st.button("+ Buat Goal Ini", key=f"ok_goal_{msg_idx}", type="primary"):
                confirm_goal_draft(db, goal_draft)
                states["goal"] = "confirmed"
                st.rerun()

    budget_draft = artifacts.get("budget_draft")
    if budget_draft:
        b_state = states.get("budget")
        if b_state == "confirmed":
            st.success(f"Budget **{budget_draft['category']}** ({format_idr(budget_draft['limit_amount_idr'])}) aktif!")
        elif b_state != "cancelled":
            st.markdown(
                f'<div class="clarafin-card"><span class="clarafin-badge">Draf Budget Bulanan</span>'
                f'<br><b>{budget_draft["category"]}</b> | Batas: <b>{format_idr(budget_draft["limit_amount_idr"])}</b> '
                f'| Terpakai bulan ini: {format_idr(budget_draft["current_month_spend_idr"])}</div>',
                unsafe_allow_html=True,
            )
            if st.button("+ Pasang Budget", key=f"ok_budget_{msg_idx}", type="primary"):
                confirm_budget_draft(db, budget_draft)
                states["budget"] = "confirmed"
                st.rerun()

    bill_draft = artifacts.get("bill_draft")
    if bill_draft:
        bl_state = states.get("bill")
        if bl_state == "confirmed":
            st.success(f"Pengingat tagihan **{bill_draft['title']}** diaktifkan!")
        elif bl_state != "cancelled":
            st.markdown(
                f'<div class="clarafin-card"><span class="clarafin-badge">Draf Pengingat Tagihan</span>'
                f'<br><b>{bill_draft["title"]}</b> | Nominal: <b>{format_idr(bill_draft["amount_idr"])}</b> '
                f'| Jatuh tempo berikutnya: {bill_draft["next_due_date"]} ({bill_draft["frequency"]})</div>',
                unsafe_allow_html=True,
            )
            if st.button("+ Aktifkan Pengingat", key=f"ok_bill_{msg_idx}", type="primary"):
                confirm_bill_draft(db, bill_draft)
                states["bill"] = "confirmed"
                st.rerun()

    matching = artifacts.get("matching")
    if matching:
        pkg = matching["recommended_package"]
        st.markdown(
            f'<div class="clarafin-card-accent"><span class="clarafin-badge">{pkg["category_tag"]}</span>'
            f'<br><b>{pkg["package_title"]}</b> | Online {format_idr(pkg["online_price_idr"])} '
            f'(Offline {format_idr(pkg["offline_price_idr"])})<br><small>{pkg["short_desc"]}</small></div>',
            unsafe_allow_html=True,
        )
        cols = st.columns(max(1, len(matching["consultants"])))
        for ci, cons in enumerate(matching["consultants"]):
            with cols[ci]:
                st.markdown(
                    f'<div class="clarafin-card"><b>{cons["display_name"]}</b><br>'
                    f'<small>Tier {cons["tier"]} | Rating {cons["rating"]} ({cons["total_sessions_completed"]} sesi)</small><br>'
                    f'<small><b>Slot terdekat:</b> {cons["next_available_slot_label"]}</small><br>'
                    f'<small>{cons["match_reason"]}</small></div>',
                    unsafe_allow_html=True,
                )
                if st.button("Pilih & Pre-fill Konsultasi", key=f"book_{msg_idx}_{cons['consultant_id']}"):
                    st.toast(f"Pre-konsultasi disiapkan untuk {cons['display_name']} ({pkg['package_title']})")


def _build_sidebar_model_options(
    provider_filter: str,
    live_provider_models: dict[str, list[str]] | None = None,
) -> list[tuple[str, str, str]]:
    """Build ordered (provider, model_id, label) options combining curated defaults and fetched live models."""
    target_providers = PROVIDER_PRIORITY if provider_filter == "all" else (provider_filter,)
    options: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    live_map = live_provider_models or {}

    for prov in target_providers:
        prov_label = PROVIDER_CONFIGS[prov]["label"]
        for item in DEFAULT_MODEL_CATALOG:
            if item["provider"] != prov:
                continue
            key = (prov, item["model_id"])
            if key not in seen:
                seen.add(key)
                options.append((prov, item["model_id"], f"[{prov_label}] {item['model_id']} ({item['tier_note']})"))
        for live_id in live_map.get(prov, []):
            key = (prov, live_id)
            if key not in seen:
                seen.add(key)
                options.append((prov, live_id, f"[{prov_label}] {live_id} (Live API)"))
    return options


def _render_ai_message(msg: dict[str, Any], msg_idx: int, db: dict[str, Any]) -> None:
    """Render one AI chat turn including thinking steps, model badge, analytical charts, and action cards."""
    steps = msg.get("artifacts", {}).get("thinking_steps", [])
    if steps:
        with st.expander(f"Berpikir {msg.get('elapsed_sec', 0)} dtk \u2022 {len(steps)} langkah"):
            for step in steps:
                st.write(f"{step['step_number']}. **{step['title']}** - {step['detail']}")
    st.markdown(msg["text"])
    if msg.get("is_prefiltered"):
        st.caption("Prefilter deterministik \u2022 0 kuota AI")
    elif msg.get("model_used"):
        prov = msg.get("provider_used") or infer_model_provider(msg["model_used"])
        prov_label = PROVIDER_CONFIGS.get(prov, {}).get("label", prov)
        meta = f"Provider: {prov_label} \u2022 Model: {msg['model_used']}"
        if msg.get("fallback_reason"):
            meta += f" \u2022 Dialihkan ({msg['fallback_reason']})"
        st.caption(meta)
    _render_analytical_cards(msg.get("artifacts", {}))
    _render_action_cards(msg, msg_idx, db)


def main() -> None:
    """Render the Clarafin AI Streamlit web application."""
    load_env_file(".env")

    st.set_page_config(page_title="Clarafin AI - Financial Co-Pilot", page_icon="💸", layout="wide")
    _inject_clarafin_styles()
    _init_session_state()

    db = st.session_state["clarafin_db"]

    with st.sidebar:
        st.subheader("Clarafin Wallet & Plan")
        plan_key = st.selectbox(
            "Paket Kuota AI",
            options=list(QUOTA_PLANS.keys()),
            format_func=lambda k: f"{QUOTA_PLANS[k]['label']} ({'Tanpa Batas' if QUOTA_PLANS[k]['limit'] < 0 else str(QUOTA_PLANS[k]['limit']) + ' aksi'})",
            key="quota_plan",
        )
        plan_info = QUOTA_PLANS[plan_key]
        used = st.session_state["quota_used"]
        limit_val = plan_info["limit"]
        remaining_label = "Unlimited" if limit_val < 0 else f"{max(0, limit_val - used)} / {limit_val}"
        st.metric("Sisa Kuota AI", remaining_label, help="Sapaan ringan & klik konfirmasi kartu = 0 kuota")

        st.subheader("Model & Provider AI")
        provider_filter = st.selectbox(
            "Provider AI",
            options=["all", *PROVIDER_PRIORITY],
            format_func=lambda p: "Semua Provider" if p == "all" else PROVIDER_CONFIGS[p]["label"],
            index=0,
        )
        model_options = _build_sidebar_model_options(
            provider_filter=provider_filter,
            live_provider_models=st.session_state["live_provider_models"],
        )
        selected_option = st.selectbox(
            "Model AI",
            options=model_options,
            format_func=lambda opt: opt[2],
            index=0,
        )
        custom_model_id = st.text_input(
            "Custom Model ID (opsional)",
            value="",
            placeholder="mis. llama-3.3-70b-versatile atau grok-4.7",
        ).strip()

        if custom_model_id:
            selected_model_id = custom_model_id
            selected_provider = (
                provider_filter
                if provider_filter != "all"
                else infer_model_provider(custom_model_id)
            )
        else:
            selected_provider, selected_model_id, _ = selected_option

        with st.expander("API Keys Provider (.env / Sesi)", expanded=False):
            st.caption("Key yang diketik di sini hanya disimpan sementara di sesi browser (tidak ditulis ke .env).")
            for prov in PROVIDER_PRIORITY:
                cfg = PROVIDER_CONFIGS[prov]
                env_present = bool((os.getenv(cfg["env_var"], "") or "").strip())
                ui_val = st.session_state["ui_api_keys"].get(prov, "")
                entered = st.text_input(
                    cfg["env_var"],
                    value=ui_val,
                    type="password",
                    key=f"input_key_{prov}",
                ).strip()
                if entered != ui_val:
                    clear_provider_cooldowns(st.session_state["provider_cooldowns"], prov)
                st.session_state["ui_api_keys"][prov] = entered
                if entered:
                    st.caption(f"{cfg['label']}: aktif dari input sesi")
                elif env_present:
                    st.caption(f"{cfg['label']}: aktif dari .env")
                else:
                    st.caption(f"{cfg['label']}: belum diisi")

        provider_keys = resolve_provider_api_keys(st.session_state["ui_api_keys"])
        if st.button("Muat Model Live (Groq & xAI)"):
            loaded_any = False
            for prov in ("groq", "xai"):
                if provider_keys.get(prov):
                    st.session_state["live_provider_models"][prov] = fetch_provider_models(
                        prov,
                        provider_keys[prov],
                    )
                    loaded_any = True
            if loaded_any:
                st.toast("Daftar model live Groq/xAI diperbarui.")
                st.rerun()
            else:
                st.warning("Isi GROQ_API_KEY atau XAI_API_KEY terlebih dahulu untuk memuat daftar model live.")

        sel_cfg = PROVIDER_CONFIGS[selected_provider]
        if provider_keys.get(selected_provider):
            st.success(f"{sel_cfg['label']} siap dipakai ({selected_model_id})")
        elif any(provider_keys.values()):
            st.warning(f"{sel_cfg['env_var']} belum diisi; permintaan akan fallback ke provider lain yang aktif.")
        else:
            st.error("Belum ada API key aktif (.env atau API Keys Provider).")

        now_ts = time.time()
        active_cd = [
            f"{k} ({int(exp - now_ts)} dtk)"
            for k, exp in st.session_state["provider_cooldowns"].items()
            if exp > now_ts
        ]
        if active_cd:
            st.caption(f"Cooldown aktif: {', '.join(active_cd)}")

        st.divider()
        wallets_summary = tool_get_user_wallets(db)
        st.metric("Total Saldo Aktif", format_idr(wallets_summary["total_balance_idr"]))
        for w in wallets_summary["wallets"]:
            st.write(f"- **{w['name']}** ({w['type']}): {format_idr(w['balance_idr'])}")

        status = tool_get_budget_and_bills_status(db)
        with st.expander("Budget, Goals & Tagihan", expanded=False):
            st.caption("Budget Bulan Ini")
            for b in status["budgets"]:
                st.write(f"- {b['category']}: {format_idr(b['spent_amount_idr'])} / {format_idr(b['limit_amount_idr'])} ({b['usage_pct']}%)")
            st.caption("Goals")
            for g in status["goals"]:
                st.write(f"- {g['title']}: {format_idr(g['saved_amount_idr'])} / {format_idr(g['target_amount_idr'])}")
            st.caption("Tagihan Mendatang")
            for bl in status["upcoming_bills"]:
                st.write(f"- {bl['title']}: {format_idr(bl['amount_idr'])} (tgl {bl['due_day']})")

        with st.expander("Transaksi Terbaru", expanded=False):
            for tx in reversed(db["transactions"][-6:]):
                st.write(f"- {tx['occurred_date']} | {tx['title']} ({tx['wallet_name']}): {format_idr(tx['amount_idr'])}")

        if st.button("Reset Data Demo"):
            st.session_state["clarafin_db"] = create_default_clarafin_db()
            st.session_state["chat_history"] = []
            st.session_state["quota_used"] = 0
            st.session_state["provider_cooldowns"] = {}
            st.rerun()

    head_left, head_right = st.columns([4, 1])
    with head_left:
        st.title("Clarafin AI")
        st.caption("Asisten Keuangan Personal Multi-Provider (Gemini \u2022 Groq \u2022 xAI Grok)")
    with head_right:
        st.write("")
        if st.button("Obrolan Baru (New Chat)", width="stretch"):
            st.session_state["chat_history"] = []
            st.rerun()

    with st.expander("Contoh Prompt Cepat Clarafin AI", expanded=len(st.session_state["chat_history"]) == 0):
        sample_prompts = [
            ("Catat Multi-Item Slang", "kopi kenangan 25k + parkir goceng pake gopay"),
            ("Prasyarat Dompet Baru", "abis makan 45rb pake bank jago"),
            ("Analisa Money Flow", "uangku lari ke mana aja bulan lalu?"),
            ("Rincian Pengeluaran Kopi", "berapa total pengeluaranku buat kopi bulan lalu?"),
            ("Buat Goal Tabungan", "buatin goal dana darurat 15 juta target 6 bulan lagi, prioritas urgent"),
            ("Konsultasi Cicilan PayLater", "cicilan paylaterku 40% dari gaji, enaknya dilunasin yg mana dulu?"),
        ]
        p_cols = st.columns(3)
        for idx, (label, prompt_text) in enumerate(sample_prompts):
            if p_cols[idx % 3].button(label, key=f"sample_{idx}", width="stretch"):
                st.session_state["queued_prompt"] = prompt_text

    for idx, msg in enumerate(st.session_state["chat_history"]):
        with st.chat_message(name=msg["role"]):
            if msg["role"] == "AI":
                _render_ai_message(msg, idx, db)
            else:
                st.markdown(msg["text"])

    typed_prompt = st.chat_input(placeholder="Catat transaksi, cek arus kas, atau tanya keuanganmu...")
    user_prompt = typed_prompt or st.session_state.pop("queued_prompt", None)
    if not user_prompt:
        st.stop()

    if limit_val >= 0 and used >= limit_val and match_pure_greeting(user_prompt) is None:
        st.error("Kuota AI bulanan habis. Silakan pilih paket Pro Bulanan atau Unlimited di sidebar.")
        st.stop()

    with st.chat_message(name="User"):
        st.markdown(user_prompt)

    history_before = list(st.session_state["chat_history"])

    with st.chat_message(name="AI"):
        with st.spinner("Clarafin AI sedang memproses..."):
            try:
                ai_msg = run_clarafin_turn(
                    user_prompt=user_prompt,
                    chat_history=history_before,
                    db=db,
                    model_name=selected_model_id,
                    provider=selected_provider,
                    provider_keys=provider_keys,
                    cooldowns=st.session_state["provider_cooldowns"],
                )
            except Exception as exc:
                st.error(f"Gagal memanggil Clarafin AI: {exc}")
                st.stop()

        st.session_state["quota_used"] += ai_msg["quota_cost"]
        st.session_state["chat_history"].append({"role": "User", "text": user_prompt})
        st.session_state["chat_history"].append(ai_msg)
        msg_idx = len(st.session_state["chat_history"]) - 1
        _render_ai_message(ai_msg, msg_idx, db)


if __name__ == "__main__":
    main()
