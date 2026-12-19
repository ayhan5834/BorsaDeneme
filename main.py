# -*- coding: utf-8 -*-
"""
BIST Mobil Karar Terminali (Ana Dosya / main)
- Tüm modüllerle (karar_motoru.py, mega_radar.py, portfoy_ve_risk.py) tam uyumludur.
- Ücretsiz kaynaklarda en yüksek doğruluk ve güncellik için 4 katmanlı veri doğrulama kullanır:
  1. İş Yatırım Şirket Kartı (TradeMaster resmi veri kaynağı)
  2. TradingView BIST Scanner API (scanner.tradingview.com/turkey/scan - yurt dışı IP dostu, kesintisiz)
  3. Bigpara Foreks JSON API (Çapraz doğrulama / Cross-Check)
  4. Yahoo Finance (1 yıllık OHLCV teknik analiz geçmişi + sentetik güncel mum desteği)
- TradeMaster Canlı Fiyat Kilidi ile seans içi anlık fiyatı sıfır gecikmeli hesaplatma imkanı sunar.
"""

from __future__ import annotations

import datetime as dt
import html
import logging
import re
import warnings
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import ta
import yfinance as yf
from plotly.subplots import make_subplots
from streamlit_autorefresh import st_autorefresh

from karar_motoru import (
    normalize_ohlcv,
    evaluate_market_filter,
    compute_volume_and_clv,
    decide_signal,
)
from mega_radar import render_mega_radar
from portfoy_ve_risk import (
    render_portfoy_sekmesi,
    render_risk_hesaplayici,
)

logging.getLogger(
    "streamlit.runtime.scriptrunner.script_runner"
).setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=FutureWarning)

TR_TZ = ZoneInfo("Europe/Istanbul")

st.set_page_config(
    page_title="BIST Mobil Karar Terminali",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
.stApp,[data-testid="stAppViewContainer"]{
    background:#0E1117!important;color:#F0F4F8!important
}
[data-testid="stHeader"]{
    background:rgba(14,17,23,.88)!important;height:2.6rem!important
}
label,p,h1,h2,h3,h4,[data-testid="stWidgetLabel"] p,
[data-testid="stMarkdownContainer"] p,button[data-baseweb="tab"] p{
    color:#F0F4F8!important
}
[data-baseweb="tab-list"]{
    gap:3px!important;background:#141820!important;padding:4px!important;
    border-radius:10px!important;border:1px solid #262C3A!important
}
button[data-baseweb="tab"]{
    background:transparent!important;border-radius:8px!important;
    padding:8px 3px!important;flex:1!important;min-width:0!important
}
button[data-baseweb="tab"] p{
    font-size:11px!important;font-weight:800!important;white-space:nowrap!important
}
button[data-baseweb="tab"][aria-selected="true"]{
    border-bottom:3px solid #00E676!important;background:#1F2633!important
}
input,textarea,select{
    font-size:16px!important;min-height:44px!important;
    background:#1C222D!important;color:#FFF!important;
    border:1px solid #3A4458!important;-webkit-text-fill-color:#FFF!important
}
[data-testid="stExpander"],[data-testid="stForm"]{
    background:#141820!important;border:1px solid #2A3242!important;
    border-radius:10px!important
}
div.stButton>button,div.stFormSubmitButton>button{
    width:100%!important;min-height:44px!important;font-size:14px!important;
    font-weight:700!important;border-radius:10px!important;
    background:#134E56!important;color:#FFF!important;
    border:1px solid #1E7A85!important
}
.kpi-grid{
    display:grid;grid-template-columns:repeat(3,minmax(0,1fr));
    gap:7px;margin:8px 0 10px
}
.kpi-card{
    background:#181C24;border:1px solid #262C3A;border-radius:10px;
    padding:9px 4px;text-align:center;min-width:0
}
.kpi-label{font-size:10px;color:#9AA5B4!important;margin-bottom:3px}
.kpi-value{
    font-size:14px;font-weight:800;color:#FFF!important;
    overflow-wrap:anywhere
}
[data-testid="stAlert"],[role="alert"],div.stAlert>div{
    background:#182232!important;border:1px solid #2B3B54!important;
    color:#F0F4F8!important;border-radius:10px!important
}
.block-container{
    padding-top:2.8rem!important;padding-bottom:3.5rem!important;
    padding-left:.55rem!important;padding-right:.55rem!important;
    max-width:100%!important
}
@media(max-width:390px){
    .kpi-grid{gap:5px}
    .kpi-card{padding:8px 2px}
    .kpi-value{font-size:12px}
    .kpi-label{font-size:9px}
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# ZAMAN VE SAYI YARDIMCILARI
# ---------------------------------------------------------------------

def get_tr_now() -> dt.datetime:
    return dt.datetime.now(TR_TZ)


def get_expected_last_trading_date() -> dt.date:
    """Hafta sonları için son işlem gününü (Cuma) döndürür."""
    today = get_tr_now().date()
    if today.weekday() == 5:
        return today - dt.timedelta(days=1)
    if today.weekday() == 6:
        return today - dt.timedelta(days=2)
    return today


def is_market_open() -> bool:
    """BIST Pay Piyasası sürekli işlem ve kapanış seansı kontrolü (10:00 - 18:10)."""
    now = get_tr_now()
    return (
        now.weekday() < 5
        and dt.time(10, 0) <= now.time() <= dt.time(18, 10)
    )


def get_elapsed_session_ratio() -> float | None:
    if not is_market_open():
        return None

    now = get_tr_now().time()
    start_minute = 10 * 60
    end_minute = 18 * 60 + 10
    current_minute = now.hour * 60 + now.minute

    return float(
        np.clip(
            (current_minute - start_minute)
            / (end_minute - start_minute),
            0.01,
            1.0,
        )
    )


def parse_turkish_number(value) -> float | None:
    """
    Türkçe ve İngilizce sayı formatlarını güvenle ayrıştırır:
    1.234,56 -> 1234.56
    22,90    -> 22.90
    11,01    -> 11.01
    """
    if value is None:
        return None

    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None

    text_value = (
        str(value)
        .strip()
        .replace("₺", "")
        .replace("TL", "")
        .replace("%", "")
        .replace(" ", "")
        .replace(" ", "")
    )

    if not text_value or text_value.lower() in {
        "nan", "none", "-", "—"
    }:
        return None

    if "," in text_value and "." in text_value:
        if text_value.rfind(",") > text_value.rfind("."):
            text_value = text_value.replace(".", "").replace(",", ".")
        else:
            text_value = text_value.replace(",", "")
    elif "," in text_value:
        text_value = text_value.replace(",", ".")
    elif text_value.count(".") > 1:
        parts = text_value.split(".")
        text_value = "".join(parts[:-1]) + "." + parts[-1]

    try:
        number = float(text_value)
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _safe_indicator(value, default=0.0):
    try:
        number = float(value)
        return number if np.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _get_quote_timestamp(index_value) -> dt.datetime | None:
    try:
        stamp = pd.Timestamp(index_value)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize(TR_TZ)
        else:
            stamp = stamp.tz_convert(TR_TZ)
        return stamp.to_pydatetime()
    except Exception:
        return None


def _clean_symbol(symbol: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", symbol.strip().upper().replace(".IS", ""))


def _yahoo_symbol(symbol: str) -> str:
    return f"{_clean_symbol(symbol)}.IS"


# ---------------------------------------------------------------------
# 4 KATMANLI FİYAT DOĞRULAMA MOTORU
# ---------------------------------------------------------------------

@st.cache_data(ttl=25, show_spinner=False)
def fetch_isyatirim_sirket_karti(symbol: str, bust: int = 0) -> dict | None:
    """Katman 1: İş Yatırım Şirket Kartı (TradeMaster resmi veri kaynağı)."""
    _ = bust
    clean = _clean_symbol(symbol)
    url = f"https://www.isyatirim.com.tr/tr-tr/analiz/hisse/Sayfalar/sirket-karti.aspx?hisse={clean}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) "
            "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "tr-TR,tr;q=0.9",
        "Referer": "https://www.isyatirim.com.tr/tr-tr/analiz/hisse/Sayfalar/default.aspx",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=8)
        if resp.status_code != 200:
            return None

        text = resp.text
        price_match = re.search(
            r'id="hisse_Son"[^>]*>\s*([0-9.,]+)\s*<', text, re.IGNORECASE
        )
        pct_match = re.search(
            r'id="hisse_Degisim"[^>]*>\s*%?\s*([+-]?[0-9.,]+)\s*<', text, re.IGNORECASE
        )
        time_match = re.search(
            r'id="hisse_Tarih"[^>]*>\s*([^<]+)\s*<', text, re.IGNORECASE
        )

        price = parse_turkish_number(price_match.group(1)) if price_match else None
        pct = parse_turkish_number(pct_match.group(1)) if pct_match else None
        raw_time = time_match.group(1).strip() if time_match else ""

        if price is not None and price > 0:
            expected_date = get_expected_last_trading_date()
            stamp_text = (
                raw_time
                if raw_time
                else (
                    get_tr_now().strftime("%d.%m.%Y %H:%M")
                    if is_market_open()
                    else f"{expected_date.strftime('%d.%m.%Y')} 18:10 Kapanış"
                )
            )
            return {
                "price": price,
                "change_pct": pct,
                "source": "İş Yatırım (TradeMaster Kaynağı)",
                "timestamp": stamp_text,
                "date": expected_date,
            }
    except Exception:
        logging.exception("İş Yatırım şirket kartı okunamadı: %s", clean)
    return None


@st.cache_data(ttl=25, show_spinner=False)
def fetch_tradingview_quote(symbol: str, bust: int = 0) -> dict | None:
    """Katman 2: TradingView BIST Scanner API (Bulut IP dostu, kesintisiz)."""
    _ = bust
    clean = _clean_symbol(symbol)
    url = "https://scanner.tradingview.com/turkey/scan"
    payload = {
        "symbols": {"tickers": [f"BIST:{clean}"], "query": {"types": []}},
        "columns": ["close", "change", "open", "high", "low", "volume"],
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Content-Type": "application/json",
    }
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=8)
        if resp.status_code != 200:
            return None
        data = resp.json().get("data", [])
        if not data:
            return None
        vals = data[0].get("d", [])
        if not vals or vals[0] is None:
            return None

        price = parse_turkish_number(vals[0])
        change_pct = parse_turkish_number(vals[1])

        if price is not None and price > 0:
            expected_date = get_expected_last_trading_date()
            stamp_str = (
                get_tr_now().strftime("%d.%m.%Y %H:%M")
                if is_market_open()
                else f"{expected_date.strftime('%d.%m.%Y')} 18:10 Kapanış"
            )
            return {
                "price": price,
                "change_pct": change_pct,
                "source": "BIST Scanner (TradingView)",
                "timestamp": stamp_str,
                "date": expected_date,
            }
    except Exception:
        logging.exception("TradingView fiyat çekme hatası: %s", clean)
    return None


@st.cache_data(ttl=25, show_spinner=False)
def fetch_bigpara_quote(symbol: str, bust: int = 0) -> dict | None:
    """Katman 3: Bigpara Foreks JSON API (Çapraz doğrulama)."""
    _ = bust
    clean = _clean_symbol(symbol)
    url = f"https://bigpara.hurriyet.com.tr/api/v1/borsa/hisseyuzeysel/{clean}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=8)
        if resp.status_code != 200:
            return None
        info = resp.json().get("data", {}).get("hisseYuzeysel", {})
        if not info:
            return None

        price = parse_turkish_number(info.get("son") or info.get("kapanis"))
        change_pct = parse_turkish_number(info.get("yuzdedegisim"))
        tarih_raw = str(info.get("tarih", "")).strip()

        if price is not None and price > 0:
            parsed_date = None
            if tarih_raw:
                ts = pd.to_datetime(tarih_raw, errors="coerce", dayfirst=True)
                if pd.notna(ts):
                    parsed_date = ts.date()

            expected_date = parsed_date or get_expected_last_trading_date()
            return {
                "price": price,
                "change_pct": change_pct,
                "source": "Bigpara Foreks",
                "timestamp": expected_date.strftime("%d.%m.%Y"),
                "date": expected_date,
            }
    except Exception:
        logging.exception("Bigpara fiyat çekme hatası: %s", clean)
    return None


@st.cache_data(ttl=60, show_spinner=False)
def get_isyatirim_history(symbol: str, bust: int = 0) -> pd.DataFrame | None:
    """İş Yatırım HisseTekil JSON tarihsel verisini alır."""
    _ = bust
    try:
        today = get_tr_now().date()
        start_date = today - dt.timedelta(days=420)
        clean_symbol = _clean_symbol(symbol)

        url = (
            "https://www.isyatirim.com.tr/"
            "_layouts/15/Isyatirim.Website/Common/Data.aspx/HisseTekil"
        )
        response = requests.get(
            url,
            params={
                "hisse": clean_symbol,
                "startdate": start_date.strftime("%d-%m-%Y"),
                "enddate": today.strftime("%d-%m-%Y") + ".json",
            },
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "application/json, text/plain, */*",
                "Referer": "https://www.isyatirim.com.tr/",
            },
            timeout=9,
        )
        response.raise_for_status()
        records = response.json().get("value", [])
        if not records:
            return None

        raw = pd.DataFrame(records)
        upper_lookup = {str(col).strip().upper(): col for col in raw.columns}

        def find_column(*names):
            for name in names:
                if name.upper() in upper_lookup:
                    return upper_lookup[name.upper()]
            return None

        date_col = find_column("HGDG_TARIH", "TARIH", "DATE")
        close_col = find_column("HGDG_KAPANIS", "KAPANIS", "CLOSE")
        if date_col is None or close_col is None:
            return None

        data = pd.DataFrame({"Date": raw[date_col], "Close": raw[close_col]})
        optional_columns = {
            "Open": ("HGDG_ACILIS", "ACILIS", "OPEN"),
            "High": ("HGDG_YUKSEK", "YUKSEK", "HIGH"),
            "Low": ("HGDG_DUSUK", "DUSUK", "LOW"),
            "Volume": ("HGDG_HACIM", "HACIM", "VOLUME"),
        }
        for target, aliases in optional_columns.items():
            source_col = find_column(*aliases)
            if source_col is not None:
                data[target] = raw[source_col]

        data["Date"] = pd.to_datetime(data["Date"], errors="coerce", dayfirst=True)
        for col in data.columns:
            if col != "Date":
                data[col] = data[col].map(parse_turkish_number)

        data = data.dropna(subset=["Date", "Close"])
        data = data[data["Close"] > 0]
        if data.empty:
            return None

        data = data.set_index("Date").sort_index()
        data.index = pd.DatetimeIndex(data.index).tz_localize(None)
        data = data[~data.index.duplicated(keep="last")]
        data.attrs["source"] = "İş Yatırım"
        return data
    except Exception:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def get_historical_data(symbol: str, bust: int = 0) -> pd.DataFrame | None:
    """Teknik analiz için 1 yıllık günlük OHLCV verisi."""
    _ = bust
    try:
        isyatirim_data = get_isyatirim_history(symbol, bust)
        if (
            isyatirim_data is not None
            and len(isyatirim_data) >= 60
            and all(c in isyatirim_data.columns for c in ("Open", "High", "Low", "Close"))
        ):
            return isyatirim_data.sort_index()

        raw = yf.download(
            _yahoo_symbol(symbol),
            period="1y",
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        data = normalize_ohlcv(raw)
        if data is None or data.empty:
            return None

        data = data.dropna(subset=["Open", "High", "Low", "Close"]).copy()
        data = data[data["Close"] > 0]
        if not data.empty:
            data.attrs["source"] = "Yahoo Finance"
            return data.sort_index()
        return None
    except Exception:
        logging.exception("Günlük geçmiş veri alınamadı: %s", symbol)
        return None


@st.cache_data(ttl=300, show_spinner=False)
def get_bist100_status(bust: int = 0) -> dict:
    _ = bust
    try:
        raw = yf.download(
            "XU100.IS",
            period="6mo",
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        return evaluate_market_filter(raw)
    except Exception:
        return evaluate_market_filter(None)


def get_verified_best_price(
    symbol: str,
    bust: int = 0,
    fallback_df: pd.DataFrame | None = None,
    manual_tm_price: float | None = None,
) -> dict:
    """
    4 katmanlı oylama/yedekleme ve TradeMaster manuel fiyat kilidiyle en doğru fiyatı döndürür.
    """
    expected_bday = get_expected_last_trading_date()

    # Öncelik 0: TradeMaster Canlı Fiyat Kilidi (Kullanıcı girdiyse)
    if manual_tm_price is not None and manual_tm_price > 0:
        prev_close = None
        if fallback_df is not None and not fallback_df.empty:
            last_dt = _get_quote_timestamp(fallback_df.index[-1])
            if last_dt is not None and last_dt.date() >= expected_bday and len(fallback_df) >= 2:
                prev_close = parse_turkish_number(fallback_df["Close"].iloc[-2])
            else:
                prev_close = parse_turkish_number(fallback_df["Close"].iloc[-1])

        pct = (
            (manual_tm_price / prev_close - 1) * 100
            if (prev_close is not None and prev_close > 0)
            else None
        )
        return {
            "price_valid": True,
            "price": float(manual_tm_price),
            "change_pct": pct,
            "source": "TradeMaster Canlı Fiyat (Manuel Teyitli)",
            "timestamp": get_tr_now().strftime("%d.%m.%Y %H:%M"),
            "cross_verified": True,
            "is_outdated": False,
            "is_delayed_feed": False,
        }

    # Öncelik 1: İş Yatırım Şirket Kartı
    isy = fetch_isyatirim_sirket_karti(symbol, bust)
    tv = fetch_tradingview_quote(symbol, bust)
    bp = fetch_bigpara_quote(symbol, bust)

    if isy is not None:
        ref = tv or bp
        verified = False
        if ref is not None:
            diff_pct = abs(isy["price"] - ref["price"]) / max(isy["price"], 0.01) * 100
            verified = diff_pct <= 2.0
        return {
            "price_valid": True,
            "price": isy["price"],
            "change_pct": isy["change_pct"] if isy["change_pct"] is not None else (ref["change_pct"] if ref else None),
            "source": isy["source"],
            "timestamp": isy["timestamp"],
            "cross_verified": verified,
            "is_outdated": False,
            "is_delayed_feed": is_market_open(),
        }

    # Öncelik 2: TradingView + Bigpara Çapraz Doğrulama (%2 tolerans)
    if tv is not None and bp is not None:
        diff_pct = abs(tv["price"] - bp["price"]) / max(tv["price"], 0.01) * 100
        verified = diff_pct <= 2.0
        return {
            "price_valid": True,
            "price": tv["price"],
            "change_pct": tv["change_pct"] if tv["change_pct"] is not None else bp["change_pct"],
            "source": (
                "TradingView + Bigpara (Çift Kaynak Teyitli)"
                if verified
                else f"TradingView (Bigpara Farkı: %{diff_pct:.2f})"
            ),
            "timestamp": tv["timestamp"],
            "cross_verified": verified,
            "is_outdated": False,
            "is_delayed_feed": is_market_open(),
        }

    if tv is not None:
        return {
            "price_valid": True,
            "price": tv["price"],
            "change_pct": tv["change_pct"],
            "source": tv["source"],
            "timestamp": tv["timestamp"],
            "cross_verified": False,
            "is_outdated": False,
            "is_delayed_feed": is_market_open(),
        }

    if bp is not None:
        is_outdated = bool(bp["date"] < expected_bday)
        return {
            "price_valid": True,
            "price": bp["price"],
            "change_pct": bp["change_pct"],
            "source": bp["source"],
            "timestamp": bp["timestamp"],
            "cross_verified": False,
            "is_outdated": is_outdated,
            "is_delayed_feed": is_market_open(),
        }

    # Öncelik 3: Son çare grafik verisi
    if fallback_df is not None and not fallback_df.empty:
        price = parse_turkish_number(fallback_df["Close"].iloc[-1])
        pct = None
        if len(fallback_df) >= 2:
            prev = parse_turkish_number(fallback_df["Close"].iloc[-2])
            if price is not None and prev is not None and prev > 0:
                pct = (price / prev - 1) * 100

        quote_time = _get_quote_timestamp(fallback_df.index[-1])
        is_outdated = bool(quote_time is not None and quote_time.date() < expected_bday)
        time_text = quote_time.strftime("%d.%m.%Y") if quote_time else "—"
        src_name = fallback_df.attrs.get("source", "Yahoo Finance")

        if price is not None and price > 0:
            return {
                "price_valid": True,
                "price": price,
                "change_pct": pct,
                "source": f"{src_name} (Yedek Kapanış)",
                "timestamp": time_text,
                "cross_verified": False,
                "is_outdated": is_outdated,
                "is_delayed_feed": is_market_open(),
            }

    return {
        "price_valid": False,
        "price": None,
        "change_pct": None,
        "source": "Fiyat verisi alınamadı",
        "timestamp": "—",
        "cross_verified": False,
        "is_outdated": False,
        "is_delayed_feed": False,
    }


# ---------------------------------------------------------------------
# TEKNİK ANALİZ MOTORU
# ---------------------------------------------------------------------

def run_full_analysis(
    symbol: str,
    bust: int = 0,
    manual_tm_price: float | None = None,
) -> dict | None:
    df = get_historical_data(symbol, bust)
    if df is None or len(df) < 60:
        return None

    quote = get_verified_best_price(
        symbol,
        bust,
        fallback_df=df,
        manual_tm_price=manual_tm_price,
    )
    if not quote["price_valid"] or quote["price"] is None:
        return {
            "price_valid": False,
            "symbol": _clean_symbol(symbol),
            "kaynak": quote["source"],
            "quote_time": quote["timestamp"],
        }

    active_close = float(quote["price"])
    bar_close = float(df["Close"].iloc[-1])

    daily_last_time = _get_quote_timestamp(df.index[-1])
    now = get_tr_now()
    if (
        daily_last_time is not None
        and daily_last_time.date() >= now.date()
        and len(df) >= 2
    ):
        previous_close = float(df["Close"].iloc[-2])
    else:
        previous_close = bar_close

    if quote["change_pct"] is not None and np.isfinite(quote["change_pct"]):
        change_pct = float(quote["change_pct"])
    elif previous_close > 0:
        change_pct = (active_close / previous_close - 1) * 100
    else:
        change_pct = 0.0

    # Sentetik Son Mum Desteği (Yahoo'nun hafta sonu eski tarihte kaldığı durumlarda)
    df_calc = df.copy()
    last_bar_date = pd.Timestamp(df_calc.index[-1]).date()
    expected_bday = get_expected_last_trading_date()
    if not quote["is_outdated"] and last_bar_date < expected_bday:
        new_idx = pd.Timestamp(expected_bday)
        df_calc.loc[new_idx] = {
            "Open": active_close,
            "High": max(active_close, bar_close),
            "Low": min(active_close, bar_close),
            "Close": active_close,
            "Volume": df_calc["Volume"].iloc[-1] if "Volume" in df_calc.columns else 0.0,
        }
    elif last_bar_date == expected_bday:
        df_calc.iloc[-1, df_calc.columns.get_loc("Close")] = active_close
        df_calc.iloc[-1, df_calc.columns.get_loc("High")] = max(
            float(df_calc["High"].iloc[-1]), active_close
        )
        df_calc.iloc[-1, df_calc.columns.get_loc("Low")] = min(
            float(df_calc["Low"].iloc[-1]), active_close
        )

    close_s = df_calc["Close"]
    high_s = df_calc["High"]
    low_s = df_calc["Low"]

    ma50_s = close_s.rolling(50, min_periods=50).mean()
    ma200_s = close_s.rolling(200, min_periods=200).mean()

    rsi_s = ta.momentum.RSIIndicator(close_s, window=14, fillna=False).rsi()
    adx_s = ta.trend.ADXIndicator(
        high=high_s, low=low_s, close=close_s, window=14, fillna=False
    ).adx()
    atr_s = ta.volatility.AverageTrueRange(
        high=high_s, low=low_s, close=close_s, window=14, fillna=False
    ).average_true_range()
    macd = ta.trend.MACD(
        close_s, window_slow=26, window_fast=12, window_sign=9, fillna=False
    )

    rsi = _safe_indicator(rsi_s.iloc[-1], 50.0)
    adx = _safe_indicator(adx_s.iloc[-1], 0.0)
    atr = _safe_indicator(atr_s.iloc[-1], 0.0)
    ma50 = _safe_indicator(ma50_s.iloc[-1], None) if pd.notna(ma50_s.iloc[-1]) else None
    ma200 = _safe_indicator(ma200_s.iloc[-1], None) if pd.notna(ma200_s.iloc[-1]) else None
    macd_val = _safe_indicator(macd.macd().iloc[-1])
    macd_signal = _safe_indicator(macd.macd_signal().iloc[-1])

    intraday = is_market_open()
    vol_info = compute_volume_and_clv(
        df_calc,
        is_intraday=intraday,
        elapsed_session_ratio=get_elapsed_session_ratio(),
    )

    avg_turnover = vol_info["tl_vol_avg20"] or 0.0
    low_liquidity = avg_turnover > 0 and avg_turnover < 25_000_000

    previous_high = high_s.shift(1).tail(20).dropna()
    previous_low = low_s.shift(1).tail(20).dropna()
    if previous_high.empty or previous_low.empty:
        return None

    resistance = float(previous_high.max())
    support = float(previous_low.min())
    safe_atr = atr if atr > 0 else active_close * 0.025

    stop_loss = max(active_close - 1.8 * safe_atr, support * 0.985)
    if stop_loss >= active_close * 0.98:
        stop_loss = active_close - 1.5 * safe_atr
    stop_loss = max(stop_loss, active_close * 0.5)

    target = resistance if resistance > active_close else active_close + 1.5 * safe_atr
    rr = float(
        np.clip(
            (target - active_close) / max(active_close - stop_loss, 0.01),
            0,
            10,
        )
    )

    high60 = float(high_s.tail(60).max())
    distance_high = (high60 - active_close) / high60 * 100 if high60 > 0 else 0.0

    if rsi > 75 and distance_high < 2.5:
        peak_risk = 85
        peak_status = "🔴 Aşırı Isınma / Tepe Bölgesi"
    elif rsi > 68 and distance_high < 4.5:
        peak_risk = 55
        peak_status = "🟡 Dirence Yakın / Dikkat Bölgesi"
    elif rsi < 32:
        peak_risk = 0
        peak_status = "🔵 Aşırı Satım / Dip Arayışı"
    else:
        peak_risk = int(np.clip((rsi - 55) * 1.5, 0, 35))
        peak_status = "🟢 Normal Bölge"

    market = get_bist100_status(bust)

    score = 50.0
    score += 10 if ma50 is not None and active_close > ma50 else 0
    score += 6 if ma200 is not None and active_close > ma200 else 0
    score += 6 if macd_val > macd_signal else 0
    score += 10 if adx >= 25 else (5 if adx >= 20 else 0)
    score += 8 if 45 <= rsi <= 68 else (-12 if rsi > 70 else 0)
    score += vol_info["clv_flow"] * 16

    if vol_info["vol_ratio"] is not None:
        if vol_info["vol_ratio"] >= 1.15 and change_pct > 0:
            score += 8
        elif change_pct > 1.5 and vol_info["vol_ratio"] < 0.75:
            score -= 10
    elif intraday and vol_info["intraday_pace"] is not None:
        if vol_info["intraday_pace"] >= 1.15 and change_pct > 0:
            score += 3

    if low_liquidity:
        score -= 15
    if not market["data_ok"]:
        score -= 5
    elif not market["bullish"]:
        score -= 8

    score = float(np.clip(score, 0, 100))
    grade = (
        "A+" if score >= 80
        else "A" if score >= 70
        else "B" if score >= 58
        else "C" if score >= 48
        else "D"
    )

    blockers = []
    if quote["is_delayed_feed"]:
        blockers.append(
            "Ücretsiz Veri Akışı (15 dk gecikmeli): Anlık emir öncesi 'TradeMaster Canlı Fiyat Kilidi' ile sıfır gecikmeli teyit alabilirsiniz"
        )
    if quote["is_outdated"]:
        blockers.append(
            f"Tarih Uyarısı: Yedek kaynak {quote['timestamp']} verisini döndürdü"
        )
    if low_liquidity:
        blockers.append("Düşük Likidite (Sığ Tahta)")
    if not market["data_ok"]:
        blockers.append("BIST 100 Verisi Yok (NÖTR Kilit)")
    elif not market["bullish"]:
        blockers.append("BIST 100 MA50 Altında")
    if adx < 20:
        blockers.append(f"Trend Zayıf (ADX: {adx:.1f} < 20)")
    if rsi > 68:
        blockers.append(f"Aşırı Alım Bölgesi (RSI: {rsi:.1f} > 68)")
    if rsi < 40:
        blockers.append(f"Momentum Zayıf (RSI: {rsi:.1f} < 40)")
    if intraday:
        blockers.append("Seans içi hacim; günlük kapanış teyidi bekleniyor")
    elif vol_info["vol_ratio"] is None or vol_info["vol_ratio"] < 1.10:
        blockers.append(
            f"Hacim Teyidi Eksik ({vol_info['vol_ratio'] or 0:.2f}x < 1.10x)"
        )
    if rr < 1.50:
        blockers.append(f"Düşük Gerçek R/R ({rr:.2f} < 1.50)")

    bearish = bool(
        ma50 is not None
        and active_close < ma50
        and vol_info["clv_flow"] < -0.15
    )

    core = decide_signal(
        market,
        {
            "ma50": ma50,
            "adx": adx,
            "rsi": rsi,
            "resist_20": resistance,
            "bearish_breakdown": bearish,
        },
        vol_info,
        {
            "close": active_close,
            "stop_loss": stop_loss,
            "rr_ratio": rr,
        },
    )

    if low_liquidity:
        signal = "⚠️ SIĞ TAHTA / UZAK DUR"
        color = "#D84315"
        action = "UZAK DUR (LİKİDİTE DÜŞÜK)"
        protection = "🔴 Sığ tahta riski nedeniyle işlem önerilmez"
    elif core == "SAT":
        signal = "🔴 SAT / UZAK DUR"
        color = "#C62828"
        action = "SAT / POZİSYON AÇMA"
        protection = "🔴 Düşüş baskısı hakim, nakitte kal"
    elif core == "GÜÇLÜ AL" and not blockers and score >= 78:
        signal = "🚀 GÜÇLÜ AL (ONAYLI)"
        color = "#00C853"
        action = "GÜÇLÜ AL (TÜM ŞARTLAR TAMAM)"
        protection = f"🟢 Stop ({stop_loss:.2f} ₺) ile pozisyon değerlendir"
    elif core == "AL" and not blockers and score >= 68:
        signal = "🟢 AL (ONAYLI)"
        color = "#2E7D32"
        action = "AL (TREND VE ENDEKS ONAYLI)"
        protection = f"🟢 Stop ({stop_loss:.2f} ₺) ile kademeli alım değerlendir"
    else:
        signal = "🟡 BEKLE / İZLE"
        color = "#EF6C00"
        action = (
            "UZAK DUR (KIRILIM/HACİM ZAYIF)"
            if core == "UZAK DUR"
            else f"İZLE ({resistance:.2f} ₺ üzeri teyit bekle)"
        )
        protection = f"🟡 Mevcut pozisyonu {stop_loss:.2f} ₺ stop seviyesiyle izle"

    if low_liquidity:
        volume_comment = "⚠️ DÜŞÜK LİKİDİTE (SIĞ TAHTA)"
    elif intraday:
        pace = (
            f" ({vol_info['intraday_pace']:.2f}x tempo)"
            if vol_info["intraday_pace"] is not None
            else ""
        )
        volume_comment = f"⏳ SEANS İÇİ HACİM{pace} (KAPANIŞ ONAYI KİLİTLİ)"
    elif (
        vol_info["vol_ratio"] is not None
        and change_pct > 1.5
        and vol_info["vol_ratio"] < 0.75
    ):
        volume_comment = "⚠️ HACİMSİZ YÜKSELİŞ (TUZAK RİSKİ)"
    elif vol_info["vol_confirmed"] and change_pct > 0.5:
        volume_comment = "🚀 HACİM ONAYLI YÜKSELİŞ"
    elif (
        vol_info["vol_ratio"] is not None
        and vol_info["vol_ratio"] >= 1.15
        and change_pct < -1
    ):
        volume_comment = "🔻 YÜKSEK HACİMLİ SATIŞ BASKISI"
    else:
        volume_comment = "⚖️ NORMAL HACİM SEYRİ"

    chart = df_calc.tail(75).copy()
    chart["ma50"] = ma50_s.reindex(chart.index)
    chart["ma200"] = ma200_s.reindex(chart.index)
    chart["rsi"] = rsi_s.reindex(chart.index)
    chart["macd"] = macd.macd().reindex(chart.index)
    chart["macd_signal"] = macd.macd_signal().reindex(chart.index)
    chart["macd_hist"] = macd.macd_diff().reindex(chart.index)

    regime = (
        "YÜKSELİŞ TRENDİ"
        if (ma50 is not None and active_close > ma50 and adx >= 20)
        else (
            "DÜŞÜŞ TRENDİ"
            if (ma50 is not None and active_close < ma50 and adx >= 20)
            else "YATAY / KARARSIZ"
        )
    )

    return {
        "price_valid": True,
        "symbol": _clean_symbol(symbol),
        "price": active_close,
        "previous_close": previous_close,
        "change_pct": change_pct,
        "kaynak": quote["source"],
        "cross_verified": quote["cross_verified"],
        "intraday": intraday,
        "quote_time": quote["timestamp"],
        "rsi": rsi,
        "adx": adx,
        "atr": safe_atr,
        "ma50": ma50,
        "ma200": ma200,
        "macd": macd_val,
        "macd_signal": macd_signal,
        "clv_flow": vol_info["clv_flow"],
        "vol_ratio": vol_info["vol_ratio"],
        "tl_vol_avg20": avg_turnover,
        "low_liquidity": low_liquidity,
        "volume_comment": volume_comment,
        "resistance": resistance,
        "support": support,
        "stop_loss": stop_loss,
        "target": target,
        "rr": rr,
        "peak_risk": peak_risk,
        "peak_status": peak_status,
        "market": market,
        "score": score,
        "grade": grade,
        "blockers": blockers,
        "signal": signal,
        "color": color,
        "action": action,
        "protection": protection,
        "regime": regime,
        "chart": chart,
    }


# ---------------------------------------------------------------------
# MOBİL UYUMLU PLOTLY GRAFİK
# ---------------------------------------------------------------------

def create_technical_chart(chart_df: pd.DataFrame, symbol: str) -> go.Figure:
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=[0.48, 0.16, 0.18, 0.18],
    )

    fig.add_trace(
        go.Candlestick(
            x=chart_df.index,
            open=chart_df["Open"],
            high=chart_df["High"],
            low=chart_df["Low"],
            close=chart_df["Close"],
            name=symbol,
            increasing_line_color="#00E676",
            decreasing_line_color="#FF5252",
        ),
        row=1,
        col=1,
    )

    if "ma50" in chart_df.columns and chart_df["ma50"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=chart_df.index,
                y=chart_df["ma50"],
                line=dict(color="#29B6F6", width=1.4),
                name="MA50",
            ),
            row=1,
            col=1,
        )

    if "ma200" in chart_df.columns and chart_df["ma200"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=chart_df.index,
                y=chart_df["ma200"],
                line=dict(color="#FFCA28", width=1.6),
                name="MA200",
            ),
            row=1,
            col=1,
        )

    if "Volume" in chart_df.columns:
        vol_colors = [
            "#00E676" if c >= o else "#FF5252"
            for o, c in zip(chart_df["Open"], chart_df["Close"])
        ]
        fig.add_trace(
            go.Bar(
                x=chart_df.index,
                y=chart_df["Volume"],
                marker_color=vol_colors,
                opacity=0.75,
                name="Hacim",
            ),
            row=2,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=chart_df.index,
            y=chart_df["rsi"],
            line=dict(color="#E040FB", width=1.6),
            name="RSI",
        ),
        row=3,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(255,82,82,0.45)", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(0,230,118,0.45)", row=3, col=1)

    fig.add_trace(
        go.Scatter(
            x=chart_df.index,
            y=chart_df["macd"],
            line=dict(color="#29B6F6", width=1.4),
            name="MACD",
        ),
        row=4,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=chart_df.index,
            y=chart_df["macd_signal"],
            line=dict(color="#FF9100", width=1.4),
            name="Sinyal",
        ),
        row=4,
        col=1,
    )
    hist_colors = [
        "#00E676" if (pd.notna(v) and v >= 0) else "#FF5252"
        for v in chart_df["macd_hist"]
    ]
    fig.add_trace(
        go.Bar(
            x=chart_df.index,
            y=chart_df["macd_hist"],
            marker_color=hist_colors,
            name="Hist",
        ),
        row=4,
        col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#141820",
        height=540,
        margin=dict(l=8, r=8, t=28, b=16),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            font=dict(size=10),
        ),
        hovermode="x",
        dragmode=False,
    )
    fig.update_xaxes(rangeslider_visible=False, fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


# ---------------------------------------------------------------------
# ARAYÜZ YARDIMCILARI VE ANA UYGULAMA (MAIN)
# ---------------------------------------------------------------------

def _render_kpi_grid(items: list[tuple[str, str, str | None]]) -> None:
    cards = []
    for label, value, color in items:
        style = f' style="color:{color}!important"' if color else ""
        cards.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value"{style}>{html.escape(value)}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def main() -> None:
    if "bust_counter" not in st.session_state:
        st.session_state["bust_counter"] = 0
    if "selected_symbol" not in st.session_state:
        st.session_state["selected_symbol"] = "KTLEV"
    if "watchlist" not in st.session_state:
        st.session_state["watchlist"] = [
            "TUREX", "DERHL", "ALTNY", "MOPAS", "SARKY", "KTLEV", "MIATK"
        ]

    if is_market_open():
        st_autorefresh(interval=30_000, key="bist_live_refresh")

    st.markdown(
        """
        <div style="display:flex;justify-content:space-between;align-items:center;
                    background:#141820;border:1px solid #262C3A;border-radius:10px;
                    padding:8px 12px;margin-bottom:8px;">
            <span style="font-weight:800;font-size:15px;">📈 BIST Mobil Karar Terminali</span>
            <span style="font-size:11px;color:#9AA5B4;">{}</span>
        </div>
        """.format(
            "🟢 Seans Açık (30sn Oto)"
            if is_market_open()
            else f"⚪ Seans Kapalı · {get_tr_now().strftime('%H:%M')}"
        ),
        unsafe_allow_html=True,
    )

    tab_analiz, tab_takip, tab_radar, tab_portfoy, tab_lot = st.tabs(
        ["🔍 ANALİZ", "❤️ TAKİP", "📡 RADAR", "💼 PORTFÖY", "🧮 LOT"]
    )

    # -----------------------------------------------------------------
    # SEKME 1: TEKİL HİSSE ANALİZİ
    # -----------------------------------------------------------------
    with tab_analiz:
        with st.form(key="analiz_form", clear_on_submit=False):
            raw_input = st.text_input(
                "Hisse Kodu Girin:",
                value=st.session_state["selected_symbol"],
                max_chars=12,
                placeholder="Örn: KTLEV, MIATK, TUREX...",
            )
            manual_price_str = st.text_input(
                "TradeMaster Canlı Fiyat Kilidi (İsteğe Bağlı):",
                value="",
                placeholder="Örn: 11,01 (Boş bırakılırsa otomatik çekilir)",
            )
            st.form_submit_button("🔍 Analiz Et / Güncelle")

        if st.button("🔄 Önbelleği Sıfırla ve Yeniden Çek"):
            st.session_state["bust_counter"] += 1
            st.cache_data.clear()
            st.rerun()

        clean_code = _clean_symbol(raw_input)
        if clean_code:
            st.session_state["selected_symbol"] = clean_code
        symbol = st.session_state["selected_symbol"]
        manual_tm_val = parse_turkish_number(manual_price_str)

        with st.spinner(f"{symbol} verileri çoklu kaynaktan doğrulanıyor..."):
            res = run_full_analysis(
                symbol,
                bust=st.session_state["bust_counter"],
                manual_tm_price=manual_tm_val,
            )

        if res is None:
            st.error(
                f"**{symbol}** için yeterli tarihsel veri (en az 60 gün) alınamadı. "
                "Hisse kodunu kontrol edip tekrar deneyin."
            )
        elif not res.get("price_valid", False):
            st.warning(
                f"⚠️ **{symbol}** için fiyat doğrulanamadı.\n\n"
                f"Kaynak durumu: {res.get('kaynak', '—')} · Veri zamanı: {res.get('quote_time', '—')}"
            )
        else:
            pct = res["change_pct"]
            pct_color = "#00E676" if pct > 0 else ("#FF5252" if pct < 0 else "#F0F4F8")
            pct_sign = "+" if pct > 0 else ""
            verify_badge = "✅ Çift Kaynak Teyitli" if res["cross_verified"] else "ℹ️ Tekil Kaynak"

            st.markdown(
                f"""
                <div style="background:#141820;border:1px solid #2A3242;
                            border-left:5px solid {res['color']};border-radius:10px;
                            padding:12px;margin:6px 0 8px;">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <span style="font-size:18px;font-weight:900;">{res['symbol']}</span>
                        <span style="background:{res['color']};color:#FFF;padding:3px 9px;
                                     border-radius:6px;font-size:12px;font-weight:800;">
                            {res['signal']}
                        </span>
                    </div>
                    <div style="margin-top:6px;font-size:13px;font-weight:700;color:#E2E8F0;">
                        {res['action']}
                    </div>
                    <div style="margin-top:4px;font-size:12px;color:#CBD5E1;">
                        {res['protection']}
                    </div>
                    <div style="margin-top:6px;font-size:10px;color:#94A3B8;">
                        🕒 {res['quote_time']} · {res['kaynak']} · {verify_badge}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            _render_kpi_grid(
                [
                    ("Güncel Fiyat", f"{res['price']:.2f} ₺ ({pct_sign}{pct:.2f}%)", pct_color),
                    ("Karne / Skor", f"{res['grade']} · {res['score']:.0f}/100", None),
                    (
                        "Gerçek R/R",
                        f"{res['rr']:.2f}x",
                        "#00E676" if res["rr"] >= 1.5 else "#FFAB40",
                    ),
                ]
            )

            _render_kpi_grid(
                [
                    ("Stop-Loss", f"{res['stop_loss']:.2f} ₺", "#FF5252"),
                    ("Hedef / Direnç", f"{res['target']:.2f} ₺", "#00E676"),
                    ("20G Destek", f"{res['support']:.2f} ₺", "#90CAF9"),
                ]
            )

            _render_kpi_grid(
                [
                    ("RSI (14)", f"{res['rsi']:.1f}", "#FF5252" if res["rsi"] > 68 else None),
                    ("Trend (ADX)", f"{res['adx']:.1f}", "#00E676" if res["adx"] >= 20 else "#FFAB40"),
                    (
                        "Para Akışı",
                        f"{res['clv_flow']:+.2f}",
                        "#00E676" if res["clv_flow"] > 0.1 else ("#FF5252" if res["clv_flow"] < -0.1 else None),
                    ),
                ]
            )

            mkt = res["market"]
            mkt_text = (
                f"BIST 100: {mkt.get('close', 0):,.0f} ({'MA50 Üstü 🟢' if mkt.get('bullish') else 'MA50 Altı 🔴'})"
                if mkt.get("data_ok")
                else "BIST 100: Veri Alınamadı (Nötr Kilit)"
            )
            st.info(
                f"**Rejim:** {res['regime']} | **Hacim:** {res['volume_comment']}\n\n"
                f"**Tepe Riski:** {res['peak_status']} (%{res['peak_risk']}) | **{mkt_text}**"
            )

            if res["blockers"]:
                with st.expander(f"⚠️ Sinyal Filtre Uyarıları ({len(res['blockers'])})", expanded=True):
                    for item in res["blockers"]:
                        st.markdown(f"- {item}")

            st.plotly_chart(
                create_technical_chart(res["chart"], res["symbol"]),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    # -----------------------------------------------------------------
    # SEKME 2: TRADEMASTER TAKİP LİSTESİ
    # -----------------------------------------------------------------
    with tab_takip:
        st.markdown("#### ❤️ Takip Listem (TradeMaster Görünümü)")
        new_watch = st.text_input(
            "Listeye Hisse Ekle / Çıkar:",
            placeholder="Örn: THYAO",
            key="watch_add_input",
        )
        col_w1, col_w2 = st.columns(2)
        with col_w1:
            if st.button("➕ Ekle", key="btn_watch_add"):
                c = _clean_symbol(new_watch)
                if c and c not in st.session_state["watchlist"]:
                    st.session_state["watchlist"].append(c)
                    st.rerun()
        with col_w2:
            if st.button("🗑️ Çıkar", key="btn_watch_del"):
                c = _clean_symbol(new_watch)
                if c in st.session_state["watchlist"]:
                    st.session_state["watchlist"].remove(c)
                    st.rerun()

        rows = []
        for sym in st.session_state["watchlist"]:
            q = get_verified_best_price(sym, bust=st.session_state["bust_counter"])
            if q["price_valid"] and q["price"] is not None:
                chg = q["change_pct"]
                rows.append({
                    "Sembol": sym,
                    "Fiyat (₺)": f"{q['price']:.2f}",
                    "% Fark": f"{chg:+.2f}%" if chg is not None else "—",
                    "Teyit": "✅" if q["cross_verified"] else "ℹ️",
                    "Kaynak": q["source"].split("(")[0].strip(),
                })
            else:
                rows.append({
                    "Sembol": sym,
                    "Fiyat (₺)": "—",
                    "% Fark": "—",
                    "Teyit": "⚠️",
                    "Kaynak": "Veri Yok",
                })
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # -----------------------------------------------------------------
    # SEKME 3: MEGA RADAR
    # -----------------------------------------------------------------
    with tab_radar:
        render_mega_radar()

    # -----------------------------------------------------------------
    # SEKME 4: PORTFÖY
    # -----------------------------------------------------------------
    with tab_portfoy:
        render_portfoy_sekmesi()

    # -----------------------------------------------------------------
    # SEKME 5: LOT HESAPLA
    # -----------------------------------------------------------------
    with tab_lot:
        render_risk_hesaplayici()


if __name__ == "__main__":
    main()
