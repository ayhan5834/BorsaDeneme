# -*- coding: utf-8 -*-
"""
BIST Mobil Karar Terminali
- Güncel fiyatın zaman damgasını kontrol eder.
- Doğrulanmamış fiyatı "anlık" olarak göstermez.
- Piyasa kapalıyken son günlük kapanışı kullanır.
- Canlı fiyat doğrulanamadığında AL/SAT sinyalini kilitler.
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


def is_market_open() -> bool:
    """
    BIST pay piyasası sürekli işlem aralığı için yaklaşık kontrol.
    Resmî tatil takvimi ayrıca doğrulanmadığından canlı fiyatın kendisi
    de mutlaka zaman damgası kontrolünden geçirilir.
    """
    now = get_tr_now()
    return (
        now.weekday() < 5
        and dt.time(10, 0) <= now.time() < dt.time(18, 0)
    )


def get_elapsed_session_ratio() -> float | None:
    if not is_market_open():
        return None

    now = get_tr_now().time()
    start_minute = 10 * 60
    end_minute = 18 * 60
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
    Güvenli sayı ayrıştırma:
    1.234,56 -> 1234.56
    1,234.56 -> 1234.56
    22,90    -> 22.90
    22.90    -> 22.90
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
        .replace("\u00a0", "")
        .replace(" ", "")
    )

    if not text_value or text_value.lower() in {
        "nan", "none", "-", "—"
    }:
        return None

    # Binlik ve ondalık ayırıcı birlikteyse son görülen ayırıcı
    # ondalık ayırıcı kabul edilir.
    if "," in text_value and "." in text_value:
        if text_value.rfind(",") > text_value.rfind("."):
            text_value = (
                text_value.replace(".", "").replace(",", ".")
            )
        else:
            text_value = text_value.replace(",", "")

    elif "," in text_value:
        text_value = text_value.replace(",", ".")

    # Birden fazla nokta varsa son nokta ondalık kabul edilir.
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
    """Yahoo mum zamanını Türkiye saatine çevirir."""
    try:
        stamp = pd.Timestamp(index_value)

        if stamp.tzinfo is None:
            # Yahoo normalde zaman dilimli indeks döndürür.
            # Zaman dilimi yoksa borsa yerel saati varsayılır.
            stamp = stamp.tz_localize(TR_TZ)
        else:
            stamp = stamp.tz_convert(TR_TZ)

        return stamp.to_pydatetime()
    except Exception:
        return None


def _clean_symbol(symbol: str) -> str:
    return symbol.strip().upper().replace(".IS", "")


def _yahoo_symbol(symbol: str) -> str:
    clean = _clean_symbol(symbol)
    return f"{clean}.IS"


# ---------------------------------------------------------------------
# VERİ ÇEKME
# ---------------------------------------------------------------------

@st.cache_data(ttl=20, show_spinner=False)
def get_yahoo_intraday(
    symbol: str,
    bust: int = 0,
) -> pd.DataFrame | None:
    """Yahoo 1 dakikalık mumları getirir."""
    _ = bust

    try:
        raw = yf.download(
            symbol,
            period="1d",
            interval="1m",
            auto_adjust=False,
            progress=False,
            threads=False,
            prepost=False,
        )

        data = normalize_ohlcv(raw)
        if data is None or data.empty:
            return None

        data = data.dropna(subset=["Close"]).copy()
        data = data[data["Close"] > 0]

        if data.empty:
            return None

        return data.sort_index()

    except Exception:
        logging.exception(
            "Yahoo 1 dakikalık veri alınamadı: %s", symbol
        )
        return None



@st.cache_data(ttl=300, show_spinner=False)
def get_isyatirim_history(
    symbol: str,
    bust: int = 0,
) -> pd.DataFrame | None:
    """
    İş Yatırım'ın tarihsel günlük verisini alır.
    Bu kaynak Yahoo'nun geride kalabildiği günlerde son kapanışı
    ve OHLC barını tamamlamak için öncelikli kullanılır.
    """
    _ = bust
    try:
        today = get_tr_now().date()
        start_date = today - dt.timedelta(days=420)

        start_text = start_date.strftime("%d-%m-%Y")
        end_text = today.strftime("%d-%m-%Y")

        url = (
            "https://www.isyatirim.com.tr/"
            "_layouts/15/Isyatirim.Website/Common/Data.aspx/HisseTekil"
        )

        response = requests.get(
            url,
            params={
                "hisse": _clean_symbol(symbol),
                "startdate": start_text,
                "enddate": end_text + ".json",
            },
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "application/json, text/plain, */*",
                "Cache-Control": "no-cache",
            },
            timeout=12,
        )
        response.raise_for_status()

        payload = response.json()
        records = payload.get("value", []) if isinstance(payload, dict) else []
        if not records:
            return None

        raw = pd.DataFrame(records)
        if raw.empty:
            return None

        # İş Yatırım alan isimlerini olası yazım varyasyonlarıyla eşleştir.
        aliases = {
            "Date": ("HGDG_TARIH", "TARIH", "DATE"),
            "Open": ("HGDG_ACILIS", "ACILIS", "OPEN"),
            "High": ("HGDG_YUKSEK", "YUKSEK", "HIGH"),
            "Low": ("HGDG_DUSUK", "DUSUK", "LOW"),
            "Close": ("HGDG_KAPANIS", "KAPANIS", "CLOSE"),
            "Volume": ("HGDG_HACIM", "HACIM", "VOLUME"),
        }

        upper_lookup = {str(col).upper(): col for col in raw.columns}
        mapped = {}

        for target, candidates in aliases.items():
            found = next(
                (
                    upper_lookup[name]
                    for name in candidates
                    if name in upper_lookup
                ),
                None,
            )
            if found is not None:
                mapped[target] = raw[found]

        if "Date" not in mapped or "Close" not in mapped:
            logging.warning(
                "İş Yatırım tarihsel verisinde tarih/kapanış alanı bulunamadı. Alanlar: %s",
                list(raw.columns),
            )
            return None

        data = pd.DataFrame(mapped)
        data["Date"] = pd.to_datetime(
            data["Date"],
            errors="coerce",
            dayfirst=True,
        )

        for col in ("Open", "High", "Low", "Close", "Volume"):
            if col in data.columns:
                data[col] = data[col].map(parse_turkish_number)

        data = data.dropna(subset=["Date", "Close"]).copy()
        data = data[data["Close"] > 0]

        if data.empty:
            return None

        data = data.set_index("Date").sort_index()
        data.index = pd.DatetimeIndex(data.index).tz_localize(None)

        # Teknik göstergeler için OHLC şarttır. Kaynak bu alanları
        # döndürmediyse sentetik mum üretmek yerine Yahoo'ya dön.
        required = ["Open", "High", "Low", "Close"]
        if not all(col in data.columns for col in required):
            return None

        if "Volume" not in data.columns:
            data["Volume"] = np.nan

        data["Volume"] = pd.to_numeric(
            data["Volume"], errors="coerce"
        ).fillna(0)

        data = data[["Open", "High", "Low", "Close", "Volume"]]
        data = data.dropna(subset=["Open", "High", "Low", "Close"])

        if data.empty:
            return None

        data.attrs["source"] = "İş Yatırım tarihsel veri"
        return data

    except Exception:
        logging.exception(
            "İş Yatırım tarihsel veri alınamadı: %s", symbol
        )
        return None


@st.cache_data(ttl=60, show_spinner=False)
def get_yahoo_daily_fallback(
    symbol: str,
    bust: int = 0,
) -> pd.DataFrame | None:
    """Son günlük mumları getirir."""
    _ = bust

    # Önce İş Yatırım tarihsel kapanışını dene.
    isyatirim_data = get_isyatirim_history(symbol, bust)
    if isyatirim_data is not None and not isyatirim_data.empty:
        recent = isyatirim_data.tail(10).copy()
        recent.attrs["source"] = "İş Yatırım tarihsel veri"
        return recent

    # İş Yatırım erişilemezse Yahoo yedeği.
    try:
        raw = yf.download(
            symbol,
            period="10d",
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
        )

        data = normalize_ohlcv(raw)
        if data is None or data.empty:
            return None

        data = data.dropna(subset=["Close"]).copy()
        data = data[data["Close"] > 0]

        if data.empty:
            return None

        data = data.sort_index()
        data.attrs["source"] = "Yahoo Finance"
        return data

    except Exception:
        logging.exception(
            "Yahoo günlük veri alınamadı: %s", symbol
        )
        return None


@st.cache_data(ttl=300, show_spinner=False)
def get_historical_data(
    symbol: str,
    bust: int = 0,
) -> pd.DataFrame | None:
    """Teknik analiz için bir yıllık günlük OHLCV verisi."""
    _ = bust

    try:
        isyatirim_data = get_isyatirim_history(symbol, bust)
        if (
            isyatirim_data is not None
            and len(isyatirim_data) >= 60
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

        data = data.dropna(
            subset=["Open", "High", "Low", "Close"]
        ).copy()

        data = data[data["Close"] > 0]
        return data.sort_index() if not data.empty else None

    except Exception:
        logging.exception(
            "Günlük geçmiş veri alınamadı: %s", symbol
        )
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
        logging.exception("BIST 100 verisi alınamadı.")
        return evaluate_market_filter(None)


def get_live_price(
    symbol: str,
    bust: int = 0,
) -> tuple[
    float | None,
    float | None,
    str,
    bool,
    str,
    bool,
]:
    """
    Dönüş:
    fiyat, günlük değişim %, kaynak, canlı mı, veri zamanı, fiyat geçerli mi

    Canlı fiyat yalnızca son 1 dakikalık mum 3 dakikadan eski değilse
    canlı kabul edilir. Bu kontrol gecikmesiz veri garantisi değildir.
    """
    yf_symbol = _yahoo_symbol(symbol)
    now = get_tr_now()

    # Seans sırasında 1 dakikalık mumun zamanını kontrol et.
    if is_market_open():
        intraday = get_yahoo_intraday(yf_symbol, bust)

        if intraday is not None and not intraday.empty:
            last_row = intraday.iloc[-1]
            quote_time = _get_quote_timestamp(intraday.index[-1])

            if quote_time is not None:
                age_seconds = (now - quote_time).total_seconds()

                if 0 <= age_seconds <= 180:
                    price = parse_turkish_number(
                        last_row.get("Close")
                    )

                    daily = get_yahoo_daily_fallback(
                        yf_symbol, bust
                    )
                    previous_close = None

                    if daily is not None and not daily.empty:
                        daily_last_time = _get_quote_timestamp(
                            daily.index[-1]
                        )

                        # Günlük mum bugüne aitse önceki mum kapanışı;
                        # değilse son günlük mum kapanışı baz alınır.
                        if (
                            daily_last_time is not None
                            and daily_last_time.date() >= now.date()
                            and len(daily) >= 2
                        ):
                            previous_close = parse_turkish_number(
                                daily["Close"].iloc[-2]
                            )
                        else:
                            previous_close = parse_turkish_number(
                                daily["Close"].iloc[-1]
                            )

                    pct = None
                    if (
                        price is not None
                        and previous_close is not None
                        and previous_close > 0
                    ):
                        pct = (
                            price / previous_close - 1
                        ) * 100

                    if price is not None and price > 0:
                        return (
                            price,
                            pct,
                            "Yahoo 1 dk · zaman kontrolü başarılı",
                            True,
                            quote_time.strftime("%d.%m.%Y %H:%M:%S"),
                            True,
                        )

    # Canlı veri yoksa son günlük kapanış.
    daily = get_yahoo_daily_fallback(yf_symbol, bust)

    if daily is not None and not daily.empty:
        daily_source = daily.attrs.get("source", "Yahoo Finance")
        price = parse_turkish_number(
            daily["Close"].iloc[-1]
        )

        pct = None
        if len(daily) >= 2:
            previous_close = parse_turkish_number(
                daily["Close"].iloc[-2]
            )

            if (
                price is not None
                and previous_close is not None
                and previous_close > 0
            ):
                pct = (
                    price / previous_close - 1
                ) * 100

        quote_time = _get_quote_timestamp(daily.index[-1])
        time_text = (
            quote_time.strftime("%d.%m.%Y")
            if quote_time is not None
            else "Tarih doğrulanamadı"
        )

        if price is not None and price > 0:
            return (
                price,
                pct,
                f"Son günlük kapanış · {daily_source}",
                False,
                time_text,
                True,
            )

    return (
        None,
        None,
        "Fiyat verisi alınamadı",
        False,
        "—",
        False,
    )


# ---------------------------------------------------------------------
# TEKNİK ANALİZ
# ---------------------------------------------------------------------

def run_full_analysis(
    symbol: str,
    bust: int = 0,
) -> dict | None:

    df = get_historical_data(symbol, bust)

    if df is None or len(df) < 60:
        return None

    (
        live_price,
        live_pct,
        source,
        intraday,
        quote_time,
        price_valid,
    ) = get_live_price(symbol, bust)

    if not price_valid or live_price is None or live_price <= 0:
        return {
            "price_valid": False,
            "symbol": symbol,
            "kaynak": source,
            "quote_time": quote_time,
        }

    bar_close = float(df["Close"].iloc[-1])
    active_close = float(live_price)

    # Günlük değişimde son tamamlanmış kapanışı baz al.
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

    if (
        live_pct is not None
        and np.isfinite(live_pct)
    ):
        change_pct = float(live_pct)
    elif previous_close > 0:
        change_pct = (
            active_close / previous_close - 1
        ) * 100
    else:
        change_pct = 0.0

    last_date = (
        pd.Timestamp(df.index[-1]).strftime("%d.%m.%Y")
    )

    gap_pct = (
        abs(active_close - bar_close) / bar_close * 100
        if bar_close > 0 else 0.0
    )

    stale_warning = bool(
        not intraday and is_market_open()
    )

    close_s = df["Close"]
    high_s = df["High"]
    low_s = df["Low"]

    ma50_s = close_s.rolling(
        50, min_periods=50
    ).mean()

    ma200_s = close_s.rolling(
        200, min_periods=200
    ).mean()

    rsi_s = ta.momentum.RSIIndicator(
        close_s, window=14, fillna=False
    ).rsi()

    adx_s = ta.trend.ADXIndicator(
        high=high_s,
        low=low_s,
        close=close_s,
        window=14,
        fillna=False,
    ).adx()

    atr_s = ta.volatility.AverageTrueRange(
        high=high_s,
        low=low_s,
        close=close_s,
        window=14,
        fillna=False,
    ).average_true_range()

    macd = ta.trend.MACD(
        close_s,
        window_slow=26,
        window_fast=12,
        window_sign=9,
        fillna=False,
    )

    rsi = _safe_indicator(rsi_s.iloc[-1], 50.0)
    adx = _safe_indicator(adx_s.iloc[-1], 0.0)
    atr = _safe_indicator(atr_s.iloc[-1], 0.0)

    ma50 = (
        _safe_indicator(ma50_s.iloc[-1], None)
        if pd.notna(ma50_s.iloc[-1]) else None
    )

    ma200 = (
        _safe_indicator(ma200_s.iloc[-1], None)
        if pd.notna(ma200_s.iloc[-1]) else None
    )

    macd_val = _safe_indicator(
        macd.macd().iloc[-1]
    )
    macd_signal = _safe_indicator(
        macd.macd_signal().iloc[-1]
    )

    vol_info = compute_volume_and_clv(
        df,
        is_intraday=intraday,
        elapsed_session_ratio=get_elapsed_session_ratio(),
    )

    avg_turnover = vol_info["tl_vol_avg20"] or 0.0
    low_liquidity = (
        avg_turnover > 0
        and avg_turnover < 25_000_000
    )

    # Önceki 20 tamamlanmış mum; güncel mum direnç/desteğe katılmaz.
    previous_high = high_s.shift(1).tail(20).dropna()
    previous_low = low_s.shift(1).tail(20).dropna()

    if previous_high.empty or previous_low.empty:
        return None

    resistance = float(previous_high.max())
    support = float(previous_low.min())

    safe_atr = (
        atr if atr > 0 else active_close * 0.025
    )

    stop_loss = max(
        active_close - 1.8 * safe_atr,
        support * 0.985,
    )

    if stop_loss >= active_close * 0.98:
        stop_loss = active_close - 1.5 * safe_atr

    stop_loss = max(
        stop_loss,
        active_close * 0.5,
    )

    target = (
        resistance
        if resistance > active_close
        else active_close + 1.5 * safe_atr
    )

    rr = float(
        np.clip(
            (target - active_close)
            / max(active_close - stop_loss, 0.01),
            0,
            10,
        )
    )

    high60 = float(high_s.tail(60).max())
    distance_high = (
        (high60 - active_close) / high60 * 100
        if high60 > 0 else 0.0
    )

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
        peak_risk = int(
            np.clip((rsi - 55) * 1.5, 0, 35)
        )
        peak_status = "🟢 Normal Bölge"

    market = get_bist100_status(bust)

    score = 50.0
    score += (
        10
        if ma50 is not None and active_close > ma50
        else 0
    )
    score += (
        6
        if ma200 is not None and active_close > ma200
        else 0
    )
    score += 6 if macd_val > macd_signal else 0
    score += (
        10 if adx >= 25
        else 5 if adx >= 20
        else 0
    )
    score += (
        8 if 45 <= rsi <= 68
        else -12 if rsi > 70
        else 0
    )

    score += vol_info["clv_flow"] * 16

    if vol_info["vol_ratio"] is not None:
        if (
            vol_info["vol_ratio"] >= 1.15
            and change_pct > 0
        ):
            score += 8
        elif (
            change_pct > 1.5
            and vol_info["vol_ratio"] < 0.75
        ):
            score -= 10

    elif (
        intraday
        and vol_info["intraday_pace"] is not None
    ):
        if (
            vol_info["intraday_pace"] >= 1.15
            and change_pct > 0
        ):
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

    if low_liquidity:
        blockers.append("Düşük Likidite (Sığ Tahta)")

    if not market["data_ok"]:
        blockers.append("BIST 100 Verisi Yok (NÖTR Kilit)")
    elif not market["bullish"]:
        blockers.append("BIST 100 MA50 Altında")

    if adx < 20:
        blockers.append(
            f"Trend Zayıf (ADX: {adx:.1f} < 20)"
        )

    if rsi > 68:
        blockers.append(
            f"Aşırı Alım Bölgesi (RSI: {rsi:.1f} > 68)"
        )

    if rsi < 40:
        blockers.append(
            f"Momentum Zayıf (RSI: {rsi:.1f} < 40)"
        )

    if intraday:
        blockers.append(
            "Seans içi hacim; günlük kapanış teyidi bekleniyor"
        )
    elif (
        vol_info["vol_ratio"] is None
        or vol_info["vol_ratio"] < 1.10
    ):
        blockers.append(
            "Hacim Teyidi Eksik "
            f"({vol_info['vol_ratio'] or 0:.2f}x < 1.10x)"
        )

    if rr < 1.50:
        blockers.append(
            f"Düşük Gerçek R/R ({rr:.2f} < 1.50)"
        )

    if stale_warning:
        blockers.append(
            "Seans açık ancak güncel 1 dakikalık fiyat "
            "doğrulanamadı; AL/SAT sinyali kilitlendi."
        )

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

    # Piyasa açıkken güncel fiyat doğrulanmadıysa sinyali kilitle.
    if stale_warning:
        signal = "⚠️ CANLI FİYAT DOĞRULANAMADI"
        color = "#D84315"
        action = "AL/SAT KARARI VERİLMEDİ"
        protection = (
            "Güncel fiyat doğrulanana kadar işlem kararı üretme."
        )

    elif low_liquidity:
        signal = "⚠️ SIĞ TAHTA / UZAK DUR"
        color = "#D84315"
        action = "UZAK DUR (LİKİDİTE DÜŞÜK)"
        protection = (
            "🔴 Sığ tahta riski nedeniyle işlem önerilmez"
        )

    elif core == "SAT":
        signal = "🔴 SAT / UZAK DUR"
        color = "#C62828"
        action = "SAT / POZİSYON AÇMA"
        protection = (
            "🔴 Düşüş baskısı hakim, nakitte kal"
        )

    elif (
        core == "GÜÇLÜ AL"
        and not blockers
        and score >= 78
    ):
        signal = "🚀 GÜÇLÜ AL (ONAYLI)"
        color = "#00C853"
        action = "GÜÇLÜ AL (TÜM ŞARTLAR TAMAM)"
        protection = (
            f"🟢 Stop ({stop_loss:.2f} ₺) ile pozisyon değerlendir"
        )

    elif (
        core == "AL"
        and not blockers
        and score >= 68
    ):
        signal = "🟢 AL (ONAYLI)"
        color = "#2E7D32"
        action = "AL (TREND VE ENDEKS ONAYLI)"
        protection = (
            f"🟢 Stop ({stop_loss:.2f} ₺) ile kademeli alım değerlendir"
        )

    else:
        signal = "🟡 BEKLE / İZLE"
        color = "#EF6C00"
        action = (
            "UZAK DUR (KIRILIM/HACİM ZAYIF)"
            if core == "UZAK DUR"
            else f"İZLE ({resistance:.2f} ₺ üzeri teyit bekle)"
        )
        protection = (
            f"🟡 Mevcut pozisyonu {stop_loss:.2f} ₺ "
            "stop seviyesiyle izle"
        )

    if low_liquidity:
        volume_comment = "⚠️ DÜŞÜK LİKİDİTE (SIĞ TAHTA)"
    elif intraday:
        pace = (
            f" ({vol_info['intraday_pace']:.2f}x tempo)"
            if vol_info["intraday_pace"] is not None
            else ""
        )
        volume_comment = (
            f"⏳ SEANS İÇİ HACİM{pace} "
            "(KAPANIŞ ONAYI KİLİTLİ)"
        )
    elif (
        vol_info["vol_ratio"] is not None
        and change_pct > 1.5
        and vol_info["vol_ratio"] < 0.75
    ):
        volume_comment = (
            "⚠️ HACİMSİZ YÜKSELİŞ (TUZAK RİSKİ)"
        )
    elif (
        vol_info["vol_confirmed"]
        and change_pct > 0.5
    ):
        volume_comment = "🚀 HACİM ONAYLI YÜKSELİŞ"
    elif (
        vol_info["vol_ratio"] is not None
        and vol_info["vol_ratio"] >= 1.15
        and change_pct < -1
    ):
        volume_comment = (
            "🔻 YÜKSEK HACİMLİ SATIŞ BASKISI"
        )
    else:
        volume_comment = "⚖️ NORMAL HACİM SEYRİ"

    chart = df.tail(75).copy()
    chart["ma50"] = ma50_s.reindex(chart.index)
    chart["ma200"] = ma200_s.reindex(chart.index)
    chart["rsi"] = rsi_s.reindex(chart.index)
    chart["macd"] = macd.macd().reindex(chart.index)
    chart["macd_signal"] = (
        macd.macd_signal().reindex(chart.index)
    )
    chart["macd_hist"] = (
        macd.macd_diff().reindex(chart.index)
    )

    regime = (
        "YÜKSELİŞ TRENDİ"
        if ma50 is not None
        and active_close > ma50
        and adx >= 20
        else "YATAY / KARARSIZ REJİM"
    )

    report = (
        f"**{regime}:** 10 günlük CLV kapanış konumu "
        f"{'pozitif' if vol_info['clv_flow'] >= 0 else 'negatif'} "
        f"(Flow: {vol_info['clv_flow']:.3f}, "
        f"Karne: **{grade}**). Stop-Loss "
        f"**{stop_loss:.2f} ₺**, önceki 20 bar destek "
        f"**{support:.2f} ₺**, direnç **{resistance:.2f} ₺**, "
        f"gerçek R/R **{rr:.2f}**, hedef **{target:.2f} ₺**."
    )

    if blockers:
        report += (
            " 🛡️ **Alım engelleri:** "
            + ", ".join(blockers)
            + "."
        )

    return {
        "price_valid": True,
        "df": chart,
        "last_bar_date": last_date,
        "bar_close": bar_close,
        "stale_bar_warning": stale_warning,
        "symbol": symbol,
        "kaynak": source,
        "quote_time": quote_time,
        "is_intraday": intraday,
        "close": active_close,
        "change_pct": change_pct,
        "rsi": rsi,
        "adx": adx,
        "ma200_available": ma200 is not None,
        "score": int(round(score)),
        "grade": grade,
        "buy_pct": vol_info["clv_buy_pct"],
        "sell_pct": vol_info["clv_sell_pct"],
        "raw_resist_20": resistance,
        "stop_loss": stop_loss,
        "take_profit": target,
        "rr": rr,
        "tepe_riski": peak_risk,
        "tepe_durum": peak_status,
        "kar_koruma": protection,
        "aksiyon": action,
        "last_vol": float(df["Volume"].iloc[-1]),
        "vol_ratio": vol_info["vol_ratio"],
        "intraday_pace": vol_info["intraday_pace"],
        "avg_turnover": avg_turnover,
        "hacim_yorum": volume_comment,
        "signal": signal,
        "sig_color": color,
        "rapor": report,
        "bist_msg": market["msg"],
    }


# ---------------------------------------------------------------------
# GRAFİK
# ---------------------------------------------------------------------

def plot_mobile_chart(
    df,
    stop_val,
    resist_val,
    target_val,
    last_date,
    live_price,
    show_ma200=True,
):
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=[0.46, 0.16, 0.18, 0.20],
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Günlük fiyat",
            increasing_line_color="#00E676",
            decreasing_line_color="#FF5252",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ma50"],
            name="MA 50",
            line=dict(color="#29B6F6", width=1.4),
        ),
        row=1,
        col=1,
    )

    if show_ma200 and df["ma200"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["ma200"],
                name="MA 200",
                line=dict(color="#FFD54F", width=1.3),
            ),
            row=1,
            col=1,
        )

    for value, dash, color in [
        (stop_val, "dash", "#FF5252"),
        (resist_val, "dot", "#4FC3F7"),
        (target_val, "dash", "#00E676"),
    ]:
        fig.add_hline(
            y=value,
            line_dash=dash,
            line_color=color,
            row=1,
            col=1,
        )

    volume_colors = [
        "#00E676" if close >= open_ else "#FF5252"
        for close, open_ in zip(df["Close"], df["Open"])
    ]

    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["Volume"],
            name="Hacim",
            marker_color=volume_colors,
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["rsi"],
            name="RSI",
            line=dict(color="#E040FB", width=1.4),
        ),
        row=3,
        col=1,
    )

    fig.add_hline(
        y=68,
        line_dash="dot",
        line_color="#FF5252",
        row=3,
        col=1,
    )
    fig.add_hline(
        y=30,
        line_dash="dot",
        line_color="#00E676",
        row=3,
        col=1,
    )

    histogram_colors = [
        "#00E676" if value >= 0 else "#FF5252"
        for value in df["macd_hist"].fillna(0)
    ]

    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["macd_hist"],
            name="MACD hist",
            marker_color=histogram_colors,
        ),
        row=4,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["macd"],
            name="MACD",
            line=dict(color="#29B6F6", width=1.2),
        ),
        row=4,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["macd_signal"],
            name="Sinyal",
            line=dict(color="#FFB300", width=1.2),
        ),
        row=4,
        col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#141820",
        font=dict(color="#F0F4F8"),
        title=dict(
            text=(
                f"Son günlük bar: {last_date} | "
                f"Referans fiyat: {live_price:.2f} ₺"
            ),
            font=dict(size=11, color="#80CBC4"),
            x=0.02,
        ),
        height=680,
        margin=dict(l=5, r=5, t=42, b=60),
        xaxis_rangeslider_visible=False,
        dragmode=False,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.08,
            xanchor="center",
            x=0.5,
            font=dict(size=9),
        ),
    )

    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False,
            "responsive": True,
        },
    )


# ---------------------------------------------------------------------
# ANALİZ EKRANI
# ---------------------------------------------------------------------

def render_analysis():
    st.markdown("### 📈 BIST Mobil Karar Terminali")

    with st.form(
        key="mobil_arama_formu",
        clear_on_submit=False,
    ):
        entered = st.text_input(
            "Hisse Kodu Girin:",
            value=st.session_state.get("hisse_input", ""),
            placeholder="Örn: THYAO, ASELS, MIATK",
            key="hisse_input",
        )

        submitted = st.form_submit_button(
            "🔍 Analiz Et / Güncelle"
        )

    if submitted:
        symbol = _clean_symbol(entered)

        if not re.fullmatch(r"[A-Z0-9]{2,10}", symbol):
            st.error(
                "Geçerli bir BIST hisse kodu girin. Örnek: THYAO"
            )
        else:
            st.session_state.aktif_hisse = symbol
            st.session_state.cache_bust += 1

    if st.button(
        "🔄 Önbelleği Sıfırla ve Yeniden Çek",
        key="force_refresh",
    ):
        st.cache_data.clear()
        st.session_state.cache_bust += 1
        st.rerun()

    symbol = st.session_state.get("aktif_hisse", "")

    if not symbol:
        st.info(
            "Analiz etmek istediğiniz BIST hisse kodunu yazıp "
            "**Analiz Et / Güncelle** butonuna dokunun."
        )
        return

    with st.spinner(f"{symbol} verileri analiz ediliyor..."):
        result = run_full_analysis(
            symbol,
            st.session_state.cache_bust,
        )

    if not result:
        st.error(
            f"{symbol} için yeterli veya geçerli günlük veri alınamadı."
        )
        return

    if not result.get("price_valid", False):
        st.error(
            f"{symbol} için fiyat doğrulanamadı. "
            "Güvenilir fiyat alınamadığı için analiz ve sinyal "
            "üretimi durduruldu."
        )
        st.caption(
            f"Kaynak durumu: {result.get('kaynak', 'Bilinmiyor')} "
            f"· Veri zamanı: {result.get('quote_time', '—')}"
        )
        return

    r = result

    price_color = (
        "#00E676" if r["change_pct"] >= 0 else "#FF5252"
    )
    sign = "+" if r["change_pct"] >= 0 else ""

    st.markdown(
        f"""
<div style="
    background:#181C24;padding:12px;border-radius:12px;
    border:1px solid #262C3A;display:flex;
    justify-content:space-between;align-items:center;
    gap:8px;margin-top:6px
">
    <div>
        <div style="font-size:22px;font-weight:900;color:#FFF">
            {html.escape(r['symbol'])}
        </div>
        <div style="font-size:10px;color:#80CBC4">
            📡 {html.escape(r['kaynak'])}
        </div>
        <div style="font-size:10px;color:#9AA5B4">
            Veri zamanı: {html.escape(r['quote_time'])}
        </div>
    </div>
    <div style="text-align:right">
        <div style="font-size:22px;font-weight:900;color:#FFF">
            {r['close']:.2f} ₺
        </div>
        <div style="
            font-size:13px;font-weight:700;color:{price_color}
        ">
            {sign}{r['change_pct']:.2f}%
        </div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    if r["stale_bar_warning"]:
        st.warning(
            "Borsa açık olmasına rağmen güncel 1 dakikalık fiyat "
            "doğrulanamadı. Gösterilen fiyat son günlük kapanıştır; "
            "AL/SAT sinyali bu nedenle kilitlenmiştir."
        )

    st.caption(
        f"📅 Son günlük bar: {r['last_bar_date']} "
        f"· 🌐 Piyasa filtresi: {r['bist_msg']}"
    )

    st.markdown(
        f"""
<div style="
    background:{r['sig_color']};padding:12px;
    border-radius:10px;text-align:center;
    font-weight:900;font-size:16px;color:#FFF;margin:6px 0
">
    🚦 {r['signal']}
</div>
""",
        unsafe_allow_html=True,
    )

    cards = [
        ("📉 RSI (14)", f"{r['rsi']:.1f}"),
        ("📊 ADX", f"{r['adx']:.1f}"),
        ("🏷️ Karne", f"{r['grade']} ({r['score']})"),
        ("🌊 CLV baskı", f"%{r['buy_pct']:.1f}"),
        ("⚖️ Gerçek R/R", f"{r['rr']:.2f}"),
        ("🚨 Tepe riski", f"%{r['tepe_riski']}"),
        ("🛑 Stop-Loss", f"{r['stop_loss']:.2f} ₺"),
        ("🧱 İlk direnç", f"{r['raw_resist_20']:.2f} ₺"),
        ("🎯 Ana hedef", f"{r['take_profit']:.2f} ₺"),
    ]

    cards_html = "".join(
        (
            '<div class="kpi-card">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            '</div>'
        )
        for label, value in cards
    )

    st.markdown(
        f'<div class="kpi-grid">{cards_html}</div>',
        unsafe_allow_html=True,
    )

    peak_bg = (
        "#C62828" if r["tepe_riski"] >= 70
        else "#EF6C00" if r["tepe_riski"] >= 45
        else "#008A4B"
    )

    action_color = (
        "#00E676"
        if "AL" in r["aksiyon"] and "UZAK" not in r["aksiyon"]
        else "#FF8A80"
        if "SAT" in r["aksiyon"] or "UZAK" in r["aksiyon"]
        else "#FFD54F"
    )

    st.markdown(
        f"""
<div style="
    background:#141C24;border:1px solid #26323F;
    border-radius:12px;padding:12px;margin-bottom:10px
">
    <div style="
        display:flex;justify-content:space-between;
        gap:6px;margin-bottom:8px
    ">
        <b style="color:#80CBC4">🎯 RİSK & TEPE ANALİZİ</b>
        <span style="
            background:{peak_bg};color:#FFF;padding:3px 8px;
            border-radius:6px;font-size:11px
        ">
            TEPE: %{r['tepe_riski']}
        </span>
    </div>
    <div style="font-size:12px;line-height:1.7;color:#E0E6ED">
        • <b>Durum:</b> {r['tepe_durum']}<br>
        • <b>Kâr koruma:</b> {r['kar_koruma']}<br>
        • <b>Aksiyon:</b>
        <span style="color:{action_color};font-weight:800">
            {r['aksiyon']}
        </span>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    avg_text = (
        f"{r['avg_turnover'] / 1_000_000:.1f}M ₺"
        if r["avg_turnover"] > 0
        else "Yetersiz veri"
    )

    if (
        r["is_intraday"]
        and r["intraday_pace"] is not None
    ):
        ratio_text = f"{r['intraday_pace']:.2f}x tempo"
    elif r["is_intraday"]:
        ratio_text = "Seans içi"
    elif r["vol_ratio"] is not None:
        ratio_text = f"{r['vol_ratio']:.2f}x"
    else:
        ratio_text = "N/A"

    st.markdown(
        f"""
<div style="
    background:#181C24;border:1px solid #262C3A;
    border-radius:12px;padding:12px;margin-bottom:10px
">
    <div style="font-size:12px;color:#9AA5B4">
        📊 Hacim analizi · Önceki 20 gün ort. TL hacim: {avg_text}
    </div>
    <div style="
        font-size:13px;font-weight:800;color:#FFF;margin:7px 0
    ">
        {r['hacim_yorum']}
    </div>
    <div style="
        display:flex;justify-content:space-between;
        font-size:12px;color:#CFD8DC
    ">
        <span>Son bar lot: <b>{r['last_vol'] / 1_000_000:.2f}M</b></span>
        <span>Ortalamaya göre: <b>{ratio_text}</b></span>
    </div>
    <div style="
        display:flex;justify-content:space-between;
        font-size:12px;font-weight:700;margin:7px 0
    ">
        <span style="color:#00E676">
            🟢 CLV alım konumu: %{r['buy_pct']:.1f}
        </span>
        <span style="color:#FF5252">
            🔴 CLV satım konumu: %{r['sell_pct']:.1f}
        </span>
    </div>
    <div style="
        height:8px;background:#FF5252;
        border-radius:4px;overflow:hidden
    ">
        <div style="
            width:{r['buy_pct']:.1f}%;height:100%;
            background:#00E676
        "></div>
    </div>
    <div style="
        font-size:10px;color:#78909C;margin-top:6px
    ">
        CLV, mum kapanışının gün içi aralığındaki konumundan
        türetilen göstergedir; gerçek AKD/takas verisi değildir.
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("#### 🧭 Strateji & Risk Raporu")
    st.info(r["rapor"])

    st.markdown("#### 📈 Teknik Grafik · Son 75 Gün")

    plot_mobile_chart(
        r["df"],
        r["stop_loss"],
        r["raw_resist_20"],
        r["take_profit"],
        r["last_bar_date"],
        r["close"],
        r["ma200_available"],
    )


# ---------------------------------------------------------------------
# ANA UYGULAMA
# ---------------------------------------------------------------------

def main():
    if is_market_open():
        st_autorefresh(
            interval=60_000,
            key="live_bist_refresh",
        )

    st.session_state.setdefault("aktif_hisse", "")
    st.session_state.setdefault("cache_bust", 0)

    tabs = st.tabs(
        [
            "🔍 ANALİZ",
            "💼 PORTFÖY",
            "📡 RADAR",
            "🛡️ LOT HESAPLA",
        ]
    )

    with tabs[0]:
        render_analysis()

    with tabs[1]:
        render_portfoy_sekmesi()

    with tabs[2]:
        render_mega_radar()

    with tabs[3]:
        render_risk_hesaplayici()


if __name__ == "__main__":
    main()
