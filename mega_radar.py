# -*- coding: utf-8 -*-
"""
Mega Radar (BIST Toplu Tarama Motoru - TradingView Scanner API Entegreli)
- Tek bir HTTP isteği ile BIST'teki tüm 600+ hisseyi ~1 saniyede tarar.
- BYF/Endeks/Sertifika kodlarını (ZRE20, ZPT10, ZPLIB, GLDTR, USDTR vb.) otomatik ayıklar.
- RSI (45-68), ADX (>=20), MA50 üstü, 20 günlük direnç kırılımı/yakınlığı ve
  25 Milyon TL üzeri likidite filtrelerini doğrudan uygular.
"""

from __future__ import annotations

import datetime as dt
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st

TR_TZ = ZoneInfo("Europe/Istanbul")

# Hisse senedi olmayan BIST kodları (BYF, Altın/Döviz sertifikaları, endeksler)
EXCLUDED_PREFIXES = ("Z30", "ZPL", "ZPT", "ZRE", "ZSR", "ZPB", "ZGO", "APX", "OPX", "OPT", "OPK")
EXCLUDED_EXACT = {"ALTIN", "USDTR", "EURTR", "GLDTR", "GMSTR", "QTEMZ", "DMLKT", "ZGOLD", "ZPBDL"}


def _is_valid_equity(ticker: str) -> bool:
    clean = ticker.replace("BIST:", "").strip().upper()
    if not clean or clean in EXCLUDED_EXACT:
        return False
    if clean.startswith(EXCLUDED_PREFIXES):
        return False
    return True


@st.cache_data(ttl=60, show_spinner=False)
def scan_all_bist_tradingview(bust: int = 0) -> pd.DataFrame:
    """
    TradingView Turkey Scanner üzerinden tüm BIST paylarını tek seferde çeker.
    Dönüş kolonları: Sembol, Fiyat, Değişim %, Hacim (TL), RSI, ADX, MA50, MA200, High20, Low20
    """
    _ = bust
    url = "https://scanner.tradingview.com/turkey/scan"
    payload = {
        "filter": [
            {"left": "exchange", "operation": "equal", "right": "BIST"},
            {"left": "is_primary", "operation": "equal", "right": True},
        ],
        "options": {"lang": "tr"},
        "markets": ["turkey"],
        "symbols": {"query": {"types": ["stock"]}, "tickers": []},
        "columns": [
            "name",
            "close",
            "change",
            "volume",
            "Value.Traded",
            "RSI",
            "ADX",
            "SMA50",
            "SMA200",
            "High.1M",
            "Low.1M",
            "MACD.macd",
            "MACD.signal",
        ],
        "sort": {"sortBy": "Value.Traded", "sortOrder": "desc"},
        "range": [0, 750],
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=12)
        if resp.status_code != 200:
            return pd.DataFrame()
        items = resp.json().get("data", [])
        if not items:
            return pd.DataFrame()

        rows = []
        for item in items:
            raw_sym = str(item.get("s", ""))
            if not _is_valid_equity(raw_sym):
                continue
            d = item.get("d", [])
            if len(d) < 13 or d[1] is None:
                continue

            sym = str(d[0] or raw_sym.replace("BIST:", "")).strip().upper()
            close = float(d[1])
            change = float(d[2]) if d[2] is not None else 0.0
            vol = float(d[3]) if d[3] is not None else 0.0
            tl_vol = float(d[4]) if d[4] is not None else (close * vol)
            rsi = float(d[5]) if d[5] is not None else np.nan
            adx = float(d[6]) if d[6] is not None else np.nan
            sma50 = float(d[7]) if d[7] is not None else np.nan
            sma200 = float(d[8]) if d[8] is not None else np.nan
            high20 = float(d[9]) if d[9] is not None else np.nan
            low20 = float(d[10]) if d[10] is not None else np.nan
            macd_v = float(d[11]) if d[11] is not None else np.nan
            macd_s = float(d[12]) if d[12] is not None else np.nan

            if close <= 0:
                continue

            # Teknik Skor ve R/R Hesabı
            score = 50.0
            if np.isfinite(sma50) and close > sma50:
                score += 12
            if np.isfinite(sma200) and close > sma200:
                score += 8
            if np.isfinite(macd_v) and np.isfinite(macd_s) and macd_v > macd_s:
                score += 8
            if np.isfinite(adx):
                score += 10 if adx >= 25 else (6 if adx >= 20 else -5)
            if np.isfinite(rsi):
                score += 10 if 45 <= rsi <= 68 else (-12 if rsi > 72 else 0)
            if tl_vol < 25_000_000:
                score -= 20

            score = float(np.clip(score, 0, 100))

            # Destek / Stop / Hedef / R-R
            support = low20 if (np.isfinite(low20) and low20 < close) else close * 0.93
            stop_loss = max(support * 0.985, close * 0.90)
            target = high20 if (np.isfinite(high20) and high20 > close) else close * 1.12
            rr = (target - close) / max(close - stop_loss, 0.01)

            # Karar Etiketi
            if tl_vol < 25_000_000:
                durum = "⚠️ Sığ Tahta"
            elif (
                np.isfinite(sma50) and close > sma50
                and np.isfinite(adx) and adx >= 20
                and np.isfinite(rsi) and 45 <= rsi <= 68
                and rr >= 1.50
                and score >= 72
            ):
                durum = "🟢 AL ADAYI"
            elif np.isfinite(sma50) and close < sma50 and np.isfinite(rsi) and rsi < 42:
                durum = "🔴 ZAYIF / SAT"
            else:
                durum = "🟡 İZLE"

            rows.append({
                "Sembol": sym,
                "Fiyat (₺)": round(close, 2),
                "Fark %": round(change, 2),
                "Hacim (M₺)": round(tl_vol / 1_000_000, 1),
                "RSI": round(rsi, 1) if np.isfinite(rsi) else np.nan,
                "ADX": round(adx, 1) if np.isfinite(adx) else np.nan,
                "MA50": round(sma50, 2) if np.isfinite(sma50) else np.nan,
                "Stop (₺)": round(stop_loss, 2),
                "Hedef (₺)": round(target, 2),
                "R/R": round(rr, 2),
                "Skor": int(round(score)),
                "Durum": durum,
            })

        return pd.DataFrame(rows)
    except Exception:
        return pd.DataFrame()


def render_mega_radar() -> None:
    st.markdown("#### 📡 BIST Mega Radar (Tek Seferde Tüm BIST Taraması)")
    st.caption(
        "TradingView BIST Scanner API üzerinden tüm pay piyasası (~600 hisse) "
        "tek istekte taranır. BYF ve sertifikalar otomatik filtrelenir."
    )

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        only_candidates = st.checkbox("Sadece AL Adayları", value=True)
        min_liq = st.number_input("Min. Hacim (Milyon ₺)", min_value=0, value=25, step=5)
    with col_f2:
        min_adx = st.number_input("Min. ADX Trend", min_value=0, value=20, step=2)
        min_rr = st.number_input("Min. R/R Oranı", min_value=0.0, value=1.5, step=0.1)

    if st.button("🚀 Tüm BIST'i Şimdi Tara", key="btn_mega_scan"):
        st.cache_data.clear()

    with st.spinner("BIST tüm hisseler taranıyor..."):
        df = scan_all_bist_tradingview(bust=st.session_state.get("bust_counter", 0))

    if df.empty:
        st.error("BIST tarama verisi şu anda alınamadı. Lütfen birkaç saniye sonra tekrar deneyin.")
        return

    filtered = df[df["Hacim (M₺)"] >= min_liq].copy()
    if only_candidates:
        filtered = filtered[
            (filtered["ADX"] >= min_adx)
            & (filtered["RSI"].between(45, 68))
            & (filtered["R/R"] >= min_rr)
            & (filtered["Fiyat (₺)"] > filtered["MA50"])
        ]

    filtered = filtered.sort_values(by=["Skor", "Hacim (M₺)"], ascending=[False, False])

    c1, c2, c3 = st.columns(3)
    c1.metric("Taranan Hisse", len(df))
    c2.metric("Filtreye Uyan", len(filtered))
    c3.metric("AL Adayı", int((df["Durum"] == "🟢 AL ADAYI").sum()))

    if filtered.empty:
        st.info("Seçili sıkı kriterlere uyan hisse bulunamadı. Filtreleri gevşeterek tekrar deneyebilirsiniz.")
    else:
        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True,
            height=460,
        )
