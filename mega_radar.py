# -*- coding: utf-8 -*-
"""
Mega Radar - Mobil Uyumlu BIST Hisse Tarama Motoru (mega_radar.py)
- Belirlenen hisse listesini (BIST 30 veya özel takip listesi) tek tuşla tarar.
- BIST 100 endeks koruması, hacim patlaması tespiti, ATR Stop-Loss ve R/R oranı hesaplar.
- iPhone Safari dostu kompakt mobil kart tasarımı.
"""

import logging
from datetime import datetime
import requests
from io import StringIO

try:
    from zoneinfo import ZoneInfo
except ImportError:
    from backports import zoneinfo as ZoneInfo

logging.getLogger("streamlit.runtime.scriptrunner.script_runner").setLevel(logging.CRITICAL)

import numpy as np
import pandas as pd
import ta
import yfinance as yf
import streamlit as st

# =============================================================================
# 1. VARSAYILAN BIST 30 TARAMA LİSTESİ
# =============================================================================
DEFAULT_BIST30 = [
    "AEFES", "AKBNK", "ALARK", "ASELS", "ASTOR", "BIMAS", "BRSAN", "DOAS",
    "EKGYO", "ENKAI", "EREGL", "FROTO", "GARAN", "GUBRF", "HEKTS", "ISCTR",
    "KCHOL", "KONTR", "KOZAL", "KRDMD", "MGROS", "MIATK", "ODAS", "PETKM",
    "PGSUS", "SAHOL", "SASA", "SISE", "TCELL", "THYAO", "TOASO", "TUPRS", "YKBNK"
]

# =============================================================================
# 2. YARDIMCI VERİ VE İNDİKATÖR FONKSİYONLARI
# =============================================================================
def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is not None and not df.empty:
        df = df.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.loc[:, ~df.columns.duplicated()]
        df.columns = [str(col).lower().strip() for col in df.columns]
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["close"]).ffill().bfill()
    return df

@st.cache_data(ttl=300)
def get_bist100_bullish() -> bool:
    try:
        df_xu = yf.download("XU100.IS", period="4mo", interval="1d", auto_adjust=True, progress=False)
        df_xu = _clean_df(df_xu)
        if df_xu is None or len(df_xu) < 50:
            return True
        return float(df_xu["close"].iloc[-1]) >= float(df_xu["close"].rolling(50).mean().iloc[-1])
    except Exception:
        return True

def get_isyatirim_all_prices() -> dict:
    """Tek istekte tüm BIST hisselerinin güncel fiyatını sözlük olarak döner (Çok hızlı tarama için)."""
    prices = {}
    try:
        url = "https://www.isyatirim.com.tr/tr-tr/analiz/hisse/Sayfalar/default.aspx"
        headers = {"User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)"}
        resp = requests.get(url, headers=headers, timeout=6)
        if resp.status_code == 200:
            tables = pd.read_html(StringIO(resp.text))
            if tables:
                df_p = tables[0]
                df_p.columns = [str(c).strip() for c in df_p.columns]
                fiyat_kol = "Son (TL)" if "Son (TL)" in df_p.columns else "Son"
                for _, row in df_p.iterrows():
                    kod = str(row.iloc[0]).strip().upper()
                    raw_val = str(row[fiyat_kol]) if fiyat_kol in df_p.columns else str(row.iloc[1])
                    raw_val = raw_val.replace(".", "").replace(",", ".").strip()
                    try:
                        val = float(raw_val)
                        if val > 0:
                            prices[kod] = val
                    except ValueError:
                        pass
    except Exception:
        pass
    return prices

def scan_single_stock(symbol: str, live_price: float | None, bist_bullish: bool) -> dict | None:
    yf_sym = f"{symbol}.IS" if not symbol.endswith(".IS") else symbol
    try:
        df = yf.download(yf_sym, period="6mo", interval="1d", auto_adjust=True, progress=False)
        df = _clean_df(df)
        if df is None or len(df) < 35:
            return None

        if live_price and live_price > 0:
            idx = df.index[-1]
            df.loc[idx, "close"] = live_price
            df.loc[idx, "high"] = max(float(df.loc[idx, "high"]), live_price)
            df.loc[idx, "low"] = min(float(df.loc[idx, "low"]), live_price)

        close_ser = df["close"]
        high_ser = df["high"]
        low_ser = df["low"]
        vol_ser = df["volume"]

        close = float(close_ser.iloc[-1])
        prev_close = float(close_ser.iloc[-2])
        change_pct = ((close - prev_close) / prev_close) * 100 if prev_close > 0 else 0.0

        rsi = float(ta.momentum.RSIIndicator(close_ser, window=14, fillna=True).rsi().iloc[-1])
        adx = float(ta.trend.ADXIndicator(high=high_ser, low=low_ser, close=close_ser, window=14, fillna=True).adx().iloc[-1])
        atr = float(ta.volatility.AverageTrueRange(high=high_ser, low=low_ser, close=close_ser, window=14, fillna=True).average_true_range().iloc[-1])
        ma50 = float(close_ser.rolling(50, min_periods=1).mean().iloc[-1])

        # Para Akışı (CLV bazlı)
        bar_range = np.maximum((high_ser - low_ser).values, 1e-6)
        clv = (((close_ser - low_ser) - (high_ser - close_ser)).values) / bar_range
        signed_vol = clv * vol_ser.values
        recent_vol = float(np.sum(vol_ser.values[-10:])) + 1e-9
        flow_index = float(np.tanh((np.sum(signed_vol[-10:]) / recent_vol) * 2.0))

        # Hacim Oranı
        avg_vol_20 = float(vol_ser.rolling(20, min_periods=1).mean().iloc[-1])
        vol_ratio = float(vol_ser.iloc[-1]) / max(avg_vol_20, 1.0)
        avg_turnover = avg_vol_20 * close

        # Stop & Hedef & R/R
        destek_20 = float(low_ser.tail(20).min())
        direnc_20 = float(high_ser.tail(20).max())
        safe_atr = atr if atr > 0 else close * 0.025
        stop_loss = max(close - 2.0 * safe_atr, destek_20 * 0.99)
        if stop_loss >= close:
            stop_loss = close - 1.5 * safe_atr
        take_profit = max(direnc_20, close + 3.0 * safe_atr)

        rr = float(np.clip((take_profit - close) / max(close - stop_loss, 0.01), 0.1, 5.0))

        # Skorlama
        score = 50.0
        if close > ma50:
            score += 10
        if adx >= 25:
            score += 10
        if 45 <= rsi <= 68:
            score += 8
        elif rsi > 75:
            score -= 10
        score += flow_index * 20
        if vol_ratio >= 1.3 and change_pct > 0:
            score += 8
        if avg_turnover < 25_000_000:
            score -= 12
        if not bist_bullish:
            score -= 8

        score = float(np.clip(score, 0, 100))

        if score >= 80:
            grade = "A+"
        elif score >= 70:
            grade = "A"
        elif score >= 58:
            grade = "B"
        elif score >= 48:
            grade = "C"
        else:
            grade = "D"

        if score >= 78 and bist_bullish and rr >= 1.3:
            signal = "🚀 GÜÇLÜ AL"
        elif score >= 65 and rr >= 1.2:
            signal = "🟢 AL"
        elif score >= 48:
            signal = "⚪ BEKLE"
        else:
            signal = "🔴 SAT / UZAK DUR"

        return {
            "Hisse": symbol,
            "Fiyat": round(close, 2),
            "Değişim %": round(change_pct, 2),
            "Sinyal": signal,
            "Skor": round(score, 0),
            "Karne": grade,
            "RSI": round(rsi, 1),
            "ADX": round(adx, 1),
            "Hacim X": round(vol_ratio, 2),
            "Stop": round(stop_loss, 2),
            "Hedef": round(take_profit, 2),
            "R/R": round(rr, 2)
        }
    except Exception:
        return None

# =============================================================================
# 3. MOBİL MEGA RADAR ARAYÜZÜ
# =============================================================================
def render_mega_radar():
    st.markdown("""
        <style>
        input, textarea, select { font-size: 16px !important; }
        .radar-card {
            background-color: #181C24;
            border: 1px solid #262C3A;
            border-radius: 10px;
            padding: 12px;
            margin-bottom: 10px;
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("### 📡 Mega Radar (Otomatik Tarayıcı)")

    liste_secimi = st.radio(
        "Tarama Listesi Seçin:",
        ["BIST 30 Hisseleri", "Özel Takip Listem"],
        horizontal=True
    )

    if liste_secimi == "Özel Takip Listem":
        ozel_input = st.text_input(
            "Hisse Kodlarını Virgülle Yazın:",
            value="THYAO, ASELS, MIATK, TUPRS, KCHOL, BIMAS, EREGL, SASA"
        )
        taranacak_liste = [k.strip().upper().replace(".IS", "") for k in ozel_input.split(",") if k.strip()]
    else:
        taranacak_liste = DEFAULT_BIST30

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        sadece_al = st.checkbox("Sadece AL Sinyalleri", value=False)
    with col_f2:
        hacim_patlamasi = st.checkbox("Hacim Artışı (>1.2x)", value=False)

    if st.button("🚀 Taramayı Başlat", use_container_width=True):
        if not taranacak_liste:
            st.warning("Lütfen taranacak en az bir hisse kodu girin.")
            return

        bist_bullish = get_bist100_bullish()
        live_prices = get_isyatirim_all_prices()

        sonuclar = []
        progress_bar = st.progress(0)
        status_text = st.empty()

        toplam = len(taranacak_liste)
        for i, hisse in enumerate(taranacak_liste):
            status_text.caption(f"🔎 Taranıyor ({i+1}/{toplam}): **{hisse}**...")
            res = scan_single_stock(hisse, live_prices.get(hisse), bist_bullish)
            if res:
                sonuclar.append(res)
            progress_bar.progress((i + 1) / toplam)

        progress_bar.empty()
        status_text.empty()

        if not sonuclar:
            st.error("Tarama sonucunda veri alınamadı.")
            return

        df_res = pd.DataFrame(sonuclar).sort_values(by="Skor", ascending=False)

        if sadece_al:
            df_res = df_res[df_res["Sinyal"].str.contains("AL")]
        if hacim_patlamasi:
            df_res = df_res[df_res["Hacim X"] >= 1.2]

        st.success(f"✅ Tarama tamamlandı! Kriterlere uyan **{len(df_res)}** hisse bulundu.")

        if not bist_bullish:
            st.warning("⚠️ BIST 100 endeksi 50 günlük ortalamasının altında olduğu için sistem korumacı modda tarama yaptı.")

        # Mobil Kart Görünümü
        for _, row in df_res.iterrows():
            sinyal = row["Sinyal"]
            border_c = "#00E676" if "AL" in sinyal else ("#FF5252" if "SAT" in sinyal else "#FFB300")
            degisim_c = "#00E676" if row["Değişim %"] >= 0 else "#FF5252"
            isaret = "+" if row["Değişim %"] >= 0 else ""

            st.markdown(f"""
            <div class="radar-card" style="border-left: 4px solid {border_c};">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <span style="font-size:17px; font-weight:900; color:#FFF;">{row['Hisse']}</span>
                        <span style="font-size:11px; background:#262C3A; color:#80CBC4; padding:2px 6px; border-radius:5px; margin-left:6px;">Karne: {row['Karne']} ({int(row['Skor'])})</span>
                    </div>
                    <div style="text-align:right;">
                        <span style="font-size:16px; font-weight:800; color:#FFF;">{row['Fiyat']:.2f} ₺</span>
                        <span style="font-size:12px; font-weight:700; color:{degisim_c}; margin-left:4px;">{isaret}{row['Değişim %']:.2f}%</span>
                    </div>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:12px; color:#B0BEC5; margin-top:8px;">
                    <span><b>Sinyal:</b> <span style="color:{border_c}; font-weight:700;">{sinyal}</span></span>
                    <span><b>Hacim:</b> {row['Hacim X']:.2f}x</span>
                    <span><b>RSI:</b> {row['RSI']:.1f}</span>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:11px; color:#90A4AE; margin-top:6px; padding-top:6px; border-top:1px dashed #2C3344;">
                    <span>🛑 Stop: <b style="color:#FF8A80;">{row['Stop']:.2f} ₺</b></span>
                    <span>🎯 Hedef: <b style="color:#B9F6CA;">{row['Hedef']:.2f} ₺</b></span>
                    <span>⚖️ R/R: <b>{row['R/R']:.2f}</b></span>
                </div>
            </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    st.set_page_config(page_title="Mega Radar", layout="centered")
    render_mega_radar()
