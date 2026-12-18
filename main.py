# -*- coding: utf-8 -*-
"""
Borsa İstanbul (BIST) Mobil Karar Destek & Risk Yönetimi Sistemi (main-v5.py)
- Tek dosya: ücretsiz veri akışı (İş Yatırım -> Yahoo 1m -> Yahoo 1d) doğrudan main içinde
- Önbellek sıfırlama (cache_bust + st.cache_data.clear())
- Pazartesi gün içi saat/gecikme etiketi ve kapanış teyidi kilidi
"""

import logging
import warnings
import datetime
from io import StringIO
import requests
import numpy as np
import pandas as pd
import ta
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from karar_motoru import (
    normalize_ohlcv,
    evaluate_market_filter,
    compute_volume_and_clv,
    decide_signal,
)
from mega_radar import render_mega_radar
from portfoy_ve_risk import render_portfoy_sekmesi, render_risk_hesaplayici

logging.getLogger("streamlit.runtime.scriptrunner.script_runner").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore", category=FutureWarning)

st.set_page_config(
    page_title="BIST Mobil Karar Terminali",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown("""
    <style>
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: #0E1117 !important;
        color: #F0F4F8 !important;
    }
    [data-testid="stHeader"] {
        background-color: rgba(14, 17, 23, 0.85) !important;
        height: 2.6rem !important;
    }
    label, p, h1, h2, h3, h4,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stMarkdownContainer"] p,
    button[data-baseweb="tab"] p {
        color: #F0F4F8 !important;
    }
    [data-baseweb="tab-list"] {
        gap: 4px !important;
        background-color: #141820 !important;
        padding: 4px !important;
        border-radius: 10px !important;
        border: 1px solid #262C3A !important;
    }
    button[data-baseweb="tab"] {
        background-color: transparent !important;
        border-radius: 8px !important;
        padding: 8px 6px !important;
        flex: 1 !important;
    }
    button[data-baseweb="tab"] p {
        font-size: 12px !important;
        font-weight: 800 !important;
        white-space: nowrap !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        border-bottom: 3px solid #00E676 !important;
        background-color: #1F2633 !important;
    }
    input, textarea, select {
        font-size: 16px !important;
        min-height: 44px !important;
        background-color: #1C222D !important;
        color: #FFFFFF !important;
        border: 1px solid #3A4458 !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }
    [data-testid="stExpander"], [data-testid="stForm"] {
        background-color: #141820 !important;
        border: 1px solid #2A3242 !important;
        border-radius: 10px !important;
    }
    div.stButton > button, div.stFormSubmitButton > button {
        width: 100% !important;
        min-height: 46px !important;
        font-size: 16px !important;
        font-weight: 700 !important;
        border-radius: 10px !important;
        background-color: #134E56 !important;
        color: #FFFFFF !important;
        border: 1px solid #1E7A85 !important;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 8px;
        margin-top: 8px;
        margin-bottom: 10px;
    }
    .kpi-card {
        background-color: #181C24;
        border: 1px solid #262C3A;
        border-radius: 10px;
        padding: 10px 6px;
        text-align: center;
    }
    .kpi-label {
        font-size: 11px;
        color: #9AA5B4 !important;
        margin-bottom: 3px;
    }
    .kpi-value {
        font-size: 15px;
        font-weight: 800;
        color: #FFFFFF !important;
    }
    [data-testid="stAlert"], [role="alert"], div.stAlert > div {
        background-color: #182232 !important;
        border: 1px solid #2B3B54 !important;
        color: #F0F4F8 !important;
        border-radius: 10px !important;
    }
    .block-container {
        padding-top: 3.2rem !important;
        padding-bottom: 4.5rem !important;
        padding-left: 0.7rem !important;
        padding-right: 0.7rem !important;
        max-width: 100% !important;
    }
    </style>
""", unsafe_allow_html=True)


def get_tr_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)


def is_market_open() -> bool:
    now_tr = get_tr_now()
    if now_tr.weekday() >= 5:
        return False
    t = now_tr.time()
    return datetime.time(9, 55) <= t <= datetime.time(18, 12)


def get_elapsed_session_ratio() -> float | None:
    if not is_market_open():
        return None
    now_t = get_tr_now().time()
    start_m = 10 * 60
    end_m = 18 * 60 + 10
    cur_m = now_t.hour * 60 + now_t.minute
    if cur_m <= start_m:
        return 0.05
    if cur_m >= end_m:
        return 1.0
    return (cur_m - start_m) / (end_m - start_m)


def get_isyatirim_snapshot(symbol: str) -> tuple[float | None, float | None]:
    """Döner: (son_fiyat, yuzde_fark)"""
    try:
        url = "https://www.isyatirim.com.tr/tr-tr/analiz/hisse/Sayfalar/default.aspx"
        headers = {
            "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
        }
        resp = requests.get(url, headers=headers, timeout=6)
        if resp.status_code == 200:
            tables = pd.read_html(StringIO(resp.text))
            if tables:
                df_p = tables[0]
                df_p.columns = [str(c).strip() for c in df_p.columns]
                kod = symbol.replace(".IS", "").strip().upper()
                row = df_p[df_p.iloc[:, 0].astype(str).str.upper().str.strip() == kod]
                if not row.empty:
                    fiyat_kol = "Son (TL)" if "Son (TL)" in df_p.columns else "Son"
                    raw_val = str(row[fiyat_kol].values[0]) if fiyat_kol in df_p.columns else str(row.iloc[0, 1])
                    price = float(raw_val.replace(".", "").replace(",", ".").strip())

                    pct_val = None
                    for col_name in ["% Fark", "Günlük %", "Fark %"]:
                        if col_name in df_p.columns:
                            raw_pct = str(row[col_name].values[0]).replace("%", "").replace(",", ".").strip()
                            pct_val = float(raw_pct)
                            break
                    return (price if price > 0 else None), pct_val
    except Exception:
        pass
    return None, None


def get_live_price(symbol: str, bust: int = 0) -> tuple[float | None, float | None, str, bool]:
    _ = bust
    yf_sym = symbol if symbol.endswith(".IS") else f"{symbol}.IS"
    now_tr_str = get_tr_now().strftime("%H:%M:%S")
    market_open = is_market_open()

    # 1. Ücretsiz öncelik: İş Yatırım tablosu
    is_price, is_pct = get_isyatirim_snapshot(symbol)
    if is_price and is_price > 0:
        if market_open:
            return is_price, is_pct, f"İş Yatırım • {now_tr_str} (Gecikmeli Olabilir)", True
        return is_price, is_pct, f"İş Yatırım Son Kapanış • {now_tr_str}", False

    # 2. Seans içi ücretsiz yedek: Yahoo 1dk
    if market_open:
        try:
            raw_m = yf.download(yf_sym, period="1d", interval="1m", auto_adjust=True, progress=False)
            df_m = normalize_ohlcv(raw_m)
            if df_m is not None and not df_m.empty:
                ts_m = df_m.index[-1].strftime("%H:%M") if hasattr(df_m.index[-1], "strftime") else now_tr_str
                return float(df_m["Close"].iloc[-1]), None, f"Yahoo 1dk • {ts_m} (Gecikmeli)", True
        except Exception:
            pass

    # 3. Günlük son kapanış yedeği
    try:
        raw_d = yf.download(yf_sym, period="5d", interval="1d", auto_adjust=True, progress=False)
        df_d = normalize_ohlcv(raw_d)
        if df_d is not None and not df_d.empty:
            d_str = df_d.index[-1].strftime("%d.%m.%Y")
            return float(df_d["Close"].iloc[-1]), None, f"Yahoo Kapanış • {d_str}", False
    except Exception:
        pass

    return None, None, f"Günlük Bar • {now_tr_str}", False


@st.cache_data(ttl=15, show_spinner=False)
def get_historical_data(symbol: str, bust: int = 0) -> pd.DataFrame | None:
    _ = bust
    yf_sym = symbol if symbol.endswith(".IS") else f"{symbol}.IS"
    try:
        raw = yf.download(yf_sym, period="1y", interval="1d", auto_adjust=True, progress=False)
        return normalize_ohlcv(raw)
    except Exception:
        return None


@st.cache_data(ttl=30, show_spinner=False)
def get_bist100_status(bust: int = 0) -> dict:
    _ = bust
    try:
        raw_xu = yf.download("XU100.IS", period="4mo", interval="1d", auto_adjust=True, progress=False)
        return evaluate_market_filter(raw_xu)
    except Exception:
        return evaluate_market_filter(None)


def run_full_analysis(symbol: str, bust: int = 0) -> dict | None:
    df = get_historical_data(symbol, bust)
    if df is None or len(df) < 35:
        return None

    live_p, live_pct, kaynak, is_intraday = get_live_price(symbol, bust)
    bar_close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2]) if len(df) >= 2 else bar_close

    active_close = float(live_p) if (live_p and live_p > 0) else bar_close
    if live_pct is not None and np.isfinite(live_pct):
        change_pct = float(live_pct)
    else:
        change_pct = ((active_close - prev_close) / prev_close) * 100 if prev_close > 0 else 0.0

    last_bar_date = df.index[-1].strftime("%d.%m.%Y")
    price_gap_pct = abs(active_close - bar_close) / bar_close * 100 if bar_close > 0 else 0.0
    stale_bar_warning = (not is_intraday) and (price_gap_pct >= 1.0)

    close_s = df["Close"]
    high_s = df["High"]
    low_s = df["Low"]

    ma50_s = close_s.rolling(50, min_periods=50).mean()
    ma200_s = close_s.rolling(200, min_periods=200).mean() if len(df) >= 200 else pd.Series(np.nan, index=df.index)
    rsi_s = ta.momentum.RSIIndicator(close_s, window=14, fillna=False).rsi()
    adx_s = ta.trend.ADXIndicator(high=high_s, low=low_s, close=close_s, window=14, fillna=False).adx()
    atr_s = ta.volatility.AverageTrueRange(high=high_s, low=low_s, close=close_s, window=14, fillna=False).average_true_range()
    macd_ind = ta.trend.MACD(close_s, window_slow=26, window_fast=12, window_sign=9, fillna=False)

    rsi = float(rsi_s.iloc[-1]) if pd.notna(rsi_s.iloc[-1]) else 50.0
    adx = float(adx_s.iloc[-1]) if pd.notna(adx_s.iloc[-1]) else 0.0
    atr = float(atr_s.iloc[-1]) if pd.notna(atr_s.iloc[-1]) else 0.0
    ma50 = float(ma50_s.iloc[-1]) if pd.notna(ma50_s.iloc[-1]) else None
    ma200 = float(ma200_s.iloc[-1]) if (len(df) >= 200 and pd.notna(ma200_s.iloc[-1])) else None
    macd_val = float(macd_ind.macd().iloc[-1]) if pd.notna(macd_ind.macd().iloc[-1]) else 0.0
    macd_sig = float(macd_ind.macd_signal().iloc[-1]) if pd.notna(macd_ind.macd_signal().iloc[-1]) else 0.0

    vol_info = compute_volume_and_clv(df, is_intraday=is_intraday, elapsed_session_ratio=get_elapsed_session_ratio())
    avg_turnover = vol_info["tl_vol_avg20"] or 0.0
    low_liquidity = (avg_turnover > 0 and avg_turnover < 25_000_000) or (avg_turnover == 0 and len(df) >= 21)

    raw_support_20 = float(low_s.tail(20).min())
    raw_resist_20 = float(high_s.tail(20).max())
    safe_atr = atr if atr > 0 else active_close * 0.025

    stop_loss = max(active_close - 1.8 * safe_atr, raw_support_20 * 0.985)
    if stop_loss >= active_close * 0.98:
        stop_loss = active_close - 1.5 * safe_atr

    take_profit = raw_resist_20 if raw_resist_20 > active_close else (active_close + 1.5 * safe_atr)
    rr = float(np.clip((take_profit - active_close) / max(active_close - stop_loss, 0.01), 0.0, 5.0))

    high_60 = float(high_s.tail(60).max())
    dist_from_high = ((high_60 - active_close) / high_60) * 100 if high_60 > 0 else 0.0
    if rsi > 75 and dist_from_high < 2.5:
        tepe_riski, tepe_durum = 85, "🔴 Aşırı Isınma / Tepe Bölgesi"
    elif rsi > 68 and dist_from_high < 4.5:
        tepe_riski, tepe_durum = 55, "🟡 Dirence Yakın / Dikkat Bölgesi"
    elif rsi < 32:
        tepe_riski, tepe_durum = 0, "🔵 Aşırı Satım / Dip Arayışı"
    else:
        tepe_riski, tepe_durum = int(np.clip((rsi - 55) * 1.5, 0, 35)), "🟢 Normal Bölge"

    bist = get_bist100_status(bust)
    score = 50.0
    if ma50 is not None and active_close > ma50:
        score += 10
    if ma200 is not None and active_close > ma200:
        score += 6
    if macd_val > macd_sig:
        score += 6
    if adx >= 25:
        score += 10
    elif adx >= 20:
        score += 5
    if 45 <= rsi <= 68:
        score += 8
    elif rsi > 70:
        score -= 12
    score += vol_info["clv_flow"] * 16
    if vol_info["vol_ratio"] is not None:
        if vol_info["vol_ratio"] >= 1.15 and change_pct > 0:
            score += 8
        elif change_pct > 1.5 and vol_info["vol_ratio"] < 0.75:
            score -= 10
    if low_liquidity:
        score -= 15
    if not bist["data_ok"]:
        score -= 5
    elif not bist["bullish"]:
        score -= 8
    score = float(np.clip(score, 0, 100))

    grade = "A+" if score >= 80 else ("A" if score >= 70 else ("B" if score >= 58 else ("C" if score >= 48 else "D")))

    engel_sebepleri = []
    if low_liquidity:
        engel_sebepleri.append("Düşük Likidite (Sığ Tahta)")
    if not bist["data_ok"]:
        engel_sebepleri.append("BIST 100 Verisi Yok (NÖTR Kilit)")
    elif not bist["bullish"]:
        engel_sebepleri.append("BIST 100 50G Ort. Altında")
    if adx < 20:
        engel_sebepleri.append(f"Trend Zayıf (ADX: {adx:.1f} < 20)")
    if rsi > 68:
        engel_sebepleri.append(f"Aşırı Alım Bölgesi (RSI: {rsi:.1f} > 68)")
    if rsi < 40:
        engel_sebepleri.append(f"Momentum Zayıf (RSI: {rsi:.1f} < 40)")
    if is_intraday:
        engel_sebepleri.append("Seans İçi Hacim (Kapanış Teyidi Bekleniyor)")
    elif vol_info["vol_ratio"] is None or vol_info["vol_ratio"] < 1.10:
        vr = 0.0 if vol_info["vol_ratio"] is None else vol_info["vol_ratio"]
        engel_sebepleri.append(f"Hacim Teyidi Eksik ({vr:.2f}x < 1.10x)")
    if rr < 1.50:
        engel_sebepleri.append(f"Düşük Gerçek R/R ({rr:.2f} < 1.50)")
    if stale_bar_warning:
        engel_sebepleri.append(f"Bar Farkı ({bar_close:.2f} ₺ vs {active_close:.2f} ₺)")

    bearish_breakdown = bool(ma50 is not None and active_close < ma50 and vol_info["clv_flow"] < -0.15)
    core_signal = decide_signal(
        mkt=bist,
        trend={"ma50": ma50, "adx": adx, "rsi": rsi, "resist_20": raw_resist_20, "bearish_breakdown": bearish_breakdown},
        vol_info=vol_info,
        risk={"close": active_close, "stop_loss": stop_loss, "rr_ratio": rr},
    )

    if low_liquidity:
        signal, sig_color, aksiyon = "⚠️ SIĞ TAHTA / UZAK DUR", "#D84315", "UZAK DUR (LİKİDİTE DÜŞÜK)"
        kar_koruma = "🔴 Sığ tahta riski nedeniyle işlem önerilmez"
    elif core_signal == "SAT":
        signal, sig_color, aksiyon = "🔴 SAT / UZAK DUR", "#C62828", "SAT / POZİSYON AÇMA"
        kar_koruma = "🔴 Düşüş baskısı hakim, nakitte kal"
    elif core_signal == "GÜÇLÜ AL" and len(engel_sebepleri) == 0 and score >= 78:
        signal, sig_color, aksiyon = "🚀 GÜÇLÜ AL (4/4 ONAYLI)", "#00C853", "GÜÇLÜ AL (TÜM ŞARTLAR TAMAM)"
        kar_koruma = f"🟢 Stop ({stop_loss:.2f} ₺) ile pozisyona gir"
    elif core_signal == "AL" and len(engel_sebepleri) == 0 and score >= 68:
        signal, sig_color, aksiyon = "🟢 AL (4/4 ONAYLI)", "#2E7D32", "AL (TREND VE ENDEKS ONAYLI)"
        kar_koruma = f"🟢 Stop ({stop_loss:.2f} ₺) ile kademeli alım"
    else:
        signal, sig_color = "🟡 BEKLE / İZLE", "#EF6C00"
        aksiyon = "UZAK DUR (KIRILIM/HACİM ZAYIF)" if core_signal == "UZAK DUR" else f"İZLE ({raw_resist_20:.2f} ₺ ÜZERİ TEYİT BEKLE)"
        kar_koruma = f"🟡 Mevcutsa {stop_loss:.2f} ₺ stop ile izle"

    if low_liquidity:
        hacim_yorum = "⚠️ DÜŞÜK LİKİDİTE (SIĞ TAHTA)"
    elif is_intraday:
        pace_txt = f" ({vol_info['intraday_pace']:.2f}x tempo)" if vol_info["intraday_pace"] is not None else ""
        hacim_yorum = f"⏳ SEANS İÇİ HACİM{pace_txt} (ONAY KİLİTLİ)"
    elif vol_info["vol_ratio"] is not None and change_pct > 1.5 and vol_info["vol_ratio"] < 0.75:
        hacim_yorum = "⚠️ HACİMSİZ YÜKSELİŞ (BOĞA TUZAĞI RİSKİ)"
    elif vol_info["vol_confirmed"] and change_pct > 0.5:
        hacim_yorum = "🚀 HACİM ONAYLI YÜKSELİŞ"
    elif vol_info["vol_ratio"] is not None and vol_info["vol_ratio"] >= 1.15 and change_pct < -1.0:
        hacim_yorum = "🔻 YÜKSEK HACİMLİ SATIŞ BASKISI"
    else:
        hacim_yorum = "⚖️ NORMAL HACİM SEYRİ"

    chart_df = df.tail(75).copy()
    chart_df["ma50"] = ma50_s.reindex(chart_df.index)
    chart_df["ma200"] = ma200_s.reindex(chart_df.index)
    chart_df["rsi"] = rsi_s.reindex(chart_df.index)
    chart_df["macd"] = macd_ind.macd().reindex(chart_df.index)
    chart_df["macd_signal"] = macd_ind.macd_signal().reindex(chart_df.index)
    chart_df["macd_hist"] = macd_ind.macd_diff().reindex(chart_df.index)

    rejim_baslik = "YÜKSELİŞ TRENDİ" if (ma50 is not None and active_close > ma50 and adx >= 20) else "YATAY / KARARSIZ REJİM"
    rapor = (
        f"**{rejim_baslik}:** 10 günlük CLV baskısı {'pozitif' if vol_info['clv_flow'] >= 0 else 'negatif'} "
        f"(Flow: {vol_info['clv_flow']:.3f}, Karne: **{grade}**). "
        f"Stop-Loss **{stop_loss:.2f} ₺** (20G dip: {raw_support_20:.2f} ₺), direnç **{raw_resist_20:.2f} ₺**, "
        f"gerçek R/R **{rr:.2f}**, hedef **{take_profit:.2f} ₺**."
    )
    if is_intraday:
        rapor += f" ⏳ Seans içi mod: indikatörler son kapanmış bar ({last_bar_date}) üzerinden hesaplanır."
    if stale_bar_warning:
        rapor += f" ⚠️ Grafik barı ({bar_close:.2f} ₺, {last_bar_date}) güncel referans fiyatla ({active_close:.2f} ₺) tam eşleşmiyor."
    if rr < 1.50:
        rapor += " ⚠️ Gerçek teknik hedefe göre R/R 1.50 altında."
    if engel_sebepleri:
        rapor += f" 🛡️ **Alım Kilidi:** {', '.join(engel_sebepleri)}."

    return {
        "df": chart_df,
        "last_bar_date": last_bar_date,
        "bar_close": bar_close,
        "stale_bar_warning": stale_bar_warning,
        "symbol": symbol,
        "kaynak": kaynak,
        "is_intraday": is_intraday,
        "close": active_close,
        "change_pct": change_pct,
        "rsi": rsi,
        "adx": adx,
        "ma200_available": ma200 is not None,
        "score": int(round(score)),
        "grade": grade,
        "buy_pct": vol_info["clv_buy_pct"],
        "sell_pct": vol_info["clv_sell_pct"],
        "raw_resist_20": raw_resist_20,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "rr": rr,
        "tepe_riski": tepe_riski,
        "tepe_durum": tepe_durum,
        "kar_koruma": kar_koruma,
        "aksiyon": aksiyon,
        "last_vol": float(df["Volume"].iloc[-1]),
        "vol_ratio": vol_info["vol_ratio"],
        "intraday_pace": vol_info["intraday_pace"],
        "avg_turnover": avg_turnover,
        "hacim_yorum": hacim_yorum,
        "signal": signal,
        "sig_color": sig_color,
        "rapor": rapor,
        "bist_msg": bist["msg"],
    }


def plot_mobile_chart(df: pd.DataFrame, stop_val: float, resist_val: float, target_val: float, last_date: str, last_close: float, show_ma200: bool = True):
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.46, 0.16, 0.18, 0.20])

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="Fiyat", increasing_line_color="#00E676", decreasing_line_color="#FF5252"
    ), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["ma50"], name="MA 50", line=dict(color="#29B6F6", width=1.4)), row=1, col=1)
    if show_ma200 and df["ma200"].notna().any():
        fig.add_trace(go.Scatter(x=df.index, y=df["ma200"], name="MA 200", line=dict(color="#FFD54F", width=1.4)), row=1, col=1)

    fig.add_hline(y=stop_val, line_dash="dash", line_color="#FF5252", row=1, col=1)
    fig.add_hline(y=resist_val, line_dash="dot", line_color="#4FC3F7", row=1, col=1)
    fig.add_hline(y=target_val, line_dash="dash", line_color="#00E676", row=1, col=1)

    vol_colors = ["#00E676" if c >= o else "#FF5252" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Hacim", marker_color=vol_colors), row=2, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=df["rsi"], name="RSI", line=dict(color="#E040FB", width=1.5)), row=3, col=1)
    fig.add_hline(y=68, line_dash="dot", line_color="#FF5252", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#00E676", row=3, col=1)

    hist_colors = ["#00E676" if h >= 0 else "#FF5252" for h in df["macd_hist"]]
    fig.add_trace(go.Bar(x=df.index, y=df["macd_hist"], name="Hist", marker_color=hist_colors), row=4, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["macd"], name="MACD", line=dict(color="#29B6F6", width=1.4)), row=4, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["macd_signal"], name="Sinyal", line=dict(color="#FFB300", width=1.4)), row=4, col=1)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#141820",
        font=dict(color="#F0F4F8"),
        title=dict(text=f"Son Bar: {last_date} | Kapanış: {last_close:.2f} ₺", font=dict(size=11, color="#80CBC4"), x=0.02, y=0.98),
        height=680,
        margin=dict(l=6, r=6, t=38, b=68),
        xaxis_rangeslider_visible=False,
        dragmode=False,
        legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5, font=dict(size=10, color="#F0F4F8")),
    )
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def main():
    if is_market_open():
        st_autorefresh(interval=30000, key="live_bist_refresh")

    if "aktif_hisse" not in st.session_state:
        st.session_state.aktif_hisse = ""
    if "cache_bust" not in st.session_state:
        st.session_state.cache_bust = 0

    sekme1, sekme2, sekme3, sekme4 = st.tabs(["🔍 ANALİZ", "💼 PORTFÖY", "📡 RADAR", "🛡️ LOT HESAPLA"])

    with sekme1:
        st.markdown("### 📈 BIST Mobil Karar Terminali")

        with st.form(key="mobil_arama_formu", clear_on_submit=True):
            hisse_girdi = st.text_input("Hisse Kodu Girin:", value="", placeholder="Örn: THYAO, ASELS, MIATK")
            analiz_btn = st.form_submit_button("🔍 Analiz Et / Güncelle")

        if analiz_btn and hisse_girdi.strip():
            st.session_state.aktif_hisse = hisse_girdi.strip().upper().replace(".IS", "")
            st.session_state.cache_bust += 1

        if st.button("🔄 Önbelleği Sıfırla ve Yeniden Çek"):
            st.cache_data.clear()
            st.session_state.cache_bust += 1
            st.rerun()

        sembol = st.session_state.aktif_hisse
        bust = st.session_state.cache_bust

        if not sembol:
            st.info("👆 Analiz etmek istediğiniz BIST hisse kodunu yukarıdaki kutuya yazıp **Analiz Et / Güncelle** butonuna dokunun.")
        else:
            with st.spinner(f"{sembol} güncel verileri analiz ediliyor..."):
                res = run_full_analysis(sembol, bust)

            if not res:
                st.error(f"❌ **{sembol}** için veri alınamadı.")
            else:
                deg_renk = "#00E676" if res["change_pct"] >= 0 else "#FF5252"
                isaret = "+" if res["change_pct"] >= 0 else ""

                st.markdown(f"""
                <div style="background:#181C24; padding:12px 14px; border-radius:12px; border:1px solid #262C3A; display:flex; justify-content:space-between; align-items:center; margin-top:6px;">
                    <div>
                        <div style="font-size:22px; font-weight:900; color:#FFF;">{res['symbol']}</div>
                        <div style="font-size:11px; color:#80CBC4;">📡 {res['kaynak']} (Bar: {res['last_bar_date']})</div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:22px; font-weight:900; color:#FFF;">{res['close']:.2f} ₺</div>
                        <div style="font-size:13px; font-weight:700; color:{deg_renk};">{isaret}{res['change_pct']:.2f}%</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                if res["stale_bar_warning"]:
                    st.warning(f"Bar verisi ({res['bar_close']:.2f} ₺, {res['last_bar_date']}) referans fiyatla ({res['close']:.2f} ₺) arasında fark gösteriyor.")

                st.caption(f"🌐 Piyasa Filtresi: {res['bist_msg']}")
                st.markdown(f'<div style="background:{res["sig_color"]}; padding:12px; border-radius:10px; text-align:center; font-weight:900; font-size:16px; color:#FFF; margin:6px 0;">🚦 {res["signal"]}</div>', unsafe_allow_html=True)

                st.markdown(f"""
                <div class="kpi-grid">
                    <div class="kpi-card"><div class="kpi-label">📉 RSI (14)</div><div class="kpi-value">{res['rsi']:.1f}</div></div>
                    <div class="kpi-card"><div class="kpi-label">📊 ADX</div><div class="kpi-value">{res['adx']:.1f}</div></div>
                    <div class="kpi-card"><div class="kpi-label">🏷️ Karne</div><div class="kpi-value">{res['grade']} ({res['score']})</div></div>
                    <div class="kpi-card"><div class="kpi-label">🌊 CLV Baskı</div><div class="kpi-value">%{res['buy_pct']:.1f}</div></div>
                    <div class="kpi-card"><div class="kpi-label">⚖️ Gerçek R/R</div><div class="kpi-value">{res['rr']:.2f}</div></div>
                    <div class="kpi-card"><div class="kpi-label">🚨 Tepe Riski</div><div class="kpi-value">%{res['tepe_riski']}</div></div>
                    <div class="kpi-card" style="border-color:#FF5252;"><div class="kpi-label">🛑 Stop-Loss</div><div class="kpi-value" style="color:#FF8A80 !important;">{res['stop_loss']:.2f} ₺</div></div>
                    <div class="kpi-card" style="border-color:#4FC3F7;"><div class="kpi-label">🧱 İlk Direnç</div><div class="kpi-value" style="color:#81D4FA !important;">{res['raw_resist_20']:.2f} ₺</div></div>
                    <div class="kpi-card" style="border-color:#00E676;"><div class="kpi-label">🎯 Ana Hedef</div><div class="kpi-value" style="color:#B9F6CA !important;">{res['take_profit']:.2f} ₺</div></div>
                </div>
                """, unsafe_allow_html=True)

                tepe_badge_bg = "#C62828" if res["tepe_riski"] >= 70 else ("#EF6C00" if res["tepe_riski"] >= 45 else "#00A859")
                aksiyon_color = "#00E676" if "AL (" in res["aksiyon"] else ("#FF8A80" if "SAT" in res["aksiyon"] or "UZAK" in res["aksiyon"] else "#FFD54F")
                st.markdown(f"""
                <div style="background:#141C24; border:1px solid #26323F; border-radius:12px; padding:12px 14px; margin-bottom:10px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <span style="font-size:13px; font-weight:800; color:#80CBC4;">🎯 RİSK & TEPE ANALİZİ</span>
                        <span style="background:{tepe_badge_bg}; color:#FFF; font-size:11px; font-weight:800; padding:3px 9px; border-radius:6px;">TEPE: %{res['tepe_riski']}</span>
                    </div>
                    <div style="font-size:12.5px; color:#E0E6ED; line-height:1.65;">
                        <div>• <b>Durum:</b> {res['tepe_durum']}</div>
                        <div>• <b>Kâr Koruma:</b> {res['kar_koruma']}</div>
                        <div>• <b>Aksiyon:</b> <span style="color:{aksiyon_color}; font-weight:800;">{res['aksiyon']}</span></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                toplam_lot_m = res["last_vol"] / 1_000_000
                ort_hacim_text = f"{res['avg_turnover'] / 1_000_000:.1f}M ₺" if res["avg_turnover"] > 0 else "Yetersiz 20G Veri"
                if res["is_intraday"]:
                    vol_ratio_text = f"{res['intraday_pace']:.2f}x (Tempo)" if res["intraday_pace"] is not None else "N/A (Seans İçi)"
                else:
                    vol_ratio_text = f"{res['vol_ratio']:.2f}x" if res["vol_ratio"] is not None else "N/A"

                st.markdown(f"""
                <div style="background:#181C24; border:1px solid #262C3A; border-radius:12px; padding:12px; margin-bottom:10px;">
                    <div style="font-size:12px; color:#9AA5B4; margin-bottom:4px;">📊 Hacim & İştah Analizi (20G Tamamlanmış Ort. Hacim: {ort_hacim_text})</div>
                    <div style="font-size:13px; font-weight:800; color:#FFF; margin-bottom:8px;">{res['hacim_yorum']}</div>
                    <div style="display:flex; justify-content:space-between; font-size:12px; color:#CFD8DC; margin-bottom:4px;">
                        <span>Toplam Lot: <b>{toplam_lot_m:.2f}M</b></span>
                        <span>Ort. Göre: <b>{vol_ratio_text}</b></span>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:12px; font-weight:700; margin-bottom:4px;">
                        <span style="color:#00E676;">🟢 CLV Alım Baskısı: %{res['buy_pct']:.1f}</span>
                        <span style="color:#FF5252;">🔴 CLV Satım Baskısı: %{res['sell_pct']:.1f}</span>
                    </div>
                    <div style="width:100%; height:8px; background:#FF5252; border-radius:4px; overflow:hidden; margin-bottom:6px;">
                        <div style="width:{res['buy_pct']:.1f}%; height:100%; background:#00E676;"></div>
                    </div>
                    <div style="font-size:10.5px; color:#78909C;">
                        ℹ️ CLV baskısı son 10 günlük kapanış konum değerinden türetilen tahmindir; gerçek AKD/takas değildir.
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("#### 🧭 Strateji & Risk Raporu")
                st.info(res["rapor"])

                st.markdown("#### 📈 Teknik Grafik (Son 75 Gün)")
                plot_mobile_chart(res["df"], res["stop_loss"], res["raw_resist_20"], res["take_profit"], res["last_bar_date"], res["close"], show_ma200=res["ma200_available"])

    with sekme2:
        render_portfoy_sekmesi()

    with sekme3:
        render_mega_radar()

    with sekme4:
        render_risk_hesaplayici()


if __name__ == "__main__":
    main()
