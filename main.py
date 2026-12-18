
# -*- coding: utf-8 -*-
"""
Borsa Analiz & Risk Yönetim Merkezi (main.py / Denemeborsa.py)
Tüm modülleri tek bir mobil uyumlu çatı altında birleştirir:
1. Hisse Analiz (Canlı Fiyat, BIST 100 Koruması, ATR Stop/Hedef, Hacim & İştah Barı, Teknik Grafik)
2. Portföy & Stop Takibi (portfoy_ve_risk.py)
3. Mega Radar Tarayıcı (mega_radar.py)
4. Lot & Risk Hesaplayıcı (portfoy_ve_risk.py)
"""

import logging
from datetime import datetime
from io import StringIO
import requests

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
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from streamlit_autorefresh import st_autorefresh

# Harici modülleri güvenli şekilde içe aktar
try:
    from mega_radar import render_mega_radar
    HAS_RADAR = True
except ImportError:
    HAS_RADAR = False

try:
    from portfoy_ve_risk import render_portfoy_sekmesi, render_risk_hesaplayici
    HAS_PORTFOY = True
except ImportError:
    HAS_PORTFOY = False

# =============================================================================
# 1. SAYFA VE MOBİL TASARIM AYARLARI
# =============================================================================
st.set_page_config(page_title="Borsa Analiz & Risk", layout="centered", initial_sidebar_state="collapsed")

st.markdown("""
    <style>
    /* Genel Koyu Arka Plan ve Parlak Okunaklı Yazılar */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #0E1117 !important;
        color: #F0F4F8 !important;
    }
    /* Tüm Etiketler, Başlıklar ve Sekme İsimleri */
    label, p, h1, h2, h3, h4,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stMarkdownContainer"] p,
    button[data-baseweb="tab"] p {
        color: #F0F4F8 !important;
    }
    /* Sekme Çubuğu (ANALİZ, PORTFÖY, RADAR, LOT HESAPLA) */
    button[data-baseweb="tab"] {
        background-color: #181C24 !important;
        border-radius: 8px 8px 0 0 !important;
        padding: 8px 10px !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        border-bottom: 3px solid #00E676 !important;
        background-color: #1F2633 !important;
    }
    /* Giriş Kutuları (iOS Auto-Zoom Engelli) */
    input, textarea, select {
        font-size: 16px !important;
        min-height: 44px !important;
        background-color: #1C222D !important;
        color: #FFFFFF !important;
        border: 1px solid #3A4458 !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }
    /* Form ve Expander Çerçeveleri */
    [data-testid="stExpander"], [data-testid="stForm"] {
        background-color: #141820 !important;
        border: 1px solid #2A3242 !important;
        border-radius: 10px !important;
    }
    /* Butonlar */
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
    /* 3'lü Mobil KPI Kart Izgarası */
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
    /* Alt Kısımdaki Strateji Raporu Kutusu (st.info) Koyu Tema Uyumu */
    [data-testid="stAlert"] {
        background-color: #182232 !important;
        border: 1px solid #2B3B54 !important;
        color: #F0F4F8 !important;
    }
    .block-container {
        padding-top: 0.8rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 0.7rem !important;
        padding-right: 0.7rem !important;
        max-width: 100% !important;
    }
        [role="alert"], div.stAlert > div {
        background-color: #182232 !important;
        color: #F0F4F8 !important;
        border: 1px solid #2B3B54 !important;
        border-radius: 10px !important;
    }

    </style>
""", unsafe_allow_html=True)



# =============================================================================
# 2. VERİ ÇEKME VE PİYASA KONTROL MOTORU
# =============================================================================
def is_market_open(strict: bool = True) -> bool:
    now = datetime.now(ZoneInfo("Europe/Istanbul"))
    if now.weekday() >= 5:
        return False
    mins = now.hour * 60 + now.minute
    return (10 * 60 <= mins <= 18 * 60 + 10) if strict else (9 * 60 + 40 <= mins <= 18 * 60 + 10)

def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is not None and not df.empty:
        df = df.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.loc[:, ~df.columns.duplicated()]
        df.columns = [str(c).lower().strip() for c in df.columns]
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["close"]).ffill().bfill()
    return df

def get_isyatirim_price(symbol: str) -> float | None:
    try:
        url = "https://www.isyatirim.com.tr/tr-tr/analiz/hisse/Sayfalar/default.aspx"
        headers = {
            "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)",
            "Cache-Control": "no-cache"
        }
        resp = requests.get(url, headers=headers, timeout=5)
        if resp.status_code != 200:
            return None
        tables = pd.read_html(StringIO(resp.text))
        if not tables:
            return None
        df_p = tables[0]
        df_p.columns = [str(c).strip() for c in df_p.columns]
        kod = symbol.replace(".IS", "").strip().upper()
        row = df_p[df_p.iloc[:, 0].astype(str).str.upper().str.strip() == kod]
        if not row.empty:
            fiyat_kol = "Son (TL)" if "Son (TL)" in df_p.columns else "Son"
            raw = str(row[fiyat_kol].values[0]) if fiyat_kol in df_p.columns else str(row.iloc[0, 1])
            val = float(raw.replace(".", "").replace(",", ".").strip())
            return val if val > 0 else None
    except Exception:
        return None
    return None

def get_live_price(symbol: str) -> tuple[float | None, str]:
    yf_sym = symbol if symbol.endswith(".IS") else f"{symbol}.IS"
    live_is = get_isyatirim_price(symbol)
    if live_is and live_is > 0:
        return live_is, "Anlık / İş Yatırım"

    if not is_market_open(strict=False):
        try:
            df_d = yf.download(yf_sym, period="5d", interval="1d", auto_adjust=True, progress=False)
            df_d = _clean_df(df_d)
            if df_d is not None and not df_d.empty:
                return float(df_d["close"].iloc[-1]), "Kesin Kapanış (BIST)"
        except Exception:
            pass

    try:
        df_m = yf.download(yf_sym, period="1d", interval="1m", auto_adjust=True, progress=False)
        df_m = _clean_df(df_m)
        if df_m is not None and not df_m.empty:
            return float(df_m["close"].iloc[-1]), "Canlı Bar (1dk)"
    except Exception:
        pass

    return None, "Günlük Veri"

@st.cache_data(ttl=120)
def get_history_1y(symbol: str) -> pd.DataFrame:
    yf_sym = symbol if symbol.endswith(".IS") else f"{symbol}.IS"
    df = yf.download(yf_sym, period="1y", interval="1d", auto_adjust=True, progress=False)
    return _clean_df(df)

@st.cache_data(ttl=300)
def get_bist100_status() -> tuple[bool, str]:
    try:
        df_xu = yf.download("XU100.IS", period="4mo", interval="1d", auto_adjust=True, progress=False)
        df_xu = _clean_df(df_xu)
        if df_xu is None or len(df_xu) < 50:
            return True, "Nötr"
        son = float(df_xu["close"].iloc[-1])
        ma50 = float(df_xu["close"].rolling(50).mean().iloc[-1])
        if son >= ma50:
            return True, "🟢 Pozitif (MA50 Üstü)"
        return False, "🔴 Zayıf (MA50 Altı)"
    except Exception:
        return True, "Nötr"

# =============================================================================
# 3. ANALİZ VE RİSK MOTORU
# =============================================================================
def analyze_stock(symbol: str) -> dict | None:
    df = get_history_1y(symbol)
    if df is None or len(df) < 35:
        return None

    df = df.copy()
    live_price, kaynak = get_live_price(symbol)
    if live_price and live_price > 0:
        idx = df.index[-1]
        df.loc[idx, "close"] = live_price
        df.loc[idx, "high"] = max(float(df.loc[idx, "high"]), live_price)
        df.loc[idx, "low"] = min(float(df.loc[idx, "low"]), live_price)

    close_s = df["close"]
    high_s = df["high"]
    low_s = df["low"]
    vol_s = df["volume"]

    df["rsi"] = ta.momentum.RSIIndicator(close_s, window=14, fillna=True).rsi()
    macd_o = ta.trend.MACD(close_s, fillna=True)
    df["macd"] = macd_o.macd()
    df["macd_signal"] = macd_o.macd_signal()
    df["macd_hist"] = macd_o.macd_diff()
    df["adx"] = ta.trend.ADXIndicator(high=high_s, low=low_s, close=close_s, window=14, fillna=True).adx()
    df["atr"] = ta.volatility.AverageTrueRange(high=high_s, low=low_s, close=close_s, window=14, fillna=True).average_true_range()
    df["ma50"] = close_s.rolling(50, min_periods=1).mean()
    df["ma200"] = close_s.rolling(200, min_periods=1).mean()

    close = float(close_s.iloc[-1])
    prev_close = float(close_s.iloc[-2])
    degisim = ((close - prev_close) / prev_close) * 100 if prev_close > 0 else 0.0
    rsi = float(df["rsi"].iloc[-1])
    adx = float(df["adx"].iloc[-1])
    atr = float(df["atr"].iloc[-1])
    ma50 = float(df["ma50"].iloc[-1])

    # Hacim ve Para Akışı
    bar_range = np.maximum((high_s - low_s).values, 1e-6)
    clv = (((close_s - low_s) - (high_s - close_s)).values) / bar_range
    signed_vol = clv * vol_s.values
    recent_vol = float(np.sum(vol_s.values[-10:])) + 1e-9
    flow_index = float(np.tanh((np.sum(signed_vol[-10:]) / recent_vol) * 2.0))

    buy_pressure = float(np.clip((flow_index + 1.0) / 2.0, 0.05, 0.95))
    sell_pressure = 1.0 - buy_pressure

    today_vol = float(vol_s.iloc[-1])
    avg_vol_20 = float(vol_s.rolling(20, min_periods=1).mean().iloc[-1])
    vol_ratio = today_vol / max(avg_vol_20, 1.0)
    avg_turnover = avg_vol_20 * close
    low_liq = avg_turnover < 25_000_000

    # Tuzak & Kalıcılık
    fake_rally = False
    if low_liq:
        kalicilik = "⚠️ DÜŞÜK LİKİDİTE (SIĞ TAHTA)"
    elif degisim > 1.5 and vol_ratio < 0.75:
        kalicilik = "⚠️ HACİMSİZ YÜKSELİŞ (TUZAK RİSKİ)"
        fake_rally = True
    elif degisim > 1.0 and vol_ratio >= 1.25 and buy_pressure >= 0.53:
        kalicilik = "🚀 HACİM ONAYLI YÜKSELİŞ"
    elif degisim < -1.5 and vol_ratio >= 1.25:
        kalicilik = "🔴 HACİMLİ SATIŞ BASKISI"
    else:
        kalicilik = "🟢 NORMAL SEYİR"

    # ATR Stop-Loss ve Hedef
    destek = float(low_s.tail(20).min())
    direnc = float(high_s.tail(20).max())
    safe_atr = atr if atr > 0 else close * 0.025
    stop_loss = max(close - 2.0 * safe_atr, destek * 0.99)
    if stop_loss >= close:
        stop_loss = close - 1.5 * safe_atr
    take_profit = max(direnc, close + 3.0 * safe_atr)

    risk_birim = max(close - stop_loss, 0.01)
    odul_birim = max(take_profit - close, 0.0)
    rr = float(np.clip(odul_birim / risk_birim, 0.1, 5.0))

    # Tepe Riski
    tepe_skoru = 0
    if rsi > 72: tepe_skoru += 35
    elif rsi > 64: tepe_skoru += 15
    if flow_index < -0.1: tepe_skoru += 25
    if close >= direnc * 0.98: tepe_skoru += 20
    if fake_rally: tepe_skoru += 20
    tepe_skoru = min(tepe_skoru, 100)

    # Skor ve Karne
    bist_ok, bist_durum = get_bist100_status()
    smart_money = float(np.clip(50 + flow_index * 40 + (rsi - 50) * 0.25, 0, 100))

    score = 50.0
    if close > ma50: score += 10
    if adx >= 25: score += 10
    if 45 <= rsi <= 68: score += 8
    elif rsi > 75: score -= 12
    score += flow_index * 20
    if vol_ratio >= 1.25 and degisim > 0: score += 8
    if fake_rally: score -= 15
    if low_liq: score -= 15
    if not bist_ok: score -= 8
    score = float(np.clip(score, 0, 100))

    if score >= 80: grade = "A+"
    elif score >= 70: grade = "A"
    elif score >= 58: grade = "B"
    elif score >= 48: grade = "C"
    elif score >= 35: grade = "D"
    else: grade = "F"

    if low_liq:
        signal, sig_color = "⚠️ SIĞ TAHTA (RİSKLİ)", "#EF6C00"
    elif score >= 78 and bist_ok and rr >= 1.4 and tepe_skoru < 55:
        signal, sig_color = "🚀 GÜÇLÜ AL", "#00C853"
    elif score >= 65 and rr >= 1.25 and tepe_skoru < 65:
        signal, sig_color = "🟢 AL", "#2E7D32"
    elif score >= 48 and tepe_skoru < 70:
        signal, sig_color = "⚪ BEKLE", "#EF6C00"
    else:
        signal, sig_color = "🔴 SAT / UZAK DUR", "#C62828"

    bist_notu = "" if bist_ok else " ⚠️ BIST 100 endeksi 50 günlük ortalamasının altında seyrettiği için agresif alımlar sınırlandırılmıştır."
    yorum = (
        f"Hisse {destek:.2f} ₺ destek ile {direnc:.2f} ₺ direnç bandında hareket ediyor. "
        f"Alıcı baskısı %{buy_pressure*100:.1f}, Getiri/Risk (R/R) oranı {rr:.2f}.{bist_notu}"
    )

    return {
        "df": df, "price": close, "degisim": degisim, "kaynak": kaynak,
        "rsi": rsi, "adx": adx, "flow": flow_index, "smart_money": smart_money,
        "buy_pressure": buy_pressure, "sell_pressure": sell_pressure,
        "today_vol": today_vol, "vol_ratio": vol_ratio, "avg_turnover": avg_turnover,
        "kalicilik": kalicilik, "tepe_skoru": tepe_skoru,
        "destek": destek, "direnc": direnc, "stop_loss": stop_loss, "take_profit": take_profit,
        "rr": rr, "score": score, "grade": grade, "signal": signal, "sig_color": sig_color,
        "bist_durum": bist_durum, "yorum": yorum
    }

def create_mobile_chart(df: pd.DataFrame):
    df_c = df.tail(75).copy()
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
        row_heights=[0.55, 0.22, 0.23]
    )
    fig.add_trace(go.Candlestick(
        x=df_c.index, open=df_c["open"], high=df_c["high"], low=df_c["low"], close=df_c["close"],
        name="Fiyat", increasing_line_color="#00E676", decreasing_line_color="#FF5252"
    ), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_c.index, y=df_c["ma50"], line=dict(color="#29B6F6", width=1.4), name="MA50"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_c.index, y=df_c["ma200"], line=dict(color="#FFCA28", width=1.6), name="MA200"), row=1, col=1)

    vol_colors = ["#00E676" if c >= o else "#FF5252" for o, c in zip(df_c["open"], df_c["close"])]
    fig.add_trace(go.Bar(x=df_c.index, y=df_c["volume"], marker_color=vol_colors, opacity=0.75, name="Hacim"), row=2, col=1)

    fig.add_trace(go.Scatter(x=df_c.index, y=df_c["rsi"], line=dict(color="#E040FB", width=1.6), name="RSI"), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(255,82,82,0.5)", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(0,230,118,0.5)", row=3, col=1)

    fig.update_layout(
        template="plotly_dark", height=520, margin=dict(l=35, r=10, t=25, b=15),
        showlegend=True, legend=dict(orientation="h", y=1.05, x=0),
        xaxis_rangeslider_visible=False, dragmode=False
    )
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig

# =============================================================================
# 4. ANA UYGULAMA VE SEKMELER
# =============================================================================
def main():
    if is_market_open(strict=True):
        st_autorefresh(interval=30000, key="canli_yenileme")

    tr_saat = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%H:%M:%S")
    st.markdown(f"""
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
            <span style="font-size:20px; font-weight:900; color:#FFF;">📊 Borsa Analiz & Risk</span>
            <span style="font-size:12px; color:#80CBC4; background:#181C24; padding:4px 8px; border-radius:6px;">⏱️ {tr_saat}</span>
        </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["🔍 ANALİZ", "💼 PORTFÖY", "📡 RADAR", "🛡️ LOT HESAPLA"])

    # -------------------------------------------------------------------------
    # SEKME 1: TEKİL HİSSE ANALİZİ
    # -------------------------------------------------------------------------
    with tab1:
        if "aktif_hisse" not in st.session_state:
            st.session_state.aktif_hisse = "MIATK"

        with st.form("arama_formu", clear_on_submit=True):
            kod_in = st.text_input("Hisse Kodu (Örn: THYAO, ASELS, MIATK):", placeholder="Hisse kodunu yazın...")
            ara_btn = st.form_submit_button("🔍 Anlık Analiz Et", use_container_width=True)
            if ara_btn and kod_in:
                st.session_state.aktif_hisse = kod_in.strip().upper().replace(".IS", "")
                st.rerun()

        hisse = st.session_state.aktif_hisse
        if hisse:
            res = analyze_stock(hisse)
            if not res:
                st.error(f"❌ {hisse} için veri alınamadı. Kodu kontrol edip tekrar deneyin.")
            else:
                deg_renk = "#00E676" if res["degisim"] >= 0 else "#FF5252"
                isaret = "+" if res["degisim"] >= 0 else ""

                # Üst Fiyat Kartı
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #134E56 0%, #181C24 100%); padding: 14px; border-radius: 12px; border: 1px solid #262C3A; margin-bottom: 10px;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <div style="font-size:22px; font-weight:900; color:#FFF;">{hisse}</div>
                            <div style="font-size:11px; color:#B0BEC5;">BIST 100: {res['bist_durum']}</div>
                            <div style="font-size:10px; color:#80CBC4; margin-top:2px;">📡 {res['kaynak']}</div>
                        </div>
                        <div style="text-align:right;">
                            <div style="font-size:24px; font-weight:900; color:#FFF;">{res['price']:.2f} ₺</div>
                            <div style="font-size:14px; font-weight:800; color:{deg_renk};">{isaret}{res['degisim']:.2f}%</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Karar Sinyali
                st.markdown(f"""
                <div style="background:{res['sig_color']}; padding:13px; border-radius:10px; text-align:center; font-size:21px; font-weight:900; color:white; margin-bottom:10px;">
                    🚦 {res['signal']}
                </div>
                """, unsafe_allow_html=True)

                # 3x3 Mobil KPI Izgarası
                st.markdown(f"""
                <div class="kpi-grid">
                    <div class="kpi-card"><div class="kpi-label">📈 RSI (14)</div><div class="kpi-value">{res['rsi']:.1f}</div></div>
                    <div class="kpi-card"><div class="kpi-label">📉 ADX</div><div class="kpi-value">{res['adx']:.1f}</div></div>
                    <div class="kpi-card"><div class="kpi-label">🏷️ Karne</div><div class="kpi-value">{res['grade']} ({int(res['score'])})</div></div>
                    <div class="kpi-card"><div class="kpi-label">🌊 Para Akışı</div><div class="kpi-value">%{res['buy_pressure']*100:.1f}</div></div>
                    <div class="kpi-card"><div class="kpi-label">💼 Akıllı Para</div><div class="kpi-value">{res['smart_money']:.0f}/100</div></div>
                    <div class="kpi-card"><div class="kpi-label">⚖️ R/R Oranı</div><div class="kpi-value">{res['rr']:.2f}</div></div>
                    <div class="kpi-card" style="border-color:#FF5252;"><div class="kpi-label">🛑 Stop-Loss</div><div class="kpi-value" style="color:#FF8A80;">{res['stop_loss']:.2f} ₺</div></div>
                    <div class="kpi-card" style="border-color:#00E676;"><div class="kpi-label">🎯 Hedef</div><div class="kpi-value" style="color:#B9F6CA;">{res['take_profit']:.2f} ₺</div></div>
                    <div class="kpi-card"><div class="kpi-label">🚨 Tepe Riski</div><div class="kpi-value">%{res['tepe_skoru']}</div></div>
                </div>
                """, unsafe_allow_html=True)

                # Hacim & İştah Barı
                alim_pct = res["buy_pressure"] * 100
                satim_pct = res["sell_pressure"] * 100
                st.markdown(f"""
                <div class="section-box">
                    <div class="section-title">📊 Hacim & İştah Analizi (Ort. Hacim: {res['avg_turnover']/1e6:.1f}M ₺)</div>
                    <div style="font-size:15px; font-weight:800; color:#FFF; margin-bottom:6px;">{res['kalicilik']}</div>
                    <div style="display:flex; justify-content:space-between; font-size:12px; color:#CFD8DC; margin-bottom:6px;">
                        <span>Toplam Lot: <b>{res['today_vol']/1e6:.2f}M</b></span>
                        <span>Ort. Göre: <b>{res['vol_ratio']:.2f}x</b></span>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:12px; font-weight:700; margin-bottom:4px;">
                        <span style="color:#00E676;">🟢 Alıcı: %{alim_pct:.1f}</span>
                        <span style="color:#FF5252;">🔴 Satıcı: %{satim_pct:.1f}</span>
                    </div>
                    <div style="width:100%; height:10px; background:#FF5252; border-radius:6px; overflow:hidden;">
                        <div style="width:{alim_pct}%; height:100%; background:#00E676;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.info(f"💡 **Strateji Özeti:** {res['yorum']}")

                st.markdown("#### 📈 Teknik Grafik (Son 75 Gün)")
                fig = create_mobile_chart(res["df"])
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "scrollZoom": False})

    # -------------------------------------------------------------------------
    # SEKME 2: PORTFÖY & STOP TAKİBİ
    # -------------------------------------------------------------------------
    with tab2:
        if HAS_PORTFOY:
            render_portfoy_sekmesi()
        else:
            st.warning("⚠️ `portfoy_ve_risk.py` dosyası depoda bulunamadı. Lütfen GitHub'a yükleyin.")

    # -------------------------------------------------------------------------
    # SEKME 3: MEGA RADAR
    # -------------------------------------------------------------------------
    with tab3:
        if HAS_RADAR:
            render_mega_radar()
        else:
            st.warning("⚠️ `mega_radar.py` dosyası depoda bulunamadı. Lütfen GitHub'a yükleyin.")

    # -------------------------------------------------------------------------
    # SEKME 4: SERMAYE RİSK & LOT HESAPLAYICI
    # -------------------------------------------------------------------------
    with tab4:
        if HAS_PORTFOY:
            render_risk_hesaplayici()
        else:
            st.warning("⚠️ `portfoy_ve_risk.py` dosyası depoda bulunamadı. Lütfen GitHub'a yükleyin.")

if __name__ == "__main__":
    main()
