# -*- coding: utf-8 -*-
"""
Borsa İstanbul (BIST) Mobil Karar Destek & Risk Yönetimi Sistemi (main-v5.py)
- Üst Menü (ANALİZ, PORTFÖY, RADAR, LOT HESAPLA) Streamlit üst barının altında tam görünür.
- Arama kutusu "Analiz Et"e basınca otomatik temizlenir, alttaki hisse verileri ekranda kalır.
- Uygulama kapatılıp açıldığında ekran temiz (boş) başlar, eski hisseyi zorla yüklemez.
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

from mega_radar import render_mega_radar
from portfoy_ve_risk import render_portfoy_sekmesi, render_risk_hesaplayici

logging.getLogger("streamlit.runtime.scriptrunner.script_runner").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# 1. SAYFA AYARLARI & MOBİL KOYU TEMA CSS
# =============================================================================
st.set_page_config(
    page_title="BIST Mobil Karar Terminali",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="collapsed"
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
        padding-bottom: 2.5rem !important;
        padding-left: 0.7rem !important;
        padding-right: 0.7rem !important;
        max-width: 100% !important;
    }
    </style>
""", unsafe_allow_html=True)

# =============================================================================
# 2. SEANS & ANLIK FİYAT MOTORU
# =============================================================================
def get_tr_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)

def is_market_open() -> bool:
    now_tr = get_tr_now()
    if now_tr.weekday() >= 5:
        return False
    t = now_tr.time()
    return datetime.time(9, 55) <= t <= datetime.time(18, 12)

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

def get_isyatirim_price(symbol: str) -> float | None:
    try:
        url = "https://www.isyatirim.com.tr/tr-tr/analiz/hisse/Sayfalar/default.aspx"
        headers = {
            "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)",
            "Cache-Control": "no-cache"
        }
        resp = requests.get(url, headers=headers, timeout=5)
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
                    raw_val = raw_val.replace(".", "").replace(",", ".").strip()
                    val = float(raw_val)
                    return val if val > 0 else None
    except Exception:
        pass
    return None

def get_live_price(symbol: str) -> tuple[float | None, str, bool]:
    yf_sym = symbol if symbol.endswith(".IS") else f"{symbol}.IS"
    market_open = is_market_open()

    live_is = get_isyatirim_price(symbol)
    if live_is and live_is > 0:
        if market_open:
            return live_is, "Anlık (İş Yatırım)", True
        return live_is, "Kesin Kapanış (BIST)", False

    if not market_open:
        try:
            df_d = yf.download(yf_sym, period="5d", interval="1d", auto_adjust=True, progress=False)
            df_d = _clean_df(df_d)
            if df_d is not None and not df_d.empty:
                return float(df_d["close"].iloc[-1]), "Kesin Kapanış (Yahoo)", False
        except Exception:
            pass

    try:
        df_m = yf.download(yf_sym, period="1d", interval="1m", auto_adjust=True, progress=False)
        df_m = _clean_df(df_m)
        if df_m is not None and not df_m.empty:
            return float(df_m["close"].iloc[-1]), "Canlı 1dk (Yahoo)", True
    except Exception:
        pass
    return None, "Günlük Bar", False

@st.cache_data(ttl=120)
def get_historical_data(symbol: str) -> pd.DataFrame | None:
    yf_sym = symbol if symbol.endswith(".IS") else f"{symbol}.IS"
    try:
        df = yf.download(yf_sym, period="1y", interval="1d", auto_adjust=True, progress=False)
        return _clean_df(df)
    except Exception:
        return None

@st.cache_data(ttl=300)
def get_bist100_status() -> dict:
    try:
        df_xu = yf.download("XU100.IS", period="4mo", interval="1d", auto_adjust=True, progress=False)
        df_xu = _clean_df(df_xu)
        if df_xu is None or len(df_xu) < 50:
            return {
                "status": "NÖTR",
                "bullish": False,
                "allow_buy": False,
                "data_ok": False,
                "msg": "BIST 100 verisi yetersiz (NÖTR kilit) ⚪"
            }
        last_c = float(df_xu["close"].iloc[-1])
        ma50 = float(df_xu["close"].rolling(50, min_periods=50).mean().iloc[-1])
        bullish = bool(last_c >= ma50)
        return {
            "status": "POZİTİF" if bullish else "TEMKİNLİ",
            "bullish": bullish,
            "allow_buy": bullish,
            "data_ok": True,
            "msg": f"BIST 100 ({last_c:,.0f}) 50G ort. ({ma50:,.0f}) {'üzerinde 🟢' if bullish else 'altında 🔴'}"
        }
    except Exception:
        return {
            "status": "NÖTR",
            "bullish": False,
            "allow_buy": False,
            "data_ok": False,
            "msg": "BIST 100 verisine ulaşılamadı (NÖTR kilit) ⚪"
        }

# =============================================================================
# 3. TEK MERKEZLİ KARAR, ŞEFFAF SEVİYE KARTLARI VE 4 AŞAMALI SİNYAL KAPISI
# =============================================================================
def run_full_analysis(symbol: str) -> dict | None:
    df = get_historical_data(symbol)
    if df is None or len(df) < 35:
        return None

    df = df.copy()
    live_p, kaynak, is_intraday = get_live_price(symbol)

    # Kapanmış günlük bar serisini bozmadan canlı fiyatı ayrı tut
    closed_close = float(df["close"].iloc[-1])
    prev_close = float(df["close"].iloc[-2]) if len(df) >= 2 else closed_close
    active_close = float(live_p) if (live_p and live_p > 0) else closed_close
    change_pct = ((active_close - prev_close) / prev_close) * 100 if prev_close > 0 else 0.0

    last_bar_date = df.index[-1].strftime("%d.%m.%Y")

    close_s = df["close"]
    high_s = df["high"]
    low_s = df["low"]
    vol_s = df["volume"]

    # MA200 yalnızca yeterli geçmiş varsa hesaplanır
    df["ma50"] = close_s.rolling(50, min_periods=50).mean()
    df["ma200"] = close_s.rolling(200, min_periods=200).mean() if len(df) >= 200 else np.nan
    df["rsi"] = ta.momentum.RSIIndicator(close_s, window=14, fillna=False).rsi()
    df["adx"] = ta.trend.ADXIndicator(high=high_s, low=low_s, close=close_s, window=14, fillna=False).adx()
    df["atr"] = ta.volatility.AverageTrueRange(high=high_s, low=low_s, close=close_s, window=14, fillna=False).average_true_range()

    macd_ind = ta.trend.MACD(close_s, window_slow=26, window_fast=12, window_sign=9, fillna=False)
    df["macd"] = macd_ind.macd()
    df["macd_signal"] = macd_ind.macd_signal()
    df["macd_hist"] = macd_ind.macd_diff()

    rsi = float(df["rsi"].iloc[-1]) if pd.notna(df["rsi"].iloc[-1]) else 50.0
    adx = float(df["adx"].iloc[-1]) if pd.notna(df["adx"].iloc[-1]) else 0.0
    atr = float(df["atr"].iloc[-1]) if pd.notna(df["atr"].iloc[-1]) else 0.0
    ma50 = float(df["ma50"].iloc[-1]) if pd.notna(df["ma50"].iloc[-1]) else None
    ma200 = float(df["ma200"].iloc[-1]) if (len(df) >= 200 and pd.notna(df["ma200"].iloc[-1])) else None
    macd_val = float(df["macd"].iloc[-1]) if pd.notna(df["macd"].iloc[-1]) else 0.0
    macd_sig = float(df["macd_signal"].iloc[-1]) if pd.notna(df["macd_signal"].iloc[-1]) else 0.0

    # CLV hacim ağırlıklı baskı (gerçek AKD/takas değildir)
    bar_range = np.maximum((high_s - low_s).values, 1e-6)
    clv = (((close_s - low_s) - (high_s - close_s)).values) / bar_range
    signed_vol = clv * vol_s.values
    recent_vol = float(np.sum(vol_s.values[-10:])) + 1e-9
    flow_index = float(np.tanh((np.sum(signed_vol[-10:]) / recent_vol) * 2.0))
    buy_pct = float(np.clip((flow_index + 1.0) / 2.0 * 100.0, 5.0, 95.0))
    sell_pct = 100.0 - buy_pct

    # Önceki 20 tamamlanmış işlem gününün lot ve TL hacim ortalaması
    prev_vol_avg20_s = vol_s.shift(1).rolling(20, min_periods=20).mean()
    prev_turnover_avg20_s = (close_s * vol_s).shift(1).rolling(20, min_periods=20).mean()

    avg_vol_20 = float(prev_vol_avg20_s.iloc[-1]) if pd.notna(prev_vol_avg20_s.iloc[-1]) else 0.0
    avg_turnover = float(prev_turnover_avg20_s.iloc[-1]) if pd.notna(prev_turnover_avg20_s.iloc[-1]) else 0.0
    last_vol = float(vol_s.iloc[-1])

    # Seans içi tamamlanmamış hacmi kapanmış 20G ortalamayla kıyaslama
    vol_ratio = None if (is_intraday or avg_vol_20 <= 0) else (last_vol / avg_vol_20)
    low_liquidity = (avg_turnover > 0 and avg_turnover < 25_000_000) or (avg_turnover == 0 and len(df) >= 21)

    # Gerçek teknik seviyeler (yapay R/R şişirme yok)
    raw_support_20 = float(low_s.tail(20).min())
    raw_resist_20 = float(high_s.tail(20).max())
    safe_atr = atr if atr > 0 else active_close * 0.025

    atr_stop = active_close - 1.8 * safe_atr
    support_stop = raw_support_20 * 0.985
    stop_loss = max(atr_stop, support_stop)
    if stop_loss >= active_close * 0.98:
        stop_loss = active_close - 1.5 * safe_atr

    take_profit = raw_resist_20 if raw_resist_20 > active_close else (active_close + 1.5 * safe_atr)
    risk_per_share = max(active_close - stop_loss, 0.01)
    rr = float(np.clip((take_profit - active_close) / risk_per_share, 0.0, 5.0))

    high_60 = float(high_s.tail(60).max())
    dist_from_high = ((high_60 - active_close) / high_60) * 100 if high_60 > 0 else 0.0
    if rsi > 75 and dist_from_high < 2.5:
        tepe_riski = 85
        tepe_durum = "🔴 Aşırı Isınma / Tepe Bölgesi"
    elif rsi > 68 and dist_from_high < 4.5:
        tepe_riski = 55
        tepe_durum = "🟡 Dirence Yakın / Dikkat Bölgesi"
    elif rsi < 32:
        tepe_riski = 0
        tepe_durum = "🔵 Aşırı Satım / Dip Arayışı"
    else:
        tepe_riski = int(np.clip((rsi - 55) * 1.5, 0, 35))
        tepe_durum = "🟢 Normal Bölge"

    bist = get_bist100_status()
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
    score += flow_index * 16
    if vol_ratio is not None:
        if vol_ratio >= 1.15 and change_pct > 0:
            score += 8
        elif change_pct > 1.5 and vol_ratio < 0.75:
            score -= 10
    if low_liquidity:
        score -= 15
    if not bist["data_ok"]:
        score -= 5
    elif not bist["bullish"]:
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
    if vol_ratio is None:
        engel_sebepleri.append("Seans İçi Hacim (Kapanış Teyidi Bekleniyor)")
    elif vol_ratio < 1.10:
        engel_sebepleri.append(f"Hacim Teyidi Eksik ({vol_ratio:.2f}x < 1.10x)")
    if rr < 1.50:
        engel_sebepleri.append(f"Düşük Gerçek R/R ({rr:.2f} < 1.50)")

    ma50_ok = (ma50 is not None and active_close > ma50)
    if low_liquidity:
        signal, sig_color = "⚠️ SIĞ TAHTA / UZAK DUR", "#D84315"
        aksiyon = "UZAK DUR (LİKİDİTE DÜŞÜK)"
        kar_koruma = "🔴 Sığ tahta riski nedeniyle işlem önerilmez"
    elif score < 48 or (ma50 is not None and active_close < ma50 and flow_index < -0.15):
        signal, sig_color = "🔴 SAT / UZAK DUR", "#C62828"
        aksiyon = "SAT / POZİSYON AÇMA"
        kar_koruma = "🔴 Düşüş baskısı hakim, nakitte kal"
    elif bist["allow_buy"] and len(engel_sebepleri) == 0 and score >= 78 and ma50_ok:
        signal, sig_color = "🚀 GÜÇLÜ AL (4/4 ONAYLI)", "#00C853"
        aksiyon = "GÜÇLÜ AL (TÜM ŞARTLAR TAMAM)"
        kar_koruma = f"🟢 Stop ({stop_loss:.2f} ₺) ile pozisyona gir"
    elif bist["allow_buy"] and len(engel_sebepleri) == 0 and score >= 68 and ma50_ok:
        signal, sig_color = "🟢 AL (4/4 ONAYLI)", "#2E7D32"
        aksiyon = "AL (TREND VE ENDEKS ONAYLI)"
        kar_koruma = f"🟢 Stop ({stop_loss:.2f} ₺) ile kademeli alım"
    else:
        signal, sig_color = "🟡 BEKLE / İZLE", "#EF6C00"
        aksiyon = f"İZLE ({raw_resist_20:.2f} ₺ ÜZERİ TEYİT BEKLE)"
        kar_koruma = f"🟡 Mevcutsa {stop_loss:.2f} ₺ stop ile izle"

    if low_liquidity:
        hacim_yorum = "⚠️ DÜŞÜK LİKİDİTE (SIĞ TAHTA)"
    elif vol_ratio is None:
        hacim_yorum = "⏳ SEANS İÇİ HACİM (TAMAMLANMAMIŞ)"
    elif change_pct > 1.5 and vol_ratio < 0.75:
        hacim_yorum = "⚠️ HACİMSİZ YÜKSELİŞ (BOĞA TUZAĞI RİSKİ)"
    elif change_pct > 0.5 and vol_ratio >= 1.15:
        hacim_yorum = "🚀 HACİM ONAYLI YÜKSELİŞ"
    elif change_pct < -1.0 and vol_ratio >= 1.15:
        hacim_yorum = "🔻 YÜKSEK HACİMLİ SATIŞ BASKISI"
    else:
        hacim_yorum = "⚖️ NORMAL HACİM SEYRİ"

    rejim_baslik = "YÜKSELİŞ TRENDİ" if (ma50_ok and adx >= 20) else "YATAY / KARARSIZ REJİM"
    rapor = (
        f"**{rejim_baslik}:** 10 günlük CLV hacim ağırlıklı baskı {'pozitif' if flow_index >= 0 else 'negatif'} "
        f"(Flow: {flow_index:.3f}, Karne: **{grade}**). "
        f"Teknik Stop-Loss **{stop_loss:.2f} ₺** (20G dip: {raw_support_20:.2f} ₺), "
        f"ilk direnç **{raw_resist_20:.2f} ₺**, gerçek R/R **{rr:.2f}** ve hedef **{take_profit:.2f} ₺**."
    )
    if rr < 1.50:
        rapor += " ⚠️ Gerçek teknik hedefe göre R/R 1.50 altında (hedef yapay yükseltilmedi)."
    if engel_sebepleri:
        rapor += f" 🛡️ **Alım Kilidi Aktif:** {', '.join(engel_sebepleri)}."

    return {
        "df": df.tail(75),
        "last_bar_date": last_bar_date,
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
        "buy_pct": buy_pct,
        "sell_pct": sell_pct,
        "raw_resist_20": raw_resist_20,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "rr": rr,
        "tepe_riski": tepe_riski,
        "tepe_durum": tepe_durum,
        "kar_koruma": kar_koruma,
        "aksiyon": aksiyon,
        "last_vol": last_vol,
        "vol_ratio": vol_ratio,
        "avg_turnover": avg_turnover,
        "hacim_yorum": hacim_yorum,
        "signal": signal,
        "sig_color": sig_color,
        "rapor": rapor,
        "bist_msg": bist["msg"],
        "engel_sebepleri": engel_sebepleri
    }

# =============================================================================
# 4. 4 PANELLİ MODERN GRAFİK
# =============================================================================
def plot_mobile_chart(
    df: pd.DataFrame,
    stop_val: float,
    resist_val: float,
    target_val: float,
    last_date: str,
    last_close: float,
    show_ma200: bool = True
):
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.46, 0.16, 0.18, 0.20]
    )

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        name="Fiyat", increasing_line_color="#00E676", decreasing_line_color="#FF5252"
    ), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["ma50"], name="MA 50", line=dict(color="#29B6F6", width=1.4)), row=1, col=1)
    if show_ma200 and df["ma200"].notna().any():
        fig.add_trace(go.Scatter(x=df.index, y=df["ma200"], name="MA 200", line=dict(color="#FFD54F", width=1.4)), row=1, col=1)

    fig.add_hline(y=stop_val, line_dash="dash", line_color="#FF5252", row=1, col=1)
    fig.add_hline(y=resist_val, line_dash="dot", line_color="#4FC3F7", row=1, col=1)
    fig.add_hline(y=target_val, line_dash="dash", line_color="#00E676", row=1, col=1)

    vol_colors = ["#00E676" if c >= o else "#FF5252" for c, o in zip(df["close"], df["open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["volume"], name="Hacim", marker_color=vol_colors), row=2, col=1)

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
        title=dict(
            text=f"Son Bar: {last_date} | Kapanış: {last_close:.2f} ₺",
            font=dict(size=11, color="#80CBC4"),
            x=0.02,
            y=0.98
        ),
        height=680,
        margin=dict(l=6, r=6, t=38, b=68),
        xaxis_rangeslider_visible=False,
        dragmode=False,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.08,
            xanchor="center",
            x=0.5,
            font=dict(size=10, color="#F0F4F8")
        )
    )
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# =============================================================================
# 5. ANA UYGULAMA & SEKMELER
# =============================================================================
def main():
    if is_market_open():
        st_autorefresh(interval=30000, key="live_bist_refresh")

    if "aktif_hisse" not in st.session_state:
        st.session_state.aktif_hisse = ""

    sekme1, sekme2, sekme3, sekme4 = st.tabs([
        "🔍 ANALİZ",
        "💼 PORTFÖY",
        "📡 RADAR",
        "🛡️ LOT HESAPLA"
    ])

    with sekme1:
        st.markdown("### 📈 BIST Mobil Karar Terminali")

        with st.form(key="mobil_arama_formu", clear_on_submit=True):
            hisse_girdi = st.text_input(
                "Hisse Kodu Girin:",
                value="",
                placeholder="Örn: THYAO, ASELS, MIATK"
            )
            analiz_btn = st.form_submit_button("🔍 Analiz Et / Güncelle")

        if analiz_btn and hisse_girdi.strip():
            st.session_state.aktif_hisse = hisse_girdi.strip().upper().replace(".IS", "")

        sembol = st.session_state.aktif_hisse

        if not sembol:
            st.info("👆 Analiz etmek istediğiniz BIST hisse kodunu yukarıdaki kutuya yazıp **Analiz Et / Güncelle** butonuna dokunun.")
        else:
            with st.spinner(f"{sembol} canlı verileri analiz ediliyor..."):
                res = run_full_analysis(sembol)

            if not res:
                st.error(f"❌ **{sembol}** için veri alınamadı. Lütfen hisse kodunu kontrol edin.")
            else:
                deg_renk = "#00E676" if res["change_pct"] >= 0 else "#FF5252"
                isaret = "+" if res["change_pct"] >= 0 else ""

                st.markdown(f"""
                <div style="background:#181C24; padding:12px 14px; border-radius:12px; border:1px solid #262C3A; display:flex; justify-content:space-between; align-items:center; margin-top:6px;">
                    <div>
                        <div style="font-size:22px; font-weight:900; color:#FFF;">{res['symbol']}</div>
                        <div style="font-size:11px; color:#80CBC4;">📡 {res['kaynak']} ({res['last_bar_date']})</div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:22px; font-weight:900; color:#FFF;">{res['close']:.2f} ₺</div>
                        <div style="font-size:13px; font-weight:700; color:{deg_renk};">{isaret}{res['change_pct']:.2f}%</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.caption(f"🌐 Piyasa Filtresi: {res['bist_msg']}")

                st.markdown(f"""
                <div style="background:{res['sig_color']}; padding:12px; border-radius:10px; text-align:center; font-weight:900; font-size:16px; color:#FFF; margin:6px 0;">
                    🚦 {res['signal']}
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="kpi-grid">
                    <div class="kpi-card">
                        <div class="kpi-label">📉 RSI (14)</div>
                        <div class="kpi-value">{res['rsi']:.1f}</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">📊 ADX</div>
                        <div class="kpi-value">{res['adx']:.1f}</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">🏷️ Karne</div>
                        <div class="kpi-value">{res['grade']} ({res['score']})</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">🌊 CLV Baskı</div>
                        <div class="kpi-value">%{res['buy_pct']:.1f}</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">⚖️ Gerçek R/R</div>
                        <div class="kpi-value">{res['rr']:.2f}</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">🚨 Tepe Riski</div>
                        <div class="kpi-value">%{res['tepe_riski']}</div>
                    </div>
                    <div class="kpi-card" style="border-color:#FF5252;">
                        <div class="kpi-label">🛑 Stop-Loss</div>
                        <div class="kpi-value" style="color:#FF8A80 !important;">{res['stop_loss']:.2f} ₺</div>
                    </div>
                    <div class="kpi-card" style="border-color:#4FC3F7;">
                        <div class="kpi-label">🧱 İlk Direnç</div>
                        <div class="kpi-value" style="color:#81D4FA !important;">{res['raw_resist_20']:.2f} ₺</div>
                    </div>
                    <div class="kpi-card" style="border-color:#00E676;">
                        <div class="kpi-label">🎯 Ana Hedef</div>
                        <div class="kpi-value" style="color:#B9F6CA !important;">{res['take_profit']:.2f} ₺</div>
                    </div>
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
                vol_ratio_text = "N/A (Seans İçi)" if res["vol_ratio"] is None else f"{res['vol_ratio']:.2f}x"
                st.markdown(f"""
                <div style="background:#181C24; border:1px solid #262C3A; border-radius:12px; padding:12px; margin-bottom:10px;">
                    <div style="font-size:12px; color:#9AA5B4; margin-bottom:4px;">📊 Hacim & İştah Analizi (20G Tamamlanmış Ort. Hacim: {ort_hacim_text})</div>
                    <div style="font-size:13px; font-weight:800; color:#FFF; margin-bottom:8px;">{res['hacim_yorum']}</div>
                    <div style="display:flex; justify-content:space-between; font-size:12px; color:#CFD8DC; margin-bottom:4px;">
                        <span>Toplam Lot: <b>{toplam_lot_m:.2f}M</b></span>
                        <span>Ort. Göre: <b>{vol_ratio_text}</b></span>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:12px; font-weight:700; margin-bottom:4px;">
                        <span style="color:#00E676;">🟢 CLV Alım Yönlü Baskı: %{res['buy_pct']:.1f}</span>
                        <span style="color:#FF5252;">🔴 CLV Satım Yönlü Baskı: %{res['sell_pct']:.1f}</span>
                    </div>
                    <div style="width:100%; height:8px; background:#FF5252; border-radius:4px; overflow:hidden; margin-bottom:6px;">
                        <div style="width:{res['buy_pct']:.1f}%; height:100%; background:#00E676;"></div>
                    </div>
                    <div style="font-size:10.5px; color:#78909C;">
                        ℹ️ CLV baskısı son 10 günlük kapanış konum değerinden türetilen tahmindir; gerçek aracı kurum/AKD takası değildir.
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("#### 🧭 Strateji & Risk Raporu")
                st.info(res["rapor"])

                st.markdown("#### 📈 Teknik Grafik (Son 75 Gün)")
                plot_mobile_chart(
                    res["df"],
                    res["stop_loss"],
                    res["raw_resist_20"],
                    res["take_profit"],
                    res["last_bar_date"],
                    res["close"],
                    show_ma200=res["ma200_available"]
                )

    with sekme2:
        render_portfoy_sekmesi()

    with sekme3:
        render_mega_radar()

    with sekme4:
        render_risk_hesaplayici()

if __name__ == "__main__":
    main()
