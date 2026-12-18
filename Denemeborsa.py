# -*- coding: utf-8 -*-
"""
Anlık Veri & Mobil Uyumlu BIST Hisse Analiz Motoru (Denemeborsa-v4.py)
- Önbelleksiz anlık fiyat motoru: Seans içi İş Yatırım / 1dk canlı bar, seans dışı kesinleşmiş günlük kapanış
- Seans içi 30 saniyede bir otomatik canlı yenileme
- iPhone / Android Safari uyumlu (16px auto-zoom korumalı input, 3'lü kompakt KPI kartları, sabit grafik)
- BIST 100 (XU100) piyasa koruması, hacim normalizasyonu, Gerçek Toplam Lot & Alıcı/Satıcı Baskı Barı ve ATR dinamik Stop-Loss
"""

# =============================================================================
# 1. STANDART KÜTÜPHANELER
# =============================================================================
import os
import logging
from datetime import datetime
import requests
from io import StringIO

try:
    from zoneinfo import ZoneInfo
except ImportError:
    from backports import zoneinfo as ZoneInfo

logging.getLogger("streamlit.runtime.scriptrunner.script_runner").setLevel(logging.CRITICAL)

# =============================================================================
# 2. ÜÇÜNCÜ PARTİ KÜTÜPHANELER
# =============================================================================
import numpy as np
import pandas as pd
import joblib
import ta
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from streamlit_autorefresh import st_autorefresh

# =============================================================================
# 3. ORTAM TESPİTİ VE MODEL YOLLARI
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IS_STREAMLIT = False
try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx() is not None:
        IS_STREAMLIT = True
except ImportError:
    pass

try:
    from database import Veritabani
except ImportError:
    class Veritabani:
        def __init__(self):
            pass

MODEL_FEATURES = [
    "open", "high", "low", "close", "volume",
    "ma50", "ma200", "rsi", "macd", "macd_signal", "volatility"
]

def get_model_path():
    candidates = [
        r"d:\borsa\models\ensemble.pkl",
        os.path.join(BASE_DIR, "models", "ensemble.pkl"),
        os.path.join(BASE_DIR, "Models", "ensemble.pkl"),
        os.path.join(BASE_DIR, "models", "Ensemble.pkl"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[1]

MODEL_PATH = get_model_path()

# =============================================================================
# 4. VERİ YÖNETİM KATMANI
# =============================================================================
def _clean_yfinance_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is not None and not df.empty:
        df = df.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.loc[:, ~df.columns.duplicated()]
        df.columns = [str(col).lower().strip() for col in df.columns]
        df.index = pd.to_datetime(df.index)
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["close"]).ffill().bfill()
    return df

if IS_STREAMLIT:
    @st.cache_data(ttl=300)
    def get_history_data(symbol: str, period="1y", interval="1d"):
        """Tarihsel mum verilerini 5 dakikalık önbellekle hızlı çeker (son bar anlık fiyatla güncellenir)."""
        df = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
        return _clean_yfinance_df(df)

    @st.cache_data(ttl=300)
    def get_bist100_status() -> dict:
        try:
            df_xu = yf.download("XU100.IS", period="6mo", interval="1d", auto_adjust=True, progress=False)
            df_xu = _clean_yfinance_df(df_xu)
            if df_xu is None or len(df_xu) < 50:
                return {"bullish": True, "close": 0.0, "ma50": 0.0, "change_pct": 0.0}
            close_xu = float(df_xu["close"].iloc[-1])
            prev_xu = float(df_xu["close"].iloc[-2])
            ma50_xu = float(df_xu["close"].rolling(50).mean().iloc[-1])
            change_pct = ((close_xu - prev_xu) / prev_xu) * 100 if prev_xu > 0 else 0.0
            return {
                "bullish": close_xu >= ma50_xu,
                "close": close_xu,
                "ma50": ma50_xu,
                "change_pct": change_pct
            }
        except Exception:
            return {"bullish": True, "close": 0.0, "ma50": 0.0, "change_pct": 0.0}
else:
    def get_history_data(symbol: str, period="1y", interval="1d"):
        df = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
        return _clean_yfinance_df(df)

    def get_bist100_status() -> dict:
        return {"bullish": True, "close": 0.0, "ma50": 0.0, "change_pct": 0.0}

@st.cache_resource(show_spinner=False, validate=lambda x: x is not None)
def load_model() -> dict | None:
    if not os.path.isfile(MODEL_PATH):
        return None
    try:
        model = joblib.load(MODEL_PATH)
        if isinstance(model, dict) and "xgb" in model:
            return model
        return None
    except Exception:
        return None

# =============================================================================
# 5. ANLIK FİYAT VE PİYASA SAATİ KONTROLÜ (ÖNBELLEKSİZ)
# =============================================================================
def is_market_open(strict: bool = True) -> bool:
    now = datetime.now(ZoneInfo("Europe/Istanbul"))
    if now.weekday() >= 5:
        return False
    current_minutes = now.hour * 60 + now.minute
    pre_open_start = 9 * 60 + 40
    market_open = 10 * 60
    market_close = 18 * 60 + 10
    if strict:
        return market_open <= current_minutes <= market_close
    return pre_open_start <= current_minutes <= market_close

def get_intraday_progress() -> float:
    if not is_market_open(strict=True):
        return 1.0
    now = datetime.now(ZoneInfo("Europe/Istanbul"))
    market_open_time = now.replace(hour=10, minute=0, second=0, microsecond=0)
    minutes_elapsed = max(1.0, (now - market_open_time).total_seconds() / 60.0)
    progress = min(minutes_elapsed / 490.0, 1.0)
    return max(progress, 0.05)

def get_isyatirim_price(symbol: str) -> float | None:
    """İş Yatırım üzerinden önbelleksiz, doğrudan anlık hisse fiyatı çeker."""
    try:
        url = "https://www.isyatirim.com.tr/tr-tr/analiz/hisse/Sayfalar/default.aspx"
        headers = {
            "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache"
        }
        resp = requests.get(url, headers=headers, timeout=5)
        if resp.status_code != 200:
            return None

        html_tables = pd.read_html(StringIO(resp.text))
        if not html_tables:
            return None

        df_prices = html_tables[0]
        df_prices.columns = [str(col).strip() for col in df_prices.columns]
        hisse_temiz = symbol.replace(".IS", "").strip().upper()
        symbol_row = df_prices[df_prices.iloc[:, 0].astype(str).str.upper().str.strip() == hisse_temiz]

        if not symbol_row.empty:
            fiyat_kolonu = "Son (TL)" if "Son (TL)" in df_prices.columns else "Son"
            raw_price = str(symbol_row[fiyat_kolonu].values[0]) if fiyat_kolonu in df_prices.columns else str(symbol_row.iloc[0, 1])
            raw_price = raw_price.replace(".", "").replace(",", ".").strip()
            val = float(raw_price)
            return val if val > 0 else None
    except Exception:
        return None
    return None

def get_live_price(symbol: str) -> tuple[float | None, str]:
    """
    Seans içinde anlık fiyatı, seans kapalıyken kesinleşmiş gün sonu kapanış fiyatını döner.
    Dönüş: (fiyat, veri_kaynagi_etiketi)
    """
    yf_symbol = symbol if symbol.endswith(".IS") else f"{symbol}.IS"

    live_is = get_isyatirim_price(symbol)
    if live_is and live_is > 0:
        return live_is, "Anlık (İş Yatırım)"

    if not is_market_open(strict=False):
        try:
            df_daily = yf.download(yf_symbol, period="5d", interval="1d", auto_adjust=True, progress=False)
            if df_daily is not None and not df_daily.empty:
                if isinstance(df_daily.columns, pd.MultiIndex):
                    df_daily.columns = df_daily.columns.get_level_values(0)
                val = float(df_daily["Close"].iloc[-1])
                if val > 0:
                    return val, "Kesin Kapanış (BIST)"
        except Exception:
            pass

    try:
        df_intraday = yf.download(yf_symbol, period="1d", interval="1m", auto_adjust=True, progress=False)
        if df_intraday is not None and not df_intraday.empty:
            if isinstance(df_intraday.columns, pd.MultiIndex):
                df_intraday.columns = df_intraday.columns.get_level_values(0)
            val = float(df_intraday["Close"].iloc[-1])
            if val > 0:
                return val, "Canlı 1dk (YF)"
    except Exception:
        pass

    return None, "Günlük Bar"

# =============================================================================
# 6. İNDİKATÖR VE PARA AKIŞI MOTORU
# =============================================================================
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.loc[:, ~df.columns.duplicated()]
    df.columns = [str(col).lower().strip() for col in df.columns]

    close_ser = pd.to_numeric(df["close"], errors="coerce").ffill().bfill()
    high_ser = pd.to_numeric(df["high"], errors="coerce").ffill().bfill()
    low_ser = pd.to_numeric(df["low"], errors="coerce").ffill().bfill()

    df["rsi"] = ta.momentum.RSIIndicator(close_ser, window=14, fillna=True).rsi()

    macd_obj = ta.trend.MACD(close_ser, fillna=True)
    df["macd"] = macd_obj.macd()
    df["macd_signal"] = macd_obj.macd_signal()
    df["macd_hist"] = macd_obj.macd_diff()

    adx_obj = ta.trend.ADXIndicator(high=high_ser, low=low_ser, close=close_ser, window=14, fillna=True)
    df["adx"] = adx_obj.adx()

    atr_obj = ta.volatility.AverageTrueRange(high=high_ser, low=low_ser, close=close_ser, window=14, fillna=True)
    df["atr"] = atr_obj.average_true_range()

    df["ma50"] = close_ser.rolling(window=50, min_periods=1).mean()
    df["ma200"] = close_ser.rolling(window=200, min_periods=1).mean()

    df["return"] = close_ser.pct_change().fillna(0)
    df["volatility"] = df["return"].rolling(window=10, min_periods=1).std().fillna(0)

    return df.ffill().bfill()

def _calculate_order_flow(df: pd.DataFrame) -> dict:
    df = df.copy()
    df = df.loc[:, ~df.columns.duplicated()]
    df.columns = [str(col).lower().strip() for col in df.columns]

    close_vals = pd.to_numeric(df["close"], errors="coerce").ffill().bfill().values
    high_vals = pd.to_numeric(df["high"], errors="coerce").ffill().bfill().values
    low_vals = pd.to_numeric(df["low"], errors="coerce").ffill().bfill().values
    volume_vals = pd.to_numeric(df["volume"], errors="coerce").ffill().bfill().values.astype(float)

    raw_today_volume = float(volume_vals[-1]) if len(volume_vals) > 0 else 0.0

    progress = get_intraday_progress()
    if len(volume_vals) > 0 and progress < 1.0:
        expected_share = 0.30 * np.sin(np.pi * progress) + 0.70 * progress
        expected_share = max(expected_share, 0.08)
        volume_vals[-1] = volume_vals[-1] / expected_share

    bar_range = np.maximum(high_vals - low_vals, 1e-6)
    clv = ((close_vals - low_vals) - (high_vals - close_vals)) / bar_range
    signed_volume = clv * volume_vals

    recent_signed = signed_volume[-10:] if len(signed_volume) >= 10 else signed_volume
    recent_vol = volume_vals[-10:] if len(volume_vals) >= 10 else volume_vals

    buy_vol_period = float(np.sum(np.where(recent_signed > 0, recent_signed, 0)))
    sell_vol_period = float(np.sum(np.where(recent_signed < 0, -recent_signed, 0)))
    total_vol_period = float(np.sum(recent_vol)) + 1e-9

    buy_pressure = float(np.clip((buy_vol_period / (buy_vol_period + sell_vol_period + 1e-9)), 0.05, 0.95))
    sell_pressure = 1.0 - buy_pressure

    flow_raw = float(np.sum(recent_signed) / total_vol_period)
    flow_index = float(np.tanh(flow_raw * 2.0))

    signed_series = pd.Series(signed_volume, dtype="float64")
    flow_smooth = float(signed_series.rolling(3, min_periods=1).mean().iloc[-1])
    rolling_std = float(signed_series.rolling(10, min_periods=1).std().iloc[-1])
    rolling_std = max(rolling_std, 1e-4)
    flow_smooth_norm = float(np.tanh(flow_smooth / rolling_std))

    flow_signal = float(0.6 * flow_index + 0.4 * flow_smooth_norm)

    normalized_today_volume = float(volume_vals[-1]) if len(volume_vals) > 0 else 0.0
    buy_volume = raw_today_volume * buy_pressure
    sell_volume = raw_today_volume * sell_pressure

    avg_volume_20 = float(pd.Series(volume_vals).rolling(20, min_periods=1).mean().iloc[-1])
    avg_turnover_tl = avg_volume_20 * float(close_vals[-1])
    vol_ratio = normalized_today_volume / max(avg_volume_20, 1.0)

    price_diff = np.diff(close_vals) if len(close_vals) > 1 else np.array([0.0])
    last_price_change = float(price_diff[-1])

    kalicilik_durumu = "🟢 NORMAL"
    suni_kod = 0

    if avg_turnover_tl < 25_000_000:
        kalicilik_durumu = "⚠️ DÜŞÜK LİKİDİTE (SIĞ)"
        suni_kod = 1
    elif last_price_change > 0 and normalized_today_volume < avg_volume_20 * 0.65 and buy_pressure < 0.52:
        kalicilik_durumu = "⚠️ HACİMSİZ YÜKSELİŞ (BOĞA TUZAĞI RİSKİ)"
        suni_kod = 1
    elif last_price_change < 0 and normalized_today_volume < avg_volume_20 * 0.65 and sell_pressure < 0.52:
        kalicilik_durumu = "⚠️ HACİMSİZ DÜŞÜŞ"
        suni_kod = -1
    elif last_price_change > 0 and normalized_today_volume > avg_volume_20 * 1.25 and buy_pressure > 0.55:
        kalicilik_durumu = "🚀 HACİM ONAYLI YÜKSELİŞ"
        suni_kod = 2

    return {
        "raw_today_volume": raw_today_volume,
        "avg_volume_20": avg_volume_20,
        "vol_ratio": vol_ratio,
        "buy_volume": buy_volume,
        "sell_volume": sell_volume,
        "buy_pressure": buy_pressure,
        "sell_pressure": sell_pressure,
        "flow_raw": flow_raw,
        "flow_index": flow_index,
        "flow_signal": flow_signal,
        "kalicilik_durumu": kalicilik_durumu,
        "suni_kod": suni_kod,
        "avg_turnover_tl": avg_turnover_tl
    }

def _calculate_smart_money(rsi: float, adx: float, flow_signal: float) -> float:
    base_flow_score = 50.0 + (flow_signal * 40.0)
    rsi_bias = (rsi - 50.0) * 0.3
    trend_multiplier = 1.2 if adx > 25 else (0.7 if adx < 20 else 1.0)
    score = 50.0 + ((base_flow_score + rsi_bias - 50.0) * trend_multiplier)
    return float(np.clip(score, 0.0, 100.0))

# =============================================================================
# 7. RİSK, ÇIKIŞ VE KARAR MOTORLARI
# =============================================================================
def _calculate_risk_metrics(df: pd.DataFrame, close: float, atr: float) -> tuple:
    destek_20 = float(df["low"].tail(20).min())
    direnc_20 = float(df["high"].tail(20).max())

    safe_atr = atr if (atr and atr > 0) else (close * 0.025)
    atr_stop = close - (2.0 * safe_atr)
    stop_loss = max(atr_stop, destek_20 * 0.99)
    if stop_loss >= close:
        stop_loss = close - (1.5 * safe_atr)

    take_profit = max(direnc_20, close + (3.0 * safe_atr))

    risk = max(close - stop_loss, 0.01)
    reward = max(take_profit - close, 0.01)
    rr = float(np.clip(reward / risk, 0.1, 5.0))

    return destek_20, direnc_20, stop_loss, take_profit, rr

def calculate_exit_strategy(price: float, rsi: float, buy_pressure: float, flow_signal: float,
                            ma50: float, gunluk_getiri: float, direnc: float, stop_loss: float,
                            take_profit: float, fake_rally: bool = False) -> dict:
    tepe_skoru = 0
    if rsi > 70:
        tepe_skoru += 25
    elif rsi > 62:
        tepe_skoru += 10
    if flow_signal < 0:
        tepe_skoru += 25
    if buy_pressure < 0.48:
        tepe_skoru += 25
    if price >= direnc * 0.98:
        tepe_skoru += 25
    if fake_rally:
        tepe_skoru += 20
    tepe_skoru = min(tepe_skoru, 100)

    kar_koruma_skoru = 0
    if rsi > 70:
        kar_koruma_skoru += 30
    if buy_pressure < 0.45:
        kar_koruma_skoru += 20
    if flow_signal < 0:
        kar_koruma_skoru += 40
    if fake_rally:
        kar_koruma_skoru += 15
    kar_koruma_skoru = min(kar_koruma_skoru, 100)

    if kar_koruma_skoru < 30:
        kar_koruma_durumu = "🟢 Pozisyonu Koru"
    elif kar_koruma_skoru < 60:
        kar_koruma_durumu = "🟡 Yakın Stop Tut"
    else:
        kar_koruma_durumu = "🟠 Kademeli Satış"

    if tepe_skoru <= 25:
        tepe_bolgesi_durumu = "🟢 Normal Bölge"
    elif tepe_skoru <= 50:
        tepe_bolgesi_durumu = "🟡 Dikkat Seviyesi"
    elif tepe_skoru <= 75:
        tepe_bolgesi_durumu = "🟠 Kâr Koru / İzle"
    else:
        tepe_bolgesi_durumu = "🔴 GÜÇLÜ SATIŞ BÖLGESİ"

    zirve_yorgunlugu = "🟢 Normal (Zirve Baskısı Yok)"
    if price > ma50 * 1.08 and rsi > 65 and flow_signal < 0:
        zirve_yorgunlugu = "⚠️ Yükseliş Sürüyor Ama Para Çıkışı Var"

    ex_action = "TUT"
    if flow_signal < -0.15 and buy_pressure < 0.45:
        ex_action = "BEKLE / SAT"
    elif tepe_skoru >= 75:
        ex_action = "KADEMELİ SAT"
    elif tepe_skoru >= 50:
        ex_action = "KÂR KORU / İZLE"

    return {
        "kar_koruma_skoru": round(kar_koruma_skoru),
        "kar_koruma_durumu": kar_koruma_durumu,
        "tepe_skoru": round(tepe_skoru),
        "tepe_bolgesi_durumu": tepe_bolgesi_durumu,
        "zirve_yorgunlugu": zirve_yorgunlugu,
        "exit_strategy_action": ex_action,
        "stop_loss": round(stop_loss, 2),
        "take_profit": round(take_profit, 2),
    }

def institutional_signal_engine(df: pd.DataFrame, adx: float, rsi: float, flow_signal: float,
                                buy_pressure: float, sell_pressure: float, flow_index: float,
                                smart_money: float, fake_rally: bool, bist_bullish: bool) -> dict:
    volatility = float(df["volatility"].iloc[-1]) if "volatility" in df.columns else 0.02

    if adx >= 28:
        if flow_index > 0.08:
            regime = "BOĞA_TREND"
        elif flow_index < -0.08:
            regime = "AYI_TREND"
        else:
            regime = "TREND"
    elif adx <= 20:
        regime = "YATAY"
    else:
        regime = "GEÇİŞ"

    trend_score = float(np.clip(adx * 2.0, 0, 100))
    momentum_score = float(np.clip(100 - abs(rsi - 55) * 2.5, 0, 100))
    flow_score = float(np.clip(((np.clip(flow_signal, -1, 1) + 1) / 2) * 70 + buy_pressure * 30, 0, 100))
    smart_money_score = float(np.clip(smart_money, 0, 100))

    if regime in ["BOĞA_TREND", "TREND"]:
        w_trend, w_flow, w_smart, w_momentum = 0.35, 0.30, 0.20, 0.15
    elif regime == "AYI_TREND":
        w_trend, w_flow, w_smart, w_momentum = 0.20, 0.40, 0.30, 0.10
    elif regime == "YATAY":
        w_trend, w_flow, w_smart, w_momentum = 0.15, 0.30, 0.25, 0.30
    else:
        w_trend, w_flow, w_smart, w_momentum = 0.25, 0.30, 0.25, 0.20

    score = (
        trend_score * w_trend +
        flow_score * w_flow +
        smart_money_score * w_smart +
        momentum_score * w_momentum
    )

    if volatility > 0.05:
        score -= 12
    elif volatility > 0.03:
        score -= 6

    if abs(buy_pressure - sell_pressure) > 0.35:
        score -= 8

    if smart_money > 75:
        score += 8
    elif smart_money < 40:
        score -= 10

    if flow_index > 0.25:
        score += 6
    elif flow_index < -0.25:
        score -= 10

    if fake_rally:
        score -= 12

    if not bist_bullish:
        score -= 8

    score = float(np.clip(score, 0, 100))

    adx_score = min(100.0, adx * 2.0)
    flow_conf = float(np.clip(((flow_signal + 1) / 2) * 100, 0, 100))
    vol_conf = float(np.clip(100 - volatility * 1000, 0, 100))
    confidence = float(np.clip(adx_score * 0.30 + flow_conf * 0.30 + smart_money * 0.25 + vol_conf * 0.15 - (10 if fake_rally else 0), 0, 100))

    trend_power = float(np.clip(adx_score * 0.45 + max(0.0, flow_index) * 100.0 * 0.30 + smart_money * 0.25 - (10 if fake_rally else 0), 0, 100))

    if confidence < 25:
        signal = "⚪ BEKLE"
    elif score >= 82 and bist_bullish:
        signal = "🚀 GÜÇLÜ AL"
    elif score >= 68:
        signal = "🟢 AL"
    elif score >= 48:
        signal = "⚪ BEKLE"
    elif score >= 35:
        signal = "🟠 SAT"
    else:
        signal = "🔴 GÜÇLÜ SAT"

    if regime == "AYI_TREND" and "AL" in signal:
        signal = "⚪ BEKLE"

    return {
        "sinyal": signal,
        "skor": round(score, 2),
        "güven": round(confidence, 2),
        "trend_gucu": round(trend_power, 2),
        "rejim": regime,
    }

def execute_central_decision_engine(result: dict, bist_info: dict) -> dict:
    score_val = float(result.get("score", 50.0))
    tepe_val = float(result.get("tepe_skoru", 25.0))
    flow_idx = float(result.get("flow_index", 0.0))
    suni_kod = result.get("suni_kod", 0)
    str_signal = str(result.get("signal", "")).upper()
    rr_val = float(result.get("rr", 1.0))

    if score_val >= 80:
        grade = "A+"
    elif score_val >= 70:
        grade = "A"
    elif score_val >= 58:
        grade = "B"
    elif score_val >= 48:
        grade = "C"
    elif score_val >= 35:
        grade = "D"
    else:
        grade = "F"

    result["grade"] = grade

    bist_note = ""
    if not bist_info.get("bullish", True):
        bist_note = " ⚠️ BIST 100 endeksi 50 günlük ortalamasının altında seyrettiği için agresif alımlar sınırlandırılmıştır."

    if abs(flow_idx) <= 0.12:
        flow_text = "dengeli bir bantta seyretmekte"
    elif flow_idx < -0.12:
        flow_text = "negatif eğilimli para çıkışı göstermekte"
    else:
        flow_text = "pozitif eğilimli para girişi göstermekte"

    if "AL" in str_signal and rr_val < 1.3:
        result["signal"] = "🟡 İZLE (DÜŞÜK R/R)"
        result["strategy_action"] = "DESTEK BEKLE"
        result["ai_comment"] = (
            f"⚖️ RİSK KONTROLÜ: Teknik görünüm pozitif olsa da mevcut fiyattan açılacak işlemde "
            f"Getiri/Risk oranı ({rr_val:.2f}) hedef seviyenin (1.30) altındadır. "
            f"Stop-loss ({result['stop_loss']:.2f} ₺) mesafesi dikkate alınarak geri çekilmelerde kademeli takip önerilir.{bist_note}"
        )
        return result

    if tepe_val >= 65 and ("AL" in str_signal or suni_kod == 1):
        result["signal"] = "🟠 KÂR KORU / İZLE"
        result["strategy_action"] = "DİRENÇ BÖLGESİ - YENİ ALIM RİSKLİ"
        result["ai_comment"] = (
            f"🚨 ZİRVE UYARISI: Hisse direnç bölgesine yakın (Tepe Skoru: %{tepe_val:.0f}) ve para akışı {flow_text}. "
            f"Karne notu ({grade}) ile birlikte bu bölgede yeni maliyetlenme yerine mevcut pozisyonlarda "
            f"{result['stop_loss']:.2f} ₺ stop seviyesiyle kâr koruma önceliklidir.{bist_note}"
        )
    elif "AL" in str_signal:
        result["strategy_action"] = "KADEMELİ ALIM / TREND TAKİBİ"
        result["ai_comment"] = (
            f"✅ ONAYLI GÖRÜNÜM: Para akışı {flow_text} (Flow: {flow_idx:.3f}) ve hisse karne notu ({grade}) "
            f"trendi desteklemektedir. Dinamik zarar-kes (Stop-Loss) seviyesi {result['stop_loss']:.2f} ₺, "
            f"kısa vadeli hedef bölge {result['take_profit']:.2f} ₺ olarak hesaplanmıştır.{bist_note}"
        )
    elif "SAT" in str_signal:
        result["strategy_action"] = "DEFANSİF KAL / RİSK AZALT"
        result["ai_comment"] = (
            f"🔻 SATIŞ BASKISI: Para akışı {flow_text} (Flow: {flow_idx:.3f}) ve karne notu ({grade}) zayıf görünüm sunmaktadır. "
            f"Fiyat {result['stop_loss']:.2f} ₺ desteği altında kalıcılık sağlarsa düşüş derinleşebilir.{bist_note}"
        )
    else:
        result["strategy_action"] = "YATAY İZLEME / KIRILIM BEKLE"
        result["ai_comment"] = (
            f"ℹ️ DENGELİ / KARARSIZ REJİM: Para akışı {flow_text} (Flow: {flow_idx:.3f}) olup net bir yön kırılımı henüz oluşmamıştır. "
            f"Karne notu ({grade}). {result['destek']:.2f} ₺ desteği ve {result['direnc']:.2f} ₺ direnci arasında izleme önerilir.{bist_note}"
        )

    return result

# =============================================================================
# 8. ANA ANALİZ PIPELINE'I
# =============================================================================
def analyze(df: pd.DataFrame, model: dict | None, features: list, symbol: str = "THYAO") -> dict | None:
    if df is None or len(df) < 30:
        return None

    df = _clean_yfinance_df(df)

    live_price, price_source = get_live_price(symbol)
    if live_price and live_price > 0:
        close = float(live_price)
        idx = df.index[-1]
        df.loc[idx, "close"] = close
        df.loc[idx, "high"] = max(float(df.loc[idx, "high"]), close)
        df.loc[idx, "low"] = min(float(df.loc[idx, "low"]), close)
    else:
        close = float(df["close"].iloc[-1])

    df = add_indicators(df)

    rsi = float(df["rsi"].iloc[-1])
    adx = float(df["adx"].iloc[-1])
    atr = float(df["atr"].iloc[-1])
    ma50 = float(df["ma50"].iloc[-1])

    proba = 0.50
    ai_active = False
    if model is not None and isinstance(model, dict):
        try:
            valid_features = [f for f in features if f in df.columns]
            if len(valid_features) == len(features):
                X = df[features].iloc[-1:].values
                probs = []
                for key in ["xgb", "lgbm"]:
                    m = model.get(key)
                    if m is not None and hasattr(m, "predict_proba"):
                        probs.append(float(m.predict_proba(X)[0][1]))
                if probs:
                    proba = float(np.clip(sum(probs) / len(probs), 0.05, 0.95))
                    ai_active = True
        except Exception:
            proba = 0.50

    flow = _calculate_order_flow(df)
    flow_index = flow["flow_index"]
    flow_signal = flow["flow_signal"]
    smart_money = _calculate_smart_money(rsi=rsi, adx=adx, flow_signal=flow_signal)

    bist_info = get_bist100_status()
    fake_rally = (flow["suni_kod"] == 1)

    engine = institutional_signal_engine(
        df=df, adx=adx, rsi=rsi,
        flow_signal=flow_signal,
        buy_pressure=flow["buy_pressure"],
        sell_pressure=flow["sell_pressure"],
        flow_index=flow_index,
        smart_money=smart_money,
        fake_rally=fake_rally,
        bist_bullish=bist_info["bullish"]
    )

    raw_score = engine["skor"]
    if ai_active:
        raw_score = float(np.clip(raw_score * 0.80 + (proba * 100) * 0.20, 0, 100))

    destek, direnc, stop_loss, take_profit, rr = _calculate_risk_metrics(df, close, atr)

    gunluk_getiri = 0.0
    if len(df) >= 2:
        prev_close = float(df["close"].iloc[-2])
        if prev_close > 0:
            gunluk_getiri = ((close - prev_close) / prev_close) * 100

    exit_data = calculate_exit_strategy(
        price=close, rsi=rsi, buy_pressure=flow["buy_pressure"],
        flow_signal=flow_signal, ma50=ma50, gunluk_getiri=gunluk_getiri,
        direnc=direnc, stop_loss=stop_loss, take_profit=take_profit,
        fake_rally=fake_rally
    )

    trend_text = "🟢 Yükseliş Trendi" if (close > ma50 and adx > 20) else ("🔴 Düşüş Eğilimi" if close < ma50 else "⚪ Yatay / Kararsız")

    result = {
        "price": close,
        "price_source": price_source,
        "gunluk_getiri": gunluk_getiri,
        "rsi": rsi,
        "adx": adx,
        "atr": atr,
        "flow": flow_index,
        "flow_index": flow_index,
        "raw_today_volume": flow["raw_today_volume"],
        "avg_volume_20": flow["avg_volume_20"],
        "vol_ratio": flow["vol_ratio"],
        "buy_volume": flow["buy_volume"],
        "sell_volume": flow["sell_volume"],
        "buy_pressure": flow["buy_pressure"],
        "sell_pressure": flow["sell_pressure"],
        "avg_turnover_tl": flow["avg_turnover_tl"],
        "smart_money": smart_money,
        "guven_skoru": engine["güven"],
        "trend_power": engine["trend_gucu"],
        "score": raw_score,
        "stock_score": raw_score,
        "signal": engine["sinyal"],
        "destek": destek,
        "direnc": direnc,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "rr": rr,
        "trend_text": trend_text,
        "kalicilik_durumu": flow["kalicilik_durumu"],
        "suni_hareket": flow["kalicilik_durumu"],
        "suni_kod": flow["suni_kod"],
        "ai_active": ai_active,
        "ai_proba": proba,
        "bist_info": bist_info,
        **exit_data
    }

    return execute_central_decision_engine(result, bist_info)

# =============================================================================
# 9. MOBİL OPTİMİZASYONLU PLOTLY TEKNİK GRAFİK
# =============================================================================
def create_technical_chart(df: pd.DataFrame):
    if df is None or df.empty:
        return None
    df_chart = add_indicators(df)

    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_width=[0.20, 0.15, 0.15, 0.50]
    )

    fig.add_trace(
        go.Candlestick(
            x=df_chart.index,
            open=df_chart["open"],
            high=df_chart["high"],
            low=df_chart["low"],
            close=df_chart["close"],
            name="Fiyat",
            increasing_line_color="#00E676",
            decreasing_line_color="#FF5252"
        ), row=1, col=1
    )

    fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart["ma50"], line=dict(color="#29B6F6", width=1.4), name="MA 50"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart["ma200"], line=dict(color="#FFCA28", width=1.8), name="MA 200"), row=1, col=1)

    vol_colors = ["#00E676" if c >= o else "#FF5252" for o, c in zip(df_chart["open"], df_chart["close"])]
    fig.add_trace(go.Bar(x=df_chart.index, y=df_chart["volume"], marker_color=vol_colors, opacity=0.7, name="Hacim"), row=2, col=1)

    fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart["rsi"], line=dict(color="#E040FB", width=1.8), name="RSI"), row=3, col=1)
    fig.add_shape(type="line", x0=df_chart.index[0], x1=df_chart.index[-1], y0=70, y1=70, line=dict(color="rgba(255,82,82,0.4)", width=1, dash="dash"), row=3, col=1)
    fig.add_shape(type="line", x0=df_chart.index[0], x1=df_chart.index[-1], y0=30, y1=30, line=dict(color="rgba(0,230,118,0.4)", width=1, dash="dash"), row=3, col=1)

    fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart["macd"], line=dict(color="#29B6F6", width=1.4), name="MACD"), row=4, col=1)
    fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart["macd_signal"], line=dict(color="#FF9100", width=1.4), name="Sinyal"), row=4, col=1)
    hist_colors = ["#00E676" if v >= 0 else "#FF5252" for v in df_chart["macd_hist"]]
    fig.add_trace(go.Bar(x=df_chart.index, y=df_chart["macd_hist"], marker_color=hist_colors, name="Hist"), row=4, col=1)

    fig.update_layout(
        template="plotly_dark",
        height=560,
        margin=dict(l=35, r=10, t=30, b=20),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=10)),
        hovermode="x",
        dragmode=False
    )
    fig.update_xaxes(rangeslider_visible=False, fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig

def safe_float(val, default=0.0):
    try:
        return float(val) if val is not None else default
    except (ValueError, TypeError):
        return default

def format_lot(val: float) -> str:
    if val >= 1e6:
        return f"{val/1e6:.2f}M Lot"
    elif val >= 1e3:
        return f"{val/1e3:.1f}K Lot"
    return f"{val:.0f} Lot"

# =============================================================================
# 10. MOBİL UYUMLU STREAMLIT ARAYÜZÜ (iOS / ANDROID SAFARI OPTİMİZE)
# =============================================================================
if IS_STREAMLIT:
    st.set_page_config(page_title="Borsa Mobil", layout="centered", initial_sidebar_state="collapsed")

    st.markdown("""
        <style>
        .stApp {
            background-color: #0E1117;
            color: #FFFFFF;
        }
        [data-testid="stMainBlockContainer"] {
            padding-top: 0.8rem !important;
            padding-bottom: 3rem !important;
            padding-left: 0.75rem !important;
            padding-right: 0.75rem !important;
            max-width: 100% !important;
        }

        /* iOS Safari Auto-Zoom ve Odak Kilitlenme Koruması */
        input, textarea, select, [data-baseweb="input"] input {
            font-size: 16px !important;
            line-height: 1.4 !important;
            min-height: 44px !important;
        }

        div.stFormSubmitButton > button, div.stButton > button {
            background: linear-gradient(135deg, #0F8A72 0%, #134E56 100%) !important;
            color: #FFFFFF !important;
            width: 100% !important;
            min-height: 46px !important;
            font-size: 16px !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
            border: none !important;
            box-shadow: 0 3px 8px rgba(0, 0, 0, 0.35) !important;
        }

        div[data-baseweb="tab-list"] {
            gap: 4px !important;
            overflow-x: auto !important;
            white-space: nowrap !important;
            padding-bottom: 4px !important;
        }
        button[data-baseweb="tab"] {
            font-size: 13px !important;
            padding: 8px 10px !important;
            font-weight: 600 !important;
        }

        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 8px;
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
            color: #9AA5B4;
            margin-bottom: 3px;
            font-weight: 600;
        }
        .kpi-value {
            font-size: 15px;
            font-weight: 800;
            color: #FFFFFF;
        }

        @media screen and (max-width: 480px) {
            input, textarea, select, [data-baseweb="input"] input {
                font-size: 16px !important;
            }
            h1 { font-size: 1.45rem !important; }
            h3 { font-size: 1.1rem !important; margin-top: 0.9rem !important; }
        }
        </style>
    """, unsafe_allow_html=True)

    tr_zamani = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%H:%M:%S")
    piyasa_durum_etiket = "🟢 Seans Açık" if is_market_open(strict=True) else "🔴 Seans Kapalı"
    st.markdown(f"""
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
            <span style="font-size:19px; font-weight:800; color:#FFFFFF;">📈 Borsa Mobil</span>
            <span style="font-size:11px; color:#B0BEC5; background:#181C24; padding:4px 8px; border-radius:6px;">{piyasa_durum_etiket} | {tr_zamani}</span>
        </div>
    """, unsafe_allow_html=True)

    sekme1, sekme2, sekme3, sekme4, sekme5 = st.tabs(["HİSSE ANALİZ", "PORTFÖY", "MEGA RADAR", "MEGA 2", "YAPAY ZEKA"])

    with sekme1:
        if "aktif_hisse" not in st.session_state:
            st.session_state.aktif_hisse = ""

        if st.session_state.aktif_hisse and is_market_open(strict=True):
            st_autorefresh(interval=30000, key="refresh_mobil_live")

        with st.form(key="hisse_arama_formu", clear_on_submit=True):
            hisse_input = st.text_input(
                "Hisse Kodu (Örn: THYAO, MIATK, ASELS):",
                placeholder="Hisse kodunu yazın..."
            )
            submit_button = st.form_submit_button("🔍 Anlık Analiz Et")
            if submit_button and hisse_input:
                st.session_state.aktif_hisse = hisse_input.strip().upper().replace(".IS", "")
                st.rerun()

        if st.session_state.aktif_hisse:
            hisse_temiz = st.session_state.aktif_hisse
            sembol = f"{hisse_temiz}.IS"

            with st.spinner(f"{hisse_temiz} anlık verileri çekiliyor..."):
                df_st = get_history_data(sembol, period="1y", interval="1d")
                if df_st is None or df_st.empty:
                    df_st = get_history_data(hisse_temiz, period="1y", interval="1d")
                model_st = load_model()

            if df_st is None or df_st.empty:
                st.error(f"❌ {sembol} için veri çekilemedi. Hisse kodunu kontrol edin.")
            else:
                result = analyze(df_st, model_st, MODEL_FEATURES, symbol=hisse_temiz)

                if not result:
                    st.warning("⚠️ Yeterli geçmiş veri bulunamadığı için analiz tamamlanamadı.")
                else:
                    bist_info = result.get("bist_info", {})
                    bist_badge = "🟢 Pozitif" if bist_info.get("bullish") else "🔴 Zayıf (MA50 Altı)"
                    gunluk_degisim = safe_float(result.get("gunluk_getiri"))
                    degisim_renk = "#00E676" if gunluk_degisim >= 0 else "#FF5252"
                    degisim_isaret = "+" if gunluk_degisim >= 0 else ""
                    kaynak_etiket = result.get("price_source", "Anlık")

                    # Üst Özet Başlık Kartı
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #134E56 0%, #181C24 100%); padding: 14px; border-radius: 12px; margin-bottom: 12px; border: 1px solid #263842;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <div>
                                <div style="font-size: 22px; font-weight: 900; color: #FFFFFF;">{hisse_temiz}</div>
                                <div style="font-size: 11px; color: #B0BEC5;">BIST 100: {bist_badge}</div>
                                <div style="font-size: 10px; color: #80CBC4; margin-top:2px;">📡 {kaynak_etiket}</div>
                            </div>
                            <div style="text-align:right;">
                                <div style="font-size: 23px; font-weight: 900; color: #FFFFFF;">{safe_float(result.get('price')):.2f} ₺</div>
                                <div style="font-size: 14px; font-weight: 700; color: {degisim_renk};">{degisim_isaret}{gunluk_degisim:.2f}%</div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Karar Sinyal Kutusu
                    sinyal_metni = result.get("signal", "BEKLE").upper()
                    if "AL" in sinyal_metni and "İZLE" not in sinyal_metni:
                        box_color = "#1B5E20"
                        border_color = "#00E676"
                    elif "SAT" in sinyal_metni:
                        box_color = "#7F0000"
                        border_color = "#FF5252"
                    else:
                        box_color = "#8D4004"
                        border_color = "#FFB300"

                    st.markdown(f"""
                    <div style="background:{box_color}; border: 1px solid {border_color}; padding:14px; border-radius:10px; text-align:center; font-size:20px; font-weight:800; color:white; margin-bottom:12px;">
                        🚦 {sinyal_metni}
                    </div>
                    """, unsafe_allow_html=True)

                    # 3'lü Kompakt KPI Izgarası
                    st.markdown(f"""
                    <div class="kpi-grid">
                        <div class="kpi-card">
                            <div class="kpi-label">📈 RSI (14)</div>
                            <div class="kpi-value">{safe_float(result.get('rsi')):.1f}</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">📉 ADX</div>
                            <div class="kpi-value">{safe_float(result.get('adx')):.1f}</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">🏷️ Karne</div>
                            <div class="kpi-value">{result.get('grade', 'C')} ({safe_float(result.get('score')):.0f})</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">🌊 Para Akışı</div>
                            <div class="kpi-value">%{safe_float(result.get('flow'))*100:.1f}</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">💼 Akıllı Para</div>
                            <div class="kpi-value">{safe_float(result.get('smart_money')):.0f}/100</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">⚖️ R/R Oranı</div>
                            <div class="kpi-value">{safe_float(result.get('rr')):.2f}</div>
                        </div>
                        <div class="kpi-card" style="border-color:#EF5350;">
                            <div class="kpi-label">🛑 Stop-Loss</div>
                            <div class="kpi-value" style="color:#FF8A80;">{safe_float(result.get('stop_loss')):.2f} ₺</div>
                        </div>
                        <div class="kpi-card" style="border-color:#66BB6A;">
                            <div class="kpi-label">🎯 Hedef</div>
                            <div class="kpi-value" style="color:#B9F6CA;">{safe_float(result.get('take_profit')):.2f} ₺</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">🛡️ Güven</div>
                            <div class="kpi-value">%{safe_float(result.get('guven_skoru')):.0f}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Gerçek Toplam Hacim & Tahmini Alıcı/Satıcı Baskısı Paneli
                    raw_vol = safe_float(result.get("raw_today_volume"))
                    avg_vol = safe_float(result.get("avg_volume_20"))
                    vol_ratio = safe_float(result.get("vol_ratio"), 1.0)
                    buy_pct = safe_float(result.get("buy_pressure"), 0.5) * 100
                    sell_pct = safe_float(result.get("sell_pressure"), 0.5) * 100
                    buy_lot_est = format_lot(safe_float(result.get("buy_volume")))
                    sell_lot_est = format_lot(safe_float(result.get("sell_volume")))
                    total_lot_str = format_lot(raw_vol)
                    avg_lot_str = format_lot(avg_vol)

                    suni_kod = result.get("suni_kod", 0)
                    status_color = "#00E676" if suni_kod == 2 else ("#FFB300" if suni_kod in [1, -1] else "#90A4AE")

                    st.markdown(f"""
                    <div style="background-color: #181C24; padding: 12px; border-radius: 10px; border-left: 4px solid {status_color}; margin-bottom: 10px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-size: 11px; color: #9AA5B4; font-weight: bold;">📊 HACİM & İŞTAH ANALİZİ</span>
                            <span style="font-size: 11px; color: #80CBC4; font-weight: 700;">Ort. Göre: {vol_ratio:.2f}x</span>
                        </div>
                        <div style="font-size: 14px; font-weight: 800; color: white; margin-top: 3px; margin-bottom: 8px;">
                            {result.get('kalicilik_durumu')}
                        </div>
                        <div style="display:flex; justify-content:space-between; font-size: 12px; color: #CFD8DC; margin-bottom: 6px;">
                            <span><b>Gerçek Toplam:</b> {total_lot_str}</span>
                            <span><b>20G Ort:</b> {avg_lot_str}</span>
                        </div>
                        <div style="display:flex; justify-content:space-between; font-size: 11px; font-weight: 700; margin-bottom: 4px;">
                            <span style="color:#00E676;">🟢 Alıcı Baskısı: %{buy_pct:.1f} (~{buy_lot_est})</span>
                            <span style="color:#FF5252;">🔴 Satıcı: %{sell_pct:.1f} (~{sell_lot_est})</span>
                        </div>
                        <div style="width: 100%; height: 8px; background-color: #FF5252; border-radius: 4px; overflow: hidden;">
                            <div style="width: {buy_pct:.1f}%; height: 100%; background-color: #00E676;"></div>
                        </div>
                        <div style="font-size: 10px; color: #78909C; margin-top: 4px;">
                            *Toplam hacim kesin BIST verisidir; alıcı/satıcı dağılımı gün içi fiyat konumuna göre tahmini hesaplanır.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Risk & Tepe Analizi Kartı
                    tepe_skoru = result.get("tepe_skoru", 0)
                    exit_color = "#00E676" if tepe_skoru <= 25 else ("#FFEB3B" if tepe_skoru <= 50 else ("#FF9800" if tepe_skoru <= 75 else "#FF5252"))
                    st.markdown(f"""
                    <div style="background-color: #181C24; padding: 12px; border-radius: 10px; border-left: 4px solid {exit_color}; margin-bottom: 12px;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom:6px;">
                            <span style="font-size: 12px; color: #B0BEC5; font-weight: bold;">🎯 RİSK & TEPE ANALİZİ</span>
                            <span style="background-color: {exit_color}; color: #000; padding: 2px 8px; border-radius: 8px; font-size: 11px; font-weight: 800;">
                                TEPE: %{tepe_skoru}
                            </span>
                        </div>
                        <div style="font-size: 13px; color: #E0E0E0; line-height: 1.5;">
                            • <b>Durum:</b> {result.get('tepe_bolgesi_durumu')}<br>
                            • <b>Kâr Koruma:</b> {result.get('kar_koruma_durumu')}<br>
                            • <b>Aksiyon:</b> <span style="color:{exit_color}; font-weight:700;">{result.get('exit_strategy_action')}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Strateji Raporu
                    st.markdown("### 🤖 Strateji & Risk Raporu")
                    st.info(result.get("ai_comment", ""))

                    # Grafik
                    st.markdown("### 📈 Teknik Grafik (Son 75 Gün)")
                    df_chart_data = df_st.tail(75) if len(df_st) > 75 else df_st
                    fig = create_technical_chart(df_chart_data)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True, config={
                            "displayModeBar": False,
                            "responsive": True,
                            "scrollZoom": False,
                            "staticPlot": False
                        })

                    if st.checkbox("Geliştirici Detayları (Debug)"):
                        st.json(result)

