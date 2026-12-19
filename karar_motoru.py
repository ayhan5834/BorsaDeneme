# -*- coding: utf-8 -*-
"""BIST karar motoru: veri normalizasyonu, piyasa filtresi, hacim ve sinyal."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_float(value, default=None):
    try:
        result = float(value)
        return result if np.isfinite(result) else default
    except (TypeError, ValueError, OverflowError):
        return default


def normalize_ohlcv(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Yahoo Finance dahil farklı kaynaklardan gelen OHLCV verisini standartlaştırır."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    data = df.copy()
    if isinstance(data.columns, pd.MultiIndex):
        # yfinance sürümüne göre OHLCV alanları ilk veya son seviyede olabilir.
        wanted = {"open", "high", "low", "close", "volume"}
        chosen = None
        for level in range(data.columns.nlevels):
            vals = {str(x).strip().lower() for x in data.columns.get_level_values(level)}
            if wanted.issubset(vals):
                chosen = level
                break
        if chosen is None:
            data.columns = data.columns.get_level_values(0)
        else:
            data.columns = data.columns.get_level_values(chosen)
    data = data.loc[:, ~data.columns.duplicated()]
    rename = {}
    for col in data.columns:
        name = str(col).strip().lower()
        if name in {"open", "high", "low", "close", "volume"}:
            rename[col] = name.capitalize()
    data = data.rename(columns=rename)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not set(required).issubset(data.columns):
        return None
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    data = data.dropna(subset=["Open", "High", "Low", "Close"])
    data["Volume"] = data["Volume"].fillna(0).clip(lower=0)
    valid = (
        (data["Open"] > 0) & (data["High"] > 0) & (data["Low"] > 0)
        & (data["Close"] > 0) & (data["High"] >= data["Low"])
        & (data["High"] >= data[["Open", "Close"]].max(axis=1))
        & (data["Low"] <= data[["Open", "Close"]].min(axis=1))
    )
    data = data.loc[valid]
    return data if not data.empty else None


def _market_result(status="NÖTR", bullish=False, data_ok=False, msg="BIST 100 verisi yok (NÖTR kilit) ⚪"):
    return {"status": status, "bullish": bool(bullish), "allow_buy": bool(bullish and data_ok),
            "data_ok": bool(data_ok), "msg": msg}


def evaluate_market_filter(bist_df: pd.DataFrame | None) -> dict:
    data = normalize_ohlcv(bist_df)
    if data is None or len(data) < 50:
        return _market_result(msg="BIST 100 için yeterli veri yok (NÖTR kilit) ⚪")
    close = data["Close"]
    ma50 = _safe_float(close.rolling(50, min_periods=50).mean().iloc[-1])
    last = _safe_float(close.iloc[-1])
    if ma50 is None or last is None:
        return _market_result(msg="BIST 100 göstergesi hesaplanamadı (NÖTR kilit) ⚪")
    bullish = last >= ma50
    return _market_result(
        status="POZİTİF" if bullish else "TEMKİNLİ", bullish=bullish, data_ok=True,
        msg=f"BIST 100 ({last:,.0f}) {'MA50 üzerinde' if bullish else 'MA50 altında'} ({ma50:,.0f}) {'🟢' if bullish else '🔴'}",
    )


def compute_volume_and_clv(df: pd.DataFrame | None, is_intraday: bool = False,
                           elapsed_session_ratio: float | None = None) -> dict:
    empty = {"prev_vol_avg20": None, "tl_vol_avg20": None, "vol_ratio": None,
             "intraday_pace": None, "clv_flow": 0.0, "clv_buy_pct": 50.0,
             "clv_sell_pct": 50.0, "vol_confirmed": False, "volume_status": "VERİ YETERSİZ"}
    data = normalize_ohlcv(df)
    if data is None or len(data) < 21:
        return empty
    high, low, close, vol = data["High"], data["Low"], data["Close"], data["Volume"]
    prev_avg = _safe_float(vol.shift(1).rolling(20, min_periods=20).mean().iloc[-1])
    tl_avg = _safe_float((close * vol).shift(1).rolling(20, min_periods=20).mean().iloc[-1])
    last_vol = _safe_float(vol.iloc[-1], 0.0)
    vol_ratio = None
    pace = None
    if prev_avg is not None and prev_avg > 0:
        if is_intraday:
            elapsed = _safe_float(elapsed_session_ratio)
            if elapsed is not None and 0 < elapsed <= 1:
                pace = round(last_vol / (prev_avg * elapsed), 2)
        else:
            vol_ratio = last_vol / prev_avg
    # Seans içi son günlük bar henüz tamamlanmadığı için CLV hesabından çıkarılır.
    clv_data = data.iloc[:-1] if is_intraday and len(data) > 1 else data
    rng = (clv_data["High"] - clv_data["Low"]).replace(0, np.nan)
    clv = ((clv_data["Close"] - clv_data["Low"]) -
           (clv_data["High"] - clv_data["Close"])) / rng
    flow = _safe_float(clv.dropna().tail(10).mean(), 0.0)
    buy = round(float(np.clip((flow + 1) * 50, 0, 100)), 1)
    confirmed = bool(not is_intraday and vol_ratio is not None and vol_ratio >= 1.2 and buy >= 55)
    status = "SEANS İÇİ (KİLİTLİ)" if is_intraday else ("HACİM ONAYLI" if confirmed else "HACİM ONAYSIZ")
    return {"prev_vol_avg20": prev_avg, "tl_vol_avg20": tl_avg,
            "vol_ratio": round(float(vol_ratio), 2) if vol_ratio is not None else None,
            "intraday_pace": pace, "clv_flow": round(flow, 3), "clv_buy_pct": buy,
            "clv_sell_pct": round(100 - buy, 1), "vol_confirmed": confirmed,
            "volume_status": status}


def decide_signal(mkt: dict, trend: dict, vol_info: dict, risk: dict) -> str:
    close = _safe_float(risk.get("close"))
    stop = _safe_float(risk.get("stop_loss"))
    rr = _safe_float(risk.get("rr_ratio"), 0.0)
    ma50 = _safe_float(trend.get("ma50"))
    adx = _safe_float(trend.get("adx"), 0.0)
    rsi = _safe_float(trend.get("rsi"), 50.0)
    resist = _safe_float(trend.get("resist_20"))
    bullish = bool(mkt.get("bullish", False))
    allow_buy = bool(mkt.get("allow_buy", False)) and bool(mkt.get("data_ok", False))
    breakdown = bool(trend.get("bearish_breakdown", False))
    confirmed = bool(vol_info.get("vol_confirmed", False))
    if close is None or stop is None:
        return "VERİ YETERSİZ"
    if close <= 0 or stop <= 0 or stop >= close:
        return "VERİ HATASI"
    if close <= stop or (ma50 is not None and close < ma50 * 0.95 and rsi < 35):
        return "SAT"
    if not allow_buy or not bullish:
        return "UZAK DUR" if breakdown and not confirmed else "BEKLE"
    if adx < 18 or rr < 1.2:
        return "BEKLE"
    above_ma50 = ma50 is None or close >= ma50
    if (above_ma50 and adx >= 25 and 45 <= rsi <= 68 and confirmed
            and rr >= 1.8 and resist is not None and close > resist):
        return "GÜÇLÜ AL"
    if above_ma50 and adx >= 20 and confirmed and rr >= 1.5:
        return "AL"
    return "BEKLE"
