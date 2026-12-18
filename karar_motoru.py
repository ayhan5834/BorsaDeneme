# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd


def _safe_float(value, default=None):
    try:
        result = float(value)
        return result if np.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def normalize_ohlcv(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None or df.empty:
        return None
    data = df.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.loc[:, ~data.columns.duplicated()]
    rename_map = {}
    for col in data.columns:
        low = str(col).strip().lower()
        if low == "open":
            rename_map[col] = "Open"
        elif low == "high":
            rename_map[col] = "High"
        elif low == "low":
            rename_map[col] = "Low"
        elif low == "close":
            rename_map[col] = "Close"
        elif low == "volume":
            rename_map[col] = "Volume"
    data = data.rename(columns=rename_map)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not set(required).issubset(data.columns):
        return None
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["Close"]).ffill().bfill()
    return data if not data.empty else None


def evaluate_market_filter(bist_df: pd.DataFrame | None) -> dict:
    data = normalize_ohlcv(bist_df)
    if data is None:
        return {
            "status": "NÖTR",
            "bullish": False,
            "allow_buy": False,
            "data_ok": False,
            "msg": "BIST 100 verisi yok (NÖTR kilit) ⚪",
        }

    close = data["Close"]
    if len(close) < 50:
        return {
            "status": "NÖTR",
            "bullish": False,
            "allow_buy": False,
            "data_ok": False,
            "msg": "BIST 100 için yeterli veri yok (NÖTR kilit) ⚪",
        }

    ma50 = _safe_float(close.rolling(50, min_periods=50).mean().iloc[-1])
    last_close = _safe_float(close.iloc[-1])
    if ma50 is None or last_close is None:
        return {
            "status": "NÖTR",
            "bullish": False,
            "allow_buy": False,
            "data_ok": False,
            "msg": "BIST 100 göstergesi hesaplanamadı (NÖTR kilit) ⚪",
        }

    bullish = last_close >= ma50
    return {
        "status": "POZİTİF" if bullish else "TEMKİNLİ",
        "bullish": bullish,
        "allow_buy": bullish,
        "data_ok": True,
        "msg": (
            f"BIST 100 ({last_close:,.0f}) "
            f"{'üstünde' if bullish else 'altında'} "
            f"MA50 ({ma50:,.0f}) {'🟢' if bullish else '🔴'}"
        ),
    }


def compute_volume_and_clv(
    df: pd.DataFrame | None,
    is_intraday: bool = False,
    elapsed_session_ratio: float | None = None,
) -> dict:
    empty = {
        "prev_vol_avg20": None,
        "tl_vol_avg20": None,
        "vol_ratio": None,
        "intraday_pace": None,
        "clv_flow": 0.0,
        "clv_buy_pct": 50.0,
        "clv_sell_pct": 50.0,
        "vol_confirmed": False,
        "volume_status": "VERİ YETERSİZ",
    }

    data = normalize_ohlcv(df)
    if data is None or len(data) < 21:
        return empty

    high = data["High"]
    low = data["Low"]
    close = data["Close"]
    vol = data["Volume"]

    prev_vol_avg20 = _safe_float(vol.shift(1).rolling(20, min_periods=20).mean().iloc[-1])
    tl_vol_avg20 = _safe_float((close * vol).shift(1).rolling(20, min_periods=20).mean().iloc[-1])
    last_vol = _safe_float(vol.iloc[-1], 0.0)

    vol_ratio = None
    intraday_pace = None

    if prev_vol_avg20 is not None and prev_vol_avg20 > 0:
        if is_intraday:
            ratio = _safe_float(elapsed_session_ratio)
            if ratio is not None and 0 < ratio <= 1:
                expected = prev_vol_avg20 * ratio
                if expected > 0:
                    intraday_pace = round(last_vol / expected, 2)
        else:
            vol_ratio = last_vol / prev_vol_avg20

    rng = (high - low).replace(0, np.nan)
    clv = ((close - low) - (high - close)) / rng
    clv_flow = _safe_float(clv.dropna().tail(10).mean(), 0.0)
    clv_buy_pct = round(float(np.clip((clv_flow + 1.0) * 50.0, 0.0, 100.0)), 1)
    clv_sell_pct = round(100.0 - clv_buy_pct, 1)

    # Seans tamamlanmadan hacim teyidi (vol_confirmed) kilitli kalır.
    vol_confirmed = bool(
        (not is_intraday)
        and vol_ratio is not None
        and vol_ratio >= 1.2
        and clv_buy_pct >= 55.0
    )

    if is_intraday:
        status = "SEANS İÇİ (KİLİTLİ)"
    elif vol_confirmed:
        status = "HACİM ONAYLI"
    else:
        status = "HACİM ONAYSIZ"

    return {
        "prev_vol_avg20": prev_vol_avg20,
        "tl_vol_avg20": tl_vol_avg20,
        "vol_ratio": round(vol_ratio, 2) if vol_ratio is not None else None,
        "intraday_pace": intraday_pace,
        "clv_flow": round(clv_flow, 3),
        "clv_buy_pct": clv_buy_pct,
        "clv_sell_pct": clv_sell_pct,
        "vol_confirmed": vol_confirmed,
        "volume_status": status,
    }


def decide_signal(mkt: dict, trend: dict, vol_info: dict, risk: dict) -> str:
    close = _safe_float(risk.get("close"))
    stop = _safe_float(risk.get("stop_loss"))
    rr = _safe_float(risk.get("rr_ratio"), 0.0)

    ma50 = _safe_float(trend.get("ma50"))
    adx = _safe_float(trend.get("adx"), 0.0)
    rsi = _safe_float(trend.get("rsi"), 50.0)
    resist = _safe_float(trend.get("resist_20"))

    bullish = bool(mkt.get("bullish", False))
    allow_buy = bool(mkt.get("allow_buy", False))
    bearish_breakdown = bool(trend.get("bearish_breakdown", False))
    vol_confirmed = bool(vol_info.get("vol_confirmed", False))

    if close is None or stop is None:
        return "VERİ YETERSİZ"
    if close <= 0 or stop <= 0 or stop >= close:
        return "VERİ HATASI"

    if close <= stop or (ma50 is not None and close < ma50 * 0.95 and rsi < 35):
        return "SAT"

    if not allow_buy or not bullish:
        return "UZAK DUR" if (bearish_breakdown and not vol_confirmed) else "BEKLE"

    if adx < 18 or rr < 1.2:
        return "BEKLE"

    above_ma50 = (ma50 is None) or (close >= ma50)

    if (
        above_ma50
        and adx >= 25
        and 45 <= rsi <= 68
        and vol_confirmed
        and rr >= 1.8
        and resist is not None
        and close > resist
    ):
        return "GÜÇLÜ AL"

    if above_ma50 and adx >= 20 and vol_confirmed and rr >= 1.5:
        return "AL"

    return "BEKLE"
