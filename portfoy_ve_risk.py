# -*- coding: utf-8 -*-
"""
Portföy ve Lot/Risk Hesaplayıcı Modülü
- Portföydeki hisselerin güncel fiyatlarını TradingView üzerinden otomatik çeker.
- Anlık Kâr/Zarar (₺ ve %) ve Stop-Loss mesafesini hesaplar.
- JSON kalıcı yedekleme ve geri yükleme desteği sunar.
"""

from __future__ import annotations

import json
import os
import re

import pandas as pd
import requests
import streamlit as st

PORTFOLIO_FILE = "bist_portfoy_kayit.json"
SYMBOLS_JSON_FILE = "bist_hisseler.json"


def _clean_symbol(symbol: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", symbol.strip().upper().replace(".IS", ""))


@st.cache_data(ttl=3600, show_spinner=False)
def _load_bist_symbols() -> list[str]:
    """648 hisselik JSON dosyası varsa sembol listesini yükler."""
    if os.path.exists(SYMBOLS_JSON_FILE):
        try:
            with open(SYMBOLS_JSON_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
                items = raw.get("data", []) if isinstance(raw, dict) else raw
                syms = [
                    str(x["s"]).replace("BIST:", "").strip().upper()
                    for x in items
                    if isinstance(x, dict) and "s" in x
                ]
                if syms:
                    return sorted(set(syms))
        except Exception:
            pass
    return []


def _load_portfolio() -> list[dict]:
    if "portfolio_items" in st.session_state:
        return st.session_state["portfolio_items"]
    if os.path.exists(PORTFOLIO_FILE):
        try:
            with open(PORTFOLIO_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    st.session_state["portfolio_items"] = data
                    return data
        except Exception:
            pass
    st.session_state["portfolio_items"] = []
    return []


def _save_portfolio(items: list[dict]) -> None:
    st.session_state["portfolio_items"] = items
    try:
        with open(PORTFOLIO_FILE, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


@st.cache_data(ttl=25, show_spinner=False)
def _fetch_bulk_prices(symbols: tuple[str, ...]) -> dict[str, dict]:
    """Portföydeki tüm hisselerin fiyatlarını tek istekte TradingView Scanner üzerinden çeker."""
    if not symbols:
        return {}
    tickers = [f"BIST:{_clean_symbol(s)}" for s in symbols]
    url = "https://scanner.tradingview.com/turkey/scan"
    payload = {
        "symbols": {"tickers": tickers, "query": {"types": []}},
        "columns": ["name", "close", "change"],
    }
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Content-Type": "application/json",
    }
    result = {}
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=8)
        if resp.status_code == 200:
            for item in resp.json().get("data", []):
                d = item.get("d", [])
                if len(d) >= 3 and d[1] is not None:
                    sym = str(d[0]).strip().upper()
                    result[sym] = {
                        "price": float(d[1]),
                        "change": float(d[2]) if d[2] is not None else 0.0,
                    }
    except Exception:
        pass
    return result


def render_portfoy_sekmesi() -> None:
    st.markdown("#### 💼 Canlı Portföy Takibi")
    items = _load_portfolio()
    bist_symbols = _load_bist_symbols()

    with st.form("portfoy_ekle_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        with c1:
            if bist_symbols:
                sym_in = st.selectbox("Hisse Kodu", options=bist_symbols, index=0)
            else:
                sym_in = st.text_input("Hisse Kodu", placeholder="Örn: MIATK")
            lot_in = st.number_input("Lot Adedi", min_value=1, value=100, step=1)
        with c2:
            cost_in = st.number_input("Maliyet (₺)", min_value=0.01, value=20.00, step=0.05, format="%.2f")
            stop_in = st.number_input("Stop Seviyesi (₺)", min_value=0.0, value=0.0, step=0.05, format="%.2f")

        if st.form_submit_button("➕ Portföye Ekle / Güncelle"):
            clean = _clean_symbol(sym_in)
            if clean:
                updated = False
                for row in items:
                    if row["symbol"] == clean:
                        total_lot = row["lot"] + int(lot_in)
                        avg_cost = (
                            (row["lot"] * row["cost"] + int(lot_in) * float(cost_in))
                            / total_lot
                        )
                        row["lot"] = total_lot
                        row["cost"] = round(avg_cost, 4)
                        if stop_in > 0:
                            row["stop"] = float(stop_in)
                        updated = True
                        break
                if not updated:
                    items.append({
                        "symbol": clean,
                        "lot": int(lot_in),
                        "cost": float(cost_in),
                        "stop": float(stop_in),
                    })
                _save_portfolio(items)
                st.rerun()

    if not items:
        st.info("Portföyünüzde henüz kayıtlı hisse bulunmuyor. Yukarıdan ekleyebilirsiniz.")
        return

    live_map = _fetch_bulk_prices(tuple(r["symbol"] for r in items))

    rows = []
    total_cost = 0.0
    total_value = 0.0

    for r in items:
        sym = r["symbol"]
        lot = r["lot"]
        cost = r["cost"]
        stop = r.get("stop", 0.0)

        live_info = live_map.get(sym)
        curr_price = live_info["price"] if live_info else cost
        day_chg = live_info["change"] if live_info else 0.0

        pos_cost = lot * cost
        pos_val = lot * curr_price
        pnl_tl = pos_val - pos_cost
        pnl_pct = (curr_price / cost - 1) * 100 if cost > 0 else 0.0

        total_cost += pos_cost
        total_value += pos_val

        stop_status = "—"
        if stop > 0:
            stop_status = "🔴 STOP ALTI!" if curr_price <= stop else f"{stop:.2f} ₺"

        rows.append({
            "Sembol": sym,
            "Lot": lot,
            "Maliyet": round(cost, 2),
            "Güncel": round(curr_price, 2),
            "Gün %": f"{day_chg:+.2f}%",
            "K/Z (₺)": round(pnl_tl, 2),
            "K/Z %": f"{pnl_pct:+.2f}%",
            "Stop": stop_status,
        })

    total_pnl = total_value - total_cost
    total_pnl_pct = (total_value / total_cost - 1) * 100 if total_cost > 0 else 0.0

    k1, k2, k3 = st.columns(3)
    k1.metric("Toplam Değer", f"{total_value:,.2f} ₺")
    k2.metric("Toplam Maliyet", f"{total_cost:,.2f} ₺")
    k3.metric("Net Kâr / Zarar", f"{total_pnl:+,.2f} ₺", f"{total_pnl_pct:+.2f}%")

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        del_sym = st.selectbox("Silinecek Hisse", options=[r["symbol"] for r in items])
        if st.button("🗑️ Seçili Hisseyi Sil"):
            items = [r for r in items if r["symbol"] != del_sym]
            _save_portfolio(items)
            st.rerun()
    with col_d2:
        st.download_button(
            "💾 Portföy Yedeği İndir (JSON)",
            data=json.dumps(items, ensure_ascii=False, indent=2),
            file_name="bist_portfoy_yedek.json",
            mime="application/json",
        )


def render_risk_hesaplayici() -> None:
    st.markdown("#### 🧮 Akıllı Lot & Risk Hesaplayıcı")
    st.caption(
        "Toplam sermayenizin işlem başına maksimum risk yüzdesine göre "
        "almanız gereken ideal lot adedini hesaplar."
    )

    c1, c2 = st.columns(2)
    with c1:
        capital = st.number_input("Toplam Sermaye (₺)", min_value=1000.0, value=100_000.0, step=5000.0)
        entry_price = st.number_input("Giriş Fiyatı (₺)", min_value=0.01, value=22.90, step=0.05)
    with c2:
        risk_pct = st.number_input("İşlem Başı Maks. Risk (%)", min_value=0.1, max_value=10.0, value=1.5, step=0.1)
        stop_price = st.number_input("Stop-Loss Fiyatı (₺)", min_value=0.01, value=21.20, step=0.05)

    target_price = st.number_input("Hedef Fiyat (₺)", min_value=0.01, value=26.50, step=0.05)

    risk_per_share = entry_price - stop_price
    if risk_per_share <= 0:
        st.error("Stop-Loss fiyatı giriş fiyatından düşük olmalıdır.")
        return

    max_risk_tl = capital * (risk_pct / 100.0)
    ideal_lots = int(max_risk_tl // risk_per_share)
    position_tl = ideal_lots * entry_price
    potential_profit_tl = ideal_lots * max(target_price - entry_price, 0.0)
    rr_ratio = max(target_price - entry_price, 0.0) / risk_per_share

    m1, m2, m3 = st.columns(3)
    m1.metric("Alınacak Lot", f"{ideal_lots:,} Lot")
    m2.metric("Pozisyon Tutarı", f"{position_tl:,.2f} ₺")
    m3.metric("Risk / Getiri (R/R)", f"{rr_ratio:.2f}x")

    st.info(
        f"**Maksimum Zarar (Stop Olursa):** -{ideal_lots * risk_per_share:,.2f} ₺ "
        f"(Sermayenin %{(ideal_lots * risk_per_share / capital * 100):.2f}'i)\n\n"
        f"**Hedef Kâr (Hedef Gelirse):** +{potential_profit_tl:,.2f} ₺"
    )
