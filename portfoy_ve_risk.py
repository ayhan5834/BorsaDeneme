# -*- coding: utf-8 -*-
"""
Portföy & Stop Takibi + Sermaye Risk/Lot Hesaplayıcı (portfoy_ve_risk.py)
- Aldığınız hisselerin maliyetini, güncel kâr/zarar durumunu ve Stop-Loss mesafesini canlı takip eder.
- Toplam paranıza göre maksimum %1-%2 zarar riskiyle kaç lot almanız gerektiğini hesaplar.
"""

import requests
from io import StringIO
import pandas as pd
import yfinance as yf
import streamlit as st

def _get_live_prices_bulk() -> dict:
    prices = {}
    try:
        url = "https://www.isyatirim.com.tr/tr-tr/analiz/hisse/Sayfalar/default.aspx"
        headers = {"User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)"}
        resp = requests.get(url, headers=headers, timeout=5)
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

def _get_single_price(symbol: str, bulk_prices: dict) -> float | None:
    sym = symbol.strip().upper().replace(".IS", "")
    if sym in bulk_prices:
        return bulk_prices[sym]
    try:
        df = yf.download(f"{sym}.IS", period="5d", interval="1d", auto_adjust=True, progress=False)
        if df is not None and not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            return float(df["Close"].iloc[-1])
    except Exception:
        pass
    return None

# =============================================================================
# 1. PORTFÖY & STOP TAKİP EKRANI
# =============================================================================
def render_portfoy_sekmesi():
    st.markdown("### 💼 Portföy & Stop-Loss Takibi")

    if "portfoy_listesi" not in st.session_state:
        st.session_state.portfoy_listesi = []

    with st.expander("➕ Yeni Hisse / Pozisyon Ekle", expanded=True):
        with st.form("portfoy_ekle_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                hisse = st.text_input("Hisse Kodu:", placeholder="Örn: THYAO")
                adet = st.number_input("Lot Adedi:", min_value=1, value=100, step=10)
            with c2:
                maliyet = st.number_input("Alış Maliyeti (₺):", min_value=0.01, value=10.00, step=0.10, format="%.2f")
                stop_fiyat = st.number_input("Stop-Loss Seviyesi (₺):", min_value=0.01, value=9.20, step=0.10, format="%.2f")

            ekle_btn = st.form_submit_button("💾 Portföye Ekle", use_container_width=True)
            if ekle_btn and hisse:
                kod = hisse.strip().upper().replace(".IS", "")
                st.session_state.portfoy_listesi.append({
                    "hisse": kod,
                    "adet": int(adet),
                    "maliyet": float(maliyet),
                    "stop": float(stop_fiyat)
                })
                st.rerun()

    if not st.session_state.portfoy_listesi:
        st.info("Portföyünüzde henüz kayıtlı hisse yok. Yukarıdan hisse ekleyerek canlı kâr/zarar ve stop takibi yapabilirsiniz.")
        return

    bulk = _get_live_prices_bulk()
    toplam_maliyet = 0.0
    toplam_deger = 0.0

    for idx, item in enumerate(st.session_state.portfoy_listesi):
        kod = item["hisse"]
        adet = item["adet"]
        mal = item["maliyet"]
        stp = item["stop"]

        guncel = _get_single_price(kod, bulk) or mal
        poz_maliyet = adet * mal
        poz_deger = adet * guncel
        kz_tl = poz_deger - poz_maliyet
        kz_yuzde = ((guncel - mal) / mal) * 100 if mal > 0 else 0.0
        stop_mesafe = ((guncel - stp) / guncel) * 100 if guncel > 0 else 0.0

        toplam_maliyet += poz_maliyet
        toplam_deger += poz_deger

        stop_kirildi = guncel <= stp
        kart_renk = "#FF5252" if stop_kirildi else ("#00E676" if kz_tl >= 0 else "#FFB300")
        durum_etiket = "🚨 STOP SEVİYESİ KIRILDI!" if stop_kirildi else (f"🛡️ Stop Mesafesi: %{stop_mesafe:.1f}")

        st.markdown(f"""
        <div style="background:#181C24; border:1px solid #262C3A; border-left:4px solid {kart_renk}; border-radius:10px; padding:12px; margin-bottom:8px;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <span style="font-size:17px; font-weight:900; color:#FFF;">{kod}</span>
                    <span style="font-size:12px; color:#9AA5B4; margin-left:6px;">({adet} Lot)</span>
                </div>
                <div style="text-align:right;">
                    <span style="font-size:16px; font-weight:800; color:#FFF;">{guncel:.2f} ₺</span>
                    <span style="font-size:12px; font-weight:700; color:{kart_renk}; margin-left:4px;">({kz_yuzde:+.2f}%)</span>
                </div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:12px; color:#CFD8DC; margin-top:6px;">
                <span>Maliyet: <b>{mal:.2f} ₺</b></span>
                <span>Stop: <b style="color:#FF8A80;">{stp:.2f} ₺</b></span>
                <span>K/Z: <b style="color:{kart_renk};">{kz_tl:+.2f} ₺</b></span>
            </div>
            <div style="font-size:11px; font-weight:700; color:{kart_renk}; margin-top:5px;">
                {durum_etiket}
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(f"🗑️ {kod} Pozisyonunu Kapat / Sil", key=f"del_pos_{idx}"):
            st.session_state.portfoy_listesi.pop(idx)
            st.rerun()

    genel_kz = toplam_deger - toplam_maliyet
    genel_yuzde = (genel_kz / toplam_maliyet) * 100 if toplam_maliyet > 0 else 0.0
    genel_renk = "#00E676" if genel_kz >= 0 else "#FF5252"

    st.markdown(f"""
    <div style="background:#134E56; padding:12px; border-radius:10px; margin-top:10px; text-align:center;">
        <div style="font-size:12px; color:#B0BEC5;">TOPLAM PORTFÖY DEĞERİ</div>
        <div style="font-size:20px; font-weight:900; color:#FFF;">{toplam_deger:,.2f} ₺</div>
        <div style="font-size:13px; font-weight:700; color:{genel_renk};">Net Kâr/Zarar: {genel_kz:+,.2f} ₺ ({genel_yuzde:+.2f}%)</div>
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# 2. SERMAYE KORUMA & POZİSYON LOT HESAPLAYICI
# =============================================================================
def render_risk_hesaplayici():
    st.markdown("### 🛡️ Sermaye Koruma & Lot Hesaplayıcı")
    st.caption("Bir işleme girmeden önce stop-loss patlarsa maksimum ne kadar zarar edeceğinizi hesaplayın.")

    toplam_sermaye = st.number_input("Toplam Borsa Sermayeniz (₺):", min_value=100.0, value=50000.0, step=1000.0)
    risk_yuzdesi = st.slider("Tek İşlemde Göze Alınan Maksimum Zarar (%):", min_value=0.5, max_value=5.0, value=1.5, step=0.5)

    c1, c2, c3 = st.columns(3)
    with c1:
        giris_fiyat = st.number_input("Alış Fiyatı (₺):", min_value=0.10, value=22.90, step=0.10, format="%.2f")
    with c2:
        stop_fiyat = st.number_input("Stop Fiyatı (₺):", min_value=0.10, value=20.50, step=0.10, format="%.2f")
    with c3:
        hedef_fiyat = st.number_input("Hedef Fiyat (₺):", min_value=0.10, value=27.50, step=0.10, format="%.2f")

    if giris_fiyat <= stop_fiyat:
        st.error("⚠️ Stop-Loss fiyatı, alış fiyatından düşük olmalıdır!")
        return

    hisse_basi_risk = giris_fiyat - stop_fiyat
    hisse_basi_kazanc = max(hedef_fiyat - giris_fiyat, 0.0)
    rr_orani = hisse_basi_kazanc / hisse_basi_risk

    maks_zarar_tl = toplam_sermaye * (risk_yuzdesi / 100.0)
    onerilen_lot = int(maks_zarar_tl // hisse_basi_risk)
    toplam_tutar = onerilen_lot * giris_fiyat
    olasi_kar_tl = onerilen_lot * hisse_basi_kazanc

    if toplam_tutar > toplam_sermaye:
        onerilen_lot = int(toplam_sermaye // giris_fiyat)
        toplam_tutar = onerilen_lot * giris_fiyat
        maks_zarar_tl = onerilen_lot * hisse_basi_risk
        olasi_kar_tl = onerilen_lot * hisse_basi_kazanc

    rr_renk = "#00E676" if rr_orani >= 1.5 else ("#FFB300" if rr_orani >= 1.2 else "#FF5252")

    st.markdown(f"""
    <div style="background:#181C24; border:1px solid #262C3A; border-radius:12px; padding:14px; margin-top:10px;">
        <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
            <span style="color:#9AA5B4; font-size:13px;">Alınması Gereken İdeal Lot:</span>
            <span style="color:#00E676; font-size:18px; font-weight:900;">{onerilen_lot} Lot</span>
        </div>
        <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
            <span style="color:#9AA5B4; font-size:13px;">İşlem Tutarı (Maliyet):</span>
            <span style="color:#FFF; font-size:15px; font-weight:700;">{toplam_tutar:,.2f} ₺</span>
        </div>
        <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
            <span style="color:#9AA5B4; font-size:13px;">🛑 Stop Patlarsa Maksimum Zarar:</span>
            <span style="color:#FF5252; font-size:15px; font-weight:800;">-{maks_zarar_tl:,.2f} ₺</span>
        </div>
        <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
            <span style="color:#9AA5B4; font-size:13px;">🎯 Hedefe Giderse Olası Kâr:</span>
            <span style="color:#B9F6CA; font-size:15px; font-weight:800;">+{olasi_kar_tl:,.2f} ₺</span>
        </div>
        <div style="display:flex; justify-content:space-between; padding-top:8px; border-top:1px dashed #2C3344;">
            <span style="color:#9AA5B4; font-size:13px;">⚖️ Getiri / Risk (R/R) Oranı:</span>
            <span style="color:{rr_renk}; font-size:16px; font-weight:900;">{rr_orani:.2f}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    st.set_page_config(page_title="Portföy & Risk", layout="centered")
    render_portfoy_sekmesi()
    st.markdown("---")
    render_risk_hesaplayici()
