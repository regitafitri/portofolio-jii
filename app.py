from io import BytesIO
from datetime import date, timedelta
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy import stats
from scipy.optimize import minimize
from scipy.stats import genextreme, genpareto, kstest, kstwo

st.set_page_config(page_title="Portofolio Optimal JII", page_icon="📈", layout="wide")

# ===================== KONSTANTA (sama dengan notebook) =====================
TICKERS = ["ADRO", "ANTM", "ARCI", "BKSL", "BRIS", "BRMS", "BUMI", "CPIN", "DEWA", "ENRG",
           "EXCL", "ICBP", "INDF", "INKP", "JPFA", "KLBF", "MDKA", "MEDC", "PGAS", "PTBA",
           "RAJA", "TLKM", "TPIA", "UNTR", "UNVR", "WIFI"]
NAMA = dict(zip(TICKERS, [
    "Alamtri Resources Indonesia", "Aneka Tambang", "Archi Indonesia", "Sentul City", "Bank Syariah Indonesia",
    "Bumi Resources Minerals", "Bumi Resources", "Charoen Pokphand Indonesia", "Darma Henwa",
    "Energi Mega Persada", "XLSMART Telecom Sejahtera", "Indofood CBP Sukses Makmur", "Indofood Sukses Makmur",
    "Indah Kiat Pulp & Paper", "Japfa Comfeed Indonesia", "Kalbe Farma", "Merdeka Copper Gold",
    "Medco Energi Internasional", "Perusahaan Gas Negara", "Bukit Asam", "Rukun Raharja", "Telkom Indonesia",
    "Chandra Asri Pacific", "United Tractors", "Unilever Indonesia", "Solusi Sinergi Digital"]))
HARI, BLOK, ALPHA, LOT = 252, 5, 0.05, 100
STEP, N_DENSE = 0.10, 60
KONF = [0.90, 0.95, 0.99]

NAVY, BIRU, TEAL, EMAS, MERAH, ABU = "#0B2545", "#1D6FA3", "#13A89E", "#F2B134", "#E4572E", "#A7B8C8"
PALET = [NAVY, TEAL, BIRU, EMAS, "#5CC2BE", MERAH, "#7DB9E0", "#2B7A78", ABU]

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, .stApp, p, h1, h2, h3, h4, label {{font-family:'Plus Jakarta Sans',sans-serif;}}
.block-container {{padding-top:3.8rem; max-width:1300px;}}
.hero {{background:radial-gradient(circle at 90% 10%, {TEAL} 0%, transparent 45%),
        linear-gradient(135deg,{NAVY},{BIRU}); padding:34px 38px; border-radius:22px; margin-bottom:18px;
        box-shadow:0 14px 34px rgba(11,37,69,.25);}}
.hero h1 {{color:white; font-size:2rem; font-weight:800; margin:0 0 8px; line-height:1.25;}}
.hero p {{color:#E3F1FA; margin:0;}}
.kartu {{background:white; border-radius:16px; padding:16px 18px; border-top:5px solid {BIRU};
        box-shadow:0 6px 18px rgba(11,37,69,.10); min-height:122px; transition:.2s;}}
.kartu:hover {{transform:translateY(-4px); box-shadow:0 12px 26px rgba(11,37,69,.18);}}
.kartu .j {{color:#5B7083; font-size:.8rem; font-weight:600;}}
.kartu .n {{color:{NAVY}; font-size:1.4rem; font-weight:800; margin:4px 0;}}
.kartu .k {{color:#7F93A5; font-size:.76rem;}}
.bagian {{background:linear-gradient(90deg,#E6F6F5,transparent); border-left:6px solid {TEAL};
         border-radius:8px; padding:10px 14px; margin:28px 0 12px; color:{NAVY}; font-weight:700; font-size:1.15rem;}}
.stTabs [data-baseweb="tab-list"] {{gap:6px; flex-wrap:wrap;}}
.stTabs [data-baseweb="tab"] {{background:#EAF2F9; border-radius:30px; padding:6px 20px; height:42px;}}
.stTabs [aria-selected="true"] {{background:{NAVY};}}
.stTabs [aria-selected="true"] p {{color:white;}}
.stTabs [data-baseweb="tab-highlight"] {{display:none;}}
</style>""", unsafe_allow_html=True)

BI_RATE = {  # tahun: [(bulan, tanggal, BI-Rate %)]
    2021: [(7,22,3.5),(8,19,3.5),(9,21,3.5),(10,19,3.5),(11,18,3.5),(12,16,3.5)],
    2022: [(1,20,3.5),(2,10,3.5),(3,17,3.5),(4,19,3.5),(5,24,3.5),(6,23,3.5),(7,21,3.5),(8,23,3.75),
           (9,22,4.25),(10,20,4.75),(11,17,5.25),(12,22,5.5)],
    2023: [(1,19,5.75),(2,16,5.75),(3,16,5.75),(4,18,5.75),(5,25,5.75),(6,22,5.75),(7,25,5.75),(8,24,5.75),
           (9,21,5.75),(10,19,6.0),(11,23,6.0),(12,21,6.0)],
    2024: [(1,17,6.0),(2,21,6.0),(3,20,6.0),(4,24,6.25),(5,22,6.25),(6,20,6.25),(7,17,6.25),(8,21,6.25),
           (9,18,6.0),(10,16,6.0),(11,20,6.0),(12,18,6.0)],
    2025: [(1,15,5.75),(2,19,5.75),(3,19,5.75),(4,23,5.75),(5,21,5.5),(6,18,5.5),(7,16,5.25),(8,20,5.0),
           (9,17,4.75),(10,22,4.75),(11,19,4.75),(12,17,4.75)],
    2026: [(1,21,4.75),(2,19,4.75),(3,17,4.75),(4,22,4.75),(5,20,5.25),(6,9,5.5),(6,18,5.75)],
}


# ===================== FUNGSI BANTU =====================
def idn(x, d=2):
    return f"{x:,.{d}f}".replace(",", "§").replace(".", ",").replace("§", ".")

def rp(x):
    return "Rp " + idn(x, 0)

def pc(x, d=2):
    return idn(x * 100, d) + "%"

def hero(judul, sub):
    st.markdown(f'<div class="hero"><h1>{judul}</h1><p>{sub}</p></div>', unsafe_allow_html=True)

def bagian(judul):
    st.markdown(f'<div class="bagian">{judul}</div>', unsafe_allow_html=True)

def kartu(kolom, judul, nilai, ket="", warna=BIRU):
    kolom.markdown(f'<div class="kartu" style="border-top-color:{warna}"><div class="j">{judul}</div>'
                   f'<div class="n">{nilai}</div><div class="k">{ket}</div></div>', unsafe_allow_html=True)

def grafik(fig, judul, tinggi=430, **kw):
    fig.update_layout(title=judul, height=tinggi, template="plotly_white", colorway=PALET,
                      font=dict(family="Plus Jakarta Sans", color=NAVY),
                      margin=dict(l=20, r=20, t=60, b=20), **kw)
    st.plotly_chart(fig, width="stretch")

def tabel(df, **kw):
    st.dataframe(df, width="stretch", **kw)

def arti(teks):
    st.info("💡 **Interpretasi:** " + teks)

def rf_bi(mulai, akhir):
    nilai = [r for th, lst in BI_RATE.items() for b, t, r in lst if mulai <= date(th, b, t) <= akhir]
    return (round(float(np.mean(nilai)), 2), len(nilai)) if nilai else (None, 0)


# ===================== DATA =====================
@st.cache_data(ttl=3600, show_spinner=False)
def unduh_harga(tickers, mulai, akhir):
    def ambil(daftar):
        raw = yf.download([t + ".JK" for t in daftar], start=mulai, end=akhir + timedelta(days=1),
                          auto_adjust=False, progress=False, group_by="column", threads=False)
        c = raw["Close"]
        if isinstance(c, pd.Series):
            c = c.to_frame(daftar[0] + ".JK")
        c.columns = [str(k).replace(".JK", "") for k in c.columns]
        return c

    close = ambil(list(tickers))
    for coba in range(1, 4):   # unduh ulang saham yang gagal, seperti di notebook
        gagal = [t for t in tickers if t not in close or close[t].isna().all()]
        if not gagal:
            break
        time.sleep(3 * coba)
        for t in gagal:
            ulang = ambil([t])
            if t in ulang:
                close[t] = ulang[t]
    gagal = [t for t in tickers if t not in close or close[t].isna().all()]
    if len(gagal) == len(tickers):
        raise ValueError("Yahoo Finance tidak mengirim data. Cek internet, tunggu beberapa menit, lalu coba lagi.")
    close = close.drop(columns=[t for t in gagal if t in close])
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close[[t for t in tickers if t in close]], gagal


# ===================== MARKOWITZ (Pers. 2.1 - 2.14) =====================
def markowitz(R, rf_d):
    T = len(R)
    mu = np.exp(np.log1p(R).sum() / T) - 1                    # 2.4
    dev = R - mu
    std = np.sqrt((dev ** 2).sum() / T)                       # 2.5
    cov = (dev.T @ dev) / T                                   # 2.6
    corr = cov / np.outer(std, std)                           # 2.7
    S, m, n = cov.values, mu.values, R.shape[1]
    w0 = np.repeat(1 / n, n)

        def solve(target=None, start=w0, ftol=1e-14):
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]                       # 2.9
        if target is not None:
            cons.append({"type": "eq", "fun": lambda w: 1e3 * (w @ m - target)})      # 2.11
        return minimize(lambda w: 1e4 * (w @ S @ w), start, method="SLSQP",           # 2.8
                        bounds=[(0, 1)] * n, constraints=cons,                        # 2.10
                        options={"ftol": ftol, "maxiter": 2000})

    def bersih(w):
        w = np.clip(w, 0, 1)
        return w / w.sum()

    def sudut(i):                                   # portofolio 100% pada satu saham
        w = np.zeros(n); w[i] = 1.0
        return w

    def bangun(targets, start):
        hasil, prev = [], start
        for t in targets:
            w = None
            # ujung kurva: target = return saham tertinggi/terendah -> satu-satunya solusi 100% saham itu
            if abs(t - m.max()) < 1e-12:
                w = sudut(int(np.argmax(m)))
            elif abs(t - m.min()) < 1e-12:
                w = sudut(int(np.argmin(m)))
            else:
                for ftol in (1e-14, 1e-12, 1e-10, 1e-8):          # ketat dulu, longgarkan bertahap
                    for st in (prev, w0):                          # coba juga titik awal bobot sama rata
                        r = solve(t, st, ftol)
                        if r.success and abs(r.x @ m - t) < 1e-9:  # konvergen DAN target terpenuhi
                            w = bersih(r.x)
                            break
                    if w is not None:
                        break
            if w is None:
                continue
            prev = w
            hasil.append((t, prev, float(prev @ m), float(np.sqrt(prev @ S @ prev))))
        return hasil

    w_gmv = bersih(solve().x)
    r_gmv = float(w_gmv @ m)
    efis = bangun(np.linspace(r_gmv, m.max(), N_DENSE), w_gmv)
    tidak = bangun(np.linspace(r_gmv, m.min(), N_DENSE), w_gmv)
    semua = efis + tidak
    sx = max(np.ptp([p[3] for p in semua]), 1e-12)
    sy = max(np.ptp([p[2] for p in semua]), 1e-12)

    def titik(dense):   # titik berjarak rata di sepanjang kurva
        s = np.r_[0, np.cumsum(np.hypot(np.diff([p[3] / sx for p in dense]),
                                        np.diff([p[2] / sy for p in dense])))]
        k = max(2, int(np.ceil(s[-1] / STEP)))
        return sorted({int(np.argmin(np.abs(s - v))) for v in np.linspace(0, s[-1], k + 1)})

    best_dense = int(np.argmax([(p[2] - rf_d) / p[3] for p in efis]))
    pilih_e = sorted(set(titik(efis)) | {best_dense})
    pilih_t = [i for i in titik(tidak) if i > 0]
    rows = []
    for t, w, er, sp in [tidak[i] for i in pilih_t] + [efis[i] for i in pilih_e]:
        rows.append([er, sp, (er - rf_d) / sp, t, "Efisien" if t >= r_gmv - 1e-12 else "Tidak efisien", *w])
    fr = pd.DataFrame(rows, columns=["E(Rp)", "Sp", "Sharpe", "Target", "Cabang", *R.columns])
    fr = fr.sort_values("Target").reset_index(drop=True)
    fr.index += 1
    ef = fr[fr.Cabang == "Efisien"]
    return dict(mu=mu, std=std, cov=cov, corr=corr, fr=fr, best=int(ef.Sharpe.idxmax()),
                gmv=int((fr.Target - r_gmv).abs().idxmin()),
                kurva_e=[(p[3], p[2]) for p in efis], kurva_t=[(p[3], p[2]) for p in tidak])


# ===================== EVT (Pers. 2.15 - 2.36) =====================
def gev_nll(p, x):
    mu, sg, xi = p
    if sg <= 0:
        return np.inf
    z = (x - mu) / sg
    if abs(xi) < 1e-8:
        return len(x) * np.log(sg) + np.sum(z + np.exp(-z))
    t = 1 + xi * z
    if np.any(t <= 0):
        return np.inf
    return len(x) * np.log(sg) + (1 / xi + 1) * np.sum(np.log(t)) + np.sum(t ** (-1 / xi))

def gpd_nll(p, y):
    sg, xi = p
    if sg <= 0:
        return np.inf
    if abs(xi) < 1e-8:
        return len(y) * np.log(sg) + np.sum(y) / sg
    t = 1 + xi * y / sg
    if np.any(t <= 0):
        return np.inf
    return len(y) * np.log(sg) + (1 / xi + 1) * np.sum(np.log(t))

def mle(fungsi, awal, data):
    r = minimize(fungsi, awal, args=(data,), method="Nelder-Mead",
                 options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 50000})
    return r.x, -r.fun

def uji_ks(x, cdf):
    k = kstest(x, cdf)
    kritis = kstwo.ppf(1 - ALPHA, len(x))
    return dict(D=k.statistic, kritis=kritis, p=k.pvalue, lolos=bool(k.statistic <= kritis))

@st.cache_data(show_spinner=False)
def evt(loss):
    N = len(loss)
    # Block Minima: minimum return per blok = maksimum loss per blok
    z = loss[: N // BLOK * BLOK].reshape(-1, BLOK).max(axis=1)
    s0 = np.sqrt(6) * np.std(z, ddof=1) / np.pi
    (mu, sg, xi), ll_gev = mle(gev_nll, [np.mean(z) - 0.5772 * s0, s0, 0.1], z)
    # Peaks Over Threshold: k = N // BLOK (= jumlah blok GEV), u = loss urutan ke-(k+1)
    u = np.sort(loss)[::-1][N // BLOK]
    y = loss[loss > u] - u
    mb, vb = np.mean(y), np.var(y, ddof=1)
    (sp, xp), ll_gpd = mle(gpd_nll, [0.5 * mb * (mb ** 2 / vb + 1), 0.5 * (1 - mb ** 2 / vb)], y)
    ks_gev = uji_ks(z, lambda v: genextreme.cdf(v, -xi, mu, sg))
    ks_gpd = uji_ks(y, lambda v: genpareto.cdf(v, xp, 0, sp))
    # Pers. 2.28: AIC = -2 log(L) + 2k
    aic = {"GEV": -2 * ll_gev + 2 * 3, "GPD": -2 * ll_gpd + 2 * 2}
    lolos = [n for n, k in (("GEV", ks_gev), ("GPD", ks_gpd)) if k["lolos"]]
    return dict(N=N, z=z, mu=mu, sg=sg, xi=xi, u=u, y=y, Nu=len(y), sp=sp, xp=xp,
                ks_gev=ks_gev, ks_gpd=ks_gpd, aic=aic, ll_gev=ll_gev, ll_gpd=ll_gpd,
                best=min(lolos, key=aic.get) if lolos else None)

def hitung_var(E, metode, c):
    """c = tingkat kepercayaan, sehingga alpha = 1 - c."""
    if metode == "GEV":
        q = -BLOK * np.log(c)
        if abs(E["xi"]) < 1e-8:
            return E["mu"] - E["sg"] * np.log(q)
        return E["mu"] + E["sg"] / E["xi"] * (q ** (-E["xi"]) - 1)                        # 2.34
    r = E["N"] * (1 - c) / E["Nu"]
    if abs(E["xp"]) < 1e-8:
        return E["u"] - E["sp"] * np.log(r)
    return E["u"] + E["sp"] / E["xp"] * (r ** (-E["xp"]) - 1)                             # 2.35


# ===================== SIDEBAR =====================
sb = st.sidebar
sb.title("⚙️ Pengaturan")
sb.caption("Sumber data: Yahoo Finance (closing price harian)")
mulai = sb.date_input("Tanggal awal", date(2021, 7, 1), min_value=date(2012, 1, 1), max_value=date.today())
akhir = sb.date_input("Tanggal akhir", date(2026, 6, 30), min_value=date(2012, 1, 1), max_value=date.today())
pilihan = sb.multiselect("Saham JII", TICKERS, default=TICKERS, format_func=lambda k: f"{k} - {NAMA[k]}")
auto, n_rdg = rf_bi(mulai, akhir)
manual = sb.toggle("Isi risk free rate manual", value=auto is None)
if manual:
    rf_thn = sb.number_input("Risk free rate tahunan (%)", 0.0, 30.0, auto or 5.09, 0.01)
else:
    rf_thn = auto if auto is not None else 5.09
    sb.success(f"BI-Rate rata-rata: **{idn(rf_thn)}%** ({n_rdg} pengumuman)")
    if mulai < date(2021, 7, 1) or akhir > date(2026, 7, 15):
        sb.warning("Tabel BI-Rate bawaan hanya Juli 2021 - Juni 2026. Untuk periode di luar itu, isi manual.")
dana = sb.number_input("Dana investasi (Rp)", min_value=1_000_000, value=1_000_000_000, step=100_000_000)
jalankan = sb.button("🚀 Jalankan Analisis", type="primary", width="stretch")
sb.caption("Untuk keperluan akademik, bukan saran investasi.")

if jalankan:
    try:
        if mulai >= akhir or len(pilihan) < 2:
            raise ValueError("Periksa tanggal dan pilih minimal 2 saham.")
        with st.spinner("Mengambil data Yahoo Finance dan menghitung..."):
            close, gagal = unduh_harga(tuple(pilihan), mulai, akhir)
            close = close.dropna(how="all")
            n_kosong = int(close.isna().sum().sum())
            close = close.ffill()                                      # 2.1
            buang = close.columns[close.isna().any()].tolist()         # data awal kosong, tidak di-bfill
            close = close.drop(columns=buang)
            buang += gagal
            ret = close.pct_change().dropna()                          # 2.2
            if len(ret) < 250:
                raise ValueError("Periode terlalu pendek, gunakan minimal sekitar 1 tahun.")
            rf_d = rf_thn / 100 / HARI                                 # 2.3
            er = np.exp(np.log1p(ret).sum() / len(ret)) - 1            # 2.4
            lolos = er.index[er >= rf_d].tolist()
            if len(lolos) < 2:
                raise ValueError("Saham lolos seleksi kurang dari 2.")
            st.session_state.H = dict(dana=dana, close=close, ret=ret, er=er, rf_d=rf_d, rf_thn=rf_thn, lolos=lolos,
                                      buang=buang, n_kosong=n_kosong, M=markowitz(ret[lolos], rf_d))
    except Exception as e:
        st.session_state.pop("H", None)
        st.error(f"Analisis gagal: {e}")

H = st.session_state.get("H")


def perlu_data():
    if H is None:
        st.info("👈 Atur data di panel kiri, lalu klik **Jalankan Analisis**.")
    return H is None


def banner():
    c = H["close"]
    st.markdown(f"- 📅 Periode: **{c.index[0]:%d/%m/%Y} - {c.index[-1]:%d/%m/%Y}** ({idn(len(c), 0)} hari bursa)\n"
                f"- 🏦 Risk free: **{idn(H['rf_thn'])}%** per tahun\n"
                f"- 💰 Dana: **{rp(H['dana'])}**")
    if H["buang"]:
        st.warning(f"Dikeluarkan karena data tidak lengkap pada periode ini: {', '.join(H['buang'])}")


# ===================== HALAMAN =====================
def beranda():
    hero("Pembentukan Portofolio Optimal Saham Jakarta Islamic Index (JII)",
         "Metode Markowitz • Pengukuran Risiko Extreme Value Theory • Value at Risk")
    st.markdown("**Aplikasi ini membantu investor untuk:**\n"
                "- Membagi dana ke beberapa saham syariah JII agar keuntungan dan risikonya seimbang "
                "(portofolio optimal Markowitz).\n"
                "- Memperkirakan kerugian terburuk yang masih wajar pada kondisi pasar ekstrem "
                "(Extreme Value Theory dan Value at Risk).\n"
                "- Memakai harga penutupan (close price) harian dari Yahoo Finance pada periode yang dipilih sendiri.\n"
                "- Mengubah seluruh hasil secara otomatis mengikuti periode: saham yang lolos, portofolio optimal, "
                "nilai ekstrem, sampai VaR.\n"
                "- Membaca hasil dengan mudah lewat kotak interpretasi berbahasa sederhana di setiap bagian.")
    for kol, (j, isi) in zip(st.columns(3), [
            ("📊 Pembentukan Portofolio Optimal", "Memilih saham yang layak, melihat karakteristik dan korelasi, lalu mencari "
                                      "komposisi dana terbaik (efficient frontier dan indeks Sharpe)."),
            ("🌪️ Analisis Risiko", "Meneliti hari-hari paling buruk dengan distribusi GEV dan GPD, "
                                   "lalu menguji kecocokannya."),
            ("🛡️ Value at Risk (VaR)", "Menghitung batas kerugian harian dalam rupiah pada tingkat kepercayaan "
                                       "90%, 95%, dan 99%.")]):
        kartu(kol, j, "", isi, TEAL)
    st.write("")
    st.markdown("**Fitur:** tanggal, saham JII, risk free rate, dan dana investasi bisa diatur sendiri. "
                "Seluruh hasil dihitung ulang sesuai pengaturan.")
    if perlu_data():
        return
    M, close = H["M"], H["close"]
    o = M["fr"].loc[M["best"]]
    bagian("Ringkasan Hasil")
    k = st.columns(4)
    kartu(k[0], "Data harga", f"{idn(len(close), 0)} hari",
          f"{close.index[0]:%d/%m/%Y} - {close.index[-1]:%d/%m/%Y}", NAVY)
    kartu(k[1], "Saham lolos", f"{len(H['lolos'])} dari {close.shape[1]}", "E(R) ≥ risk free harian", TEAL)
    kartu(k[2], "E(Rp) optimal", pc(o["E(Rp)"], 4), "per hari", BIRU)
    kartu(k[3], "Risiko optimal", pc(o["Sp"], 4), f"Sharpe {idn(o.Sharpe, 4)}", EMAS)
    st.caption(f"Missing value yang ditemukan: {H['n_kosong']} (ditangani dengan forward-fill)."
               + (f" Dikeluarkan karena data tidak lengkap: {', '.join(H['buang'])}." if H["buang"] else ""))


def optimasi():
    hero("Pembentukan Portofolio Optimal", "Dari seleksi saham sampai pembagian dana dan jumlah lot.")
    if perlu_data():
        return
    banner()
    M, lolos, rf_d, ret = H["M"], H["lolos"], H["rf_d"], H["ret"]
    fr, best, gmv = M["fr"], M["best"], M["gmv"]

    bagian("1. Seleksi Saham Berdasarkan Risk Free Rate")
    g = H["er"].sort_values(ascending=False) * 100
    fig = go.Figure(go.Bar(x=g.index, y=g, marker_color=np.where(g >= rf_d * 100, TEAL, MERAH),
                           hovertemplate="%{x}: %{y:.4f}%<extra></extra>"))
    fig.add_hline(y=rf_d * 100, line_dash="dash", annotation_text=f"rf harian {rf_d*100:.4f}%")
    grafik(fig, "Expected return harian (geometric mean): hijau lolos, merah gugur",
           yaxis_title="Expected return harian (%)")
    arti(f"dengan rf tahunan {idn(H['rf_thn'])}% (harian {pc(rf_d, 4)}), **{len(lolos)} saham lolos**: "
         f"{', '.join(g.index[:len(lolos)])}. Sebanyak {len(g) - len(lolos)} saham lainnya tidak lolos.")

    bagian("2. Karakteristik Return Saham Terpilih")
    R = ret[lolos]
    desk = pd.DataFrame({"N": R.count(), "Mean": R.mean() * 100, "Geometric Mean": M["mu"] * 100,
                         "Std Dev": M["std"] * 100, "Min": R.min() * 100, "Median": R.median() * 100,
                         "Max": R.max() * 100, "Kurtosis": R.kurt() + 3}
                        ).sort_values("Geometric Mean", ascending=False)
    persen = ["Mean", "Geometric Mean", "Std Dev", "Min", "Median", "Max"]
    tabel(desk.style.format("{:.4f}%", subset=persen).format("{:.4f}", subset=["Kurtosis"]))
    rata, sd = R.mean(), M["std"]
    arti(f"rata-rata return harian tertinggi dimiliki **{rata.idxmax()}** ({pc(rata.max(), 3)}) dan terendah "
         f"**{rata.idxmin()}** ({pc(rata.min(), 3)}). Saham paling berfluktuasi adalah **{sd.idxmax()}** "
         f"(standar deviasi {pc(sd.max())}), sedangkan paling stabil **{sd.idxmin()}** ({pc(sd.min())}). "
         f"{int((desk.Kurtosis > 3).sum())} dari {len(desk)} saham memiliki kurtosis di atas 3, artinya hari dengan "
         "lonjakan atau penurunan tajam lebih sering terjadi daripada pola normal.")

    bagian("3. Korelasi Antar Saham")
    c = M["corr"]
    fig = go.Figure(go.Heatmap(z=c.values, x=lolos, y=lolos, zmin=-1, zmax=1, colorscale="RdBu_r",
                               text=c.values, texttemplate="%{text:.2f}"))
    grafik(fig, "Heatmap korelasi", 540, yaxis_autorange="reversed")
    pas = c.where(np.triu(np.ones(c.shape, bool), 1)).stack().dropna()
    arti(f"korelasi tertinggi pada **{' - '.join(pas.idxmax())}** ({idn(pas.max(), 3)}) dan terendah pada "
         f"**{' - '.join(pas.idxmin())}** ({idn(pas.min(), 3)}). Korelasi yang rendah membuka peluang diversifikasi.")
    st.markdown("**Matriks varians-kovarians**")
    tabel(M["cov"].style.format("{:.6f}"))

    bagian("4. Efficient Frontier dan Portofolio Optimal")
    o = fr.loc[best]
    w = o[lolos].astype(float)
    n_e = int((fr.Cabang == "Efisien").sum())
    k = st.columns(4)
    kartu(k[0], "Kombinasi optimal", f"#{best}", f"dari {len(fr)} kombinasi", NAVY)
    kartu(k[1], "E(Rp) harian", pc(o["E(Rp)"], 4), "Pers. 2.12", TEAL)
    kartu(k[2], "Risiko harian", pc(o.Sp, 4), "Pers. 2.13", BIRU)
    kartu(k[3], "Sharpe Ratio", idn(o.Sharpe, 4), "tertinggi (Pers. 2.14)", EMAS)
    fig = go.Figure()
    for kunci, nama, warna in (("kurva_t", "Tidak efisien", MERAH), ("kurva_e", "Efficient frontier", BIRU)):
        x, y = np.array(M[kunci]).T * 100
        fig.add_scatter(x=x, y=y, mode="lines", name=nama, line=dict(color=warna, width=3))
    fig.add_scatter(x=fr.Sp * 100, y=fr["E(Rp)"] * 100, mode="markers+text", text=fr.index.astype(str),
                    textposition="top left", name="Kombinasi", customdata=fr.Sharpe,
                    marker=dict(size=9, color=NAVY),
                    hovertemplate="Kombinasi %{text}<br>Risiko %{x:.4f}%<br>Return %{y:.4f}%"
                                  "<br>Sharpe %{customdata:.4f}<extra></extra>")
    for i, nama, simbol, warna in ((gmv, "Varians minimum", "diamond", TEAL), (best, "Optimal", "star", EMAS)):
        fig.add_scatter(x=[fr.Sp[i] * 100], y=[fr["E(Rp)"][i] * 100], mode="markers", name=f"{nama} (#{i})",
                        marker=dict(size=20, symbol=simbol, color=warna, line=dict(width=1.5, color=NAVY)))
    fig.update_xaxes(ticksuffix="%")
    fig.update_yaxes(ticksuffix="%")
    grafik(fig, "Efficient frontier", 540, xaxis_title="Risiko", yaxis_title="Expected return",
           legend=dict(orientation="h", y=-0.18))
    tk = fr.drop(columns="Target").copy()
    kol_p = ["E(Rp)", "Sp", *lolos]
    tk[kol_p] *= 100
    tk.index.name = "Kombinasi"
    st.markdown(f"**Tabel kombinasi** ({n_e} efisien, {len(fr) - n_e} tidak efisien)")
    tabel(tk.style.format("{:.4f}%", subset=kol_p).format("{:.4f}", subset=["Sharpe"]))

    pakai = w[w > 1e-4].sort_values(ascending=False)
    pakai = pakai / pakai.sum()
    a, b = st.columns([3, 2])
    with a:
        grafik(go.Figure(go.Pie(labels=pakai.index, values=pakai, hole=.55, textinfo="label+percent",
                                marker=dict(colors=PALET), sort=False)), "Komposisi portofolio optimal")
    with b:
        st.markdown("**Bobot semua saham lolos**")
        tabel((w.sort_values(ascending=False) * 100).to_frame("Bobot").style.format("{:.4f}%"))
    rata_sd = float((w * M["std"]).sum())
    banding = (f"lebih rendah dari rata-rata risiko saham penyusunnya ({pc(rata_sd)}), tanda bahwa pembagian dana "
               "ke beberapa saham mengurangi risiko." if o.Sp < rata_sd
               else f"tidak lebih rendah dari rata-rata risiko saham penyusunnya ({pc(rata_sd)}).")
    arti(f"komposisi terbaik adalah kombinasi **#{best}**: "
         + ", ".join(f"{s} {pc(v, 1)}" for s, v in pakai.items())
         + f". Portofolio ini diharapkan tumbuh {pc(o['E(Rp)'], 3)} per hari dengan risiko {pc(o.Sp, 3)} per hari. "
         f"Risiko gabungannya ({pc(o.Sp)}) {banding} Saham yang tidak muncul di komposisi tidak menambah "
         "efisiensi sehingga tidak dibeli.")

    bagian("5. Proyeksi Lot Portofolio")
    harga = H["close"].iloc[-1][pakai.index]
    t = pd.DataFrame({"Bobot": pakai * 100, "Alokasi (Rp)": pakai * H["dana"],
                      "Harga penutupan (Rp)": harga, "Harga per lot (Rp)": harga * LOT})
    t["Lot"] = np.floor(t["Alokasi (Rp)"] / t["Harga per lot (Rp)"])
    t["Lembar"] = t["Lot"] * LOT
    t["Dana terpakai (Rp)"] = t["Lot"] * t["Harga per lot (Rp)"]
    t["Sisa (Rp)"] = t["Alokasi (Rp)"] - t["Dana terpakai (Rp)"]
    terpakai = t["Dana terpakai (Rp)"].sum()
    k = st.columns(3)
    kartu(k[0], "Dana awal", rp(H["dana"]), "", NAVY)
    kartu(k[1], "Dana terpakai", rp(terpakai), f"{int(t.Lot.sum()):,} lot".replace(",", "."), TEAL)
    kartu(k[2], "Sisa dana", rp(H["dana"] - terpakai), "akibat pembulatan lot", EMAS)
    st.write("")
    tl = pd.DataFrame({"Saham": t.index,
                       "Dana Investasi Awal": rp(H["dana"]),
                       "Bobot": t["Bobot"].map(lambda v: f"{v:.4f}%").values,
                       "Harga per Lot": t["Harga per lot (Rp)"].map(rp).values,
                       "Lot": t["Lot"].map(lambda v: f"{v:,.0f}").values,
                       "Pembagian Dana": t["Dana terpakai (Rp)"].map(rp).values})
    tabel(tl, hide_index=True)
    arti(f"dengan dana {rp(H['dana'])}, dana dibagi sesuai bobot lalu dibulatkan ke bawah menjadi lot "
         f"(1 lot = 100 lembar) berdasarkan harga penutupan terakhir ({H['close'].index[-1]:%d %b %Y}). "
         f"Total dana yang terpakai {rp(terpakai)} dan sisa {rp(H['dana'] - terpakai)} karena pembelian harus "
         "dalam kelipatan lot. Saham berbobot 0% tidak dibeli.")

    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as x:
        desk.rename(columns={n: f"{n} (%)" for n in persen}).to_excel(x, sheet_name="Deskriptif")
        c.to_excel(x, sheet_name="Korelasi")
        M["cov"].to_excel(x, sheet_name="Kovarians")
        tk.rename(columns={n: f"{n} (%)" for n in kol_p}).to_excel(x, sheet_name="Kombinasi")
        t.rename(columns={"Bobot": "Bobot (%)"}).to_excel(x, sheet_name="Proyeksi_Lot")
    st.download_button("⬇️ Unduh hasil Markowitz (Excel)", buf.getvalue(), "hasil_markowitz.xlsx")


def risiko():
    hero("Estimasi Risiko dengan Extreme Value Theory",
         "Mengukur kerugian terburuk yang masih wajar dengan GEV, GPD, dan Value at Risk.")
    if perlu_data():
        return
    banner()
    M, lolos = H["M"], H["lolos"]
    fr = M["fr"]
    daftar = list(fr.index[fr.Cabang == "Efisien"])
    i = st.selectbox("Portofolio yang dianalisis", daftar, index=daftar.index(M["best"]),
                     format_func=lambda k: f"Kombinasi {k}" + (" (optimal)" if k == M["best"] else ""))
    r = pd.Series(H["ret"][lolos].values @ fr.loc[i, lolos].astype(float).values, index=H["ret"].index)
    loss = -r.values
    E = evt(loss)

    bagian("1. Identifikasi Nilai Ekstrem")
    a, b = st.columns([1, 2])
    with a:
        fig = go.Figure(go.Box(y=r * 100, name="Return", marker_color=BIRU))
        fig.update_yaxes(ticksuffix="%")
        grafik(fig, "Boxplot return")
    with b:
        xs = np.linspace(r.min(), r.max(), 400)
        fig = go.Figure(go.Histogram(x=r * 100, nbinsx=60, histnorm="probability density",
                                     name="Return", marker_color="#8EC5E8"))
        fig.add_scatter(x=xs * 100, y=stats.norm.pdf(xs * 100, r.mean() * 100, r.std(ddof=0) * 100),
                        name="Normal", line=dict(color=MERAH, width=3))
        fig.update_xaxes(ticksuffix="%")
        grafik(fig, "Histogram return vs distribusi normal")
    kurt = stats.kurtosis(r) + 3
    k = st.columns(4)
    kartu(k[0], "Loss terbesar", pc(loss.max(), 4), "satu hari", MERAH)
    kartu(k[1], "Return terbesar", pc(r.max(), 4), "satu hari", TEAL)
    kartu(k[2], "Skewness", idn(stats.skew(r), 4), "kemencengan", BIRU)
    kartu(k[3], "Kurtosis", idn(kurt, 4), "normal = 3", EMAS)
    st.write("")
    arti("kurtosis di atas 3 mengindikasikan **heavy tail**, sehingga EVT relevan digunakan." if kurt > 3
         else "kurtosis tidak melebihi 3, indikasi heavy tail lemah.")

    bagian("2. Block Minima: Estimasi Parameter GEV")
    x50 = r.values[:50] * 100
    j = [s + int(np.argmin(x50[s:s + BLOK])) for s in range(0, 50, BLOK)]
    fig = go.Figure(go.Scatter(x=np.arange(1, 51), y=x50, mode="lines+markers", name="Return",
                               line=dict(color=ABU)))
    fig.add_scatter(x=np.array(j) + 1, y=x50[j], mode="markers", name="Minimum per blok",
                    marker=dict(size=12, color=MERAH))
    for s in range(0, 51, BLOK):
        fig.add_vline(x=s + .5, line_dash="dot", line_color=ABU)
    fig.update_yaxes(ticksuffix="%")
    grafik(fig, "Ilustrasi 50 data pertama (blok = 5 hari)", xaxis_title="Hari ke-", yaxis_title="Return")
    tabel(pd.DataFrame({"Banyak data ekstrem": [len(E["z"])], "Shape (ξ)": [E["xi"]],
                        "Location (μ)": [E["mu"]], "Scale (σ)": [E["sg"]]}), hide_index=True)
    tipe = "Gumbel (ξ ≈ 0)" if abs(E["xi"]) < 1e-3 else "Fréchet (ξ > 0)" if E["xi"] > 0 else "Weibull (ξ < 0)"
    arti(f"diperoleh {len(E['z'])} nilai ekstrem. Parameter diestimasi pada negatif minimum return "
         f"(loss maksimum per blok). Nilai ξ = {idn(E['xi'], 4)} termasuk tipe **{tipe}**.")

    def hasil_ks(nama, k_, data, cdf):
        st.markdown(f"**Hipotesis**\n"
                    f"- H₀ : Fₙ(x) = F₀(x), data ekstrem mengikuti distribusi {nama}\n"
                    f"- H₁ : Fₙ(x) ≠ F₀(x), data ekstrem tidak mengikuti distribusi {nama}\n\n"
                    "**Kriteria keputusan (α = 5%)**\n"
                    "- Gagal tolak H₀ jika D hitung ≤ D(1−α, n)\n"
                    "- Tolak H₀ jika D hitung > D(1−α, n)")
        tabel(pd.DataFrame({"D hitung": [k_["D"]], "D kritis (α = 5%)": [k_["kritis"]], "P-value": [k_["p"]],
                            "Keputusan": ["Gagal tolak H0" if k_["lolos"] else "Tolak H0"]}), hide_index=True)
        hasil = "Gagal tolak H₀" if k_["lolos"] else "Tolak H₀"
        arti(f"D hitung {idn(k_['D'], 4)} {'≤' if k_['lolos'] else '>'} D(1−α, n) {idn(k_['kritis'], 4)}, "
             f"sehingga keputusannya **{hasil}**.\n\n"
             f"- **Gagal tolak H₀** berarti data ekstrem sesuai dengan distribusi {nama}, sehingga model layak dipakai.\n"
             f"- **Tolak H₀** berarti data ekstrem tidak sesuai dengan distribusi {nama}, sehingga model tidak "
             "dipakai untuk menghitung VaR.\n\n"
             f"Pada portofolio ini, data ekstrem **{'sesuai' if k_['lolos'] else 'tidak sesuai'}** "
             f"dengan distribusi {nama}.")

    bagian("3. Uji Kolmogorov-Smirnov GEV")
    hasil_ks("GEV", E["ks_gev"], E["z"], lambda v: genextreme.cdf(v, -E["xi"], E["mu"], E["sg"]))

    bagian("4. Peaks Over Threshold: Estimasi Parameter GPD")
    di = loss > E["u"]
    fig = go.Figure(go.Scatter(x=r.index, y=loss * 100, name="Loss", line=dict(color=ABU, width=1)))
    fig.add_scatter(x=r.index[di], y=loss[di] * 100, mode="markers", name="Nilai ekstrem",
                    marker=dict(color=MERAH, size=6))
    fig.add_hline(y=E["u"] * 100, line_dash="dash", line_color=BIRU, annotation_text=f"u = {E['u']*100:.4f}%")
    fig.update_yaxes(ticksuffix="%")
    grafik(fig, "Loss portofolio dan threshold", yaxis_title="Loss")
    tabel(pd.DataFrame({"Threshold (u)": [E["u"]], "Nᵤ": [E["Nu"]], "Shape (ξ)": [E["xp"]],
                        "Scale (σ)": [E["sp"]]}), hide_index=True)
    arti(f"threshold **{pc(E['u'], 4)}** ditentukan dengan k = ⌊N / m⌋ (sama dengan jumlah blok pada Block Minima), "
         f"menghasilkan **{E['Nu']} exceedance**. "
         f"ξ = {idn(E['xp'], 4)} " + ("menunjukkan ekor kerugian tebal." if E["xp"] > 0 else "menunjukkan ekor terbatas."))

    bagian("5. Uji Kolmogorov-Smirnov GPD")
    hasil_ks("GPD", E["ks_gpd"], E["y"], lambda v: genpareto.cdf(v, E["xp"], 0, E["sp"]))

    bagian("6. Perhitungan Value at Risk")
    tabel(pd.DataFrame({"Pendekatan": ["Block Minima (GEV)", "Peaks Over Threshold (GPD)"],
                        "Log-likelihood": [E["ll_gev"], E["ll_gpd"]],
                        "AIC": [E["aic"]["GEV"], E["aic"]["GPD"]]}), hide_index=True)
    best = E["best"]
    if best is None:
        st.error("Tidak ada distribusi yang lolos uji K-S, sehingga VaR EVT tidak dihitung.")
        return
    st.success(f"🏆 Model terbaik: **{best}** (AIC terkecil di antara yang lolos uji K-S)")
    v = np.array([hitung_var(E, best, c) for c in KONF])
    for kol, c, x, warna in zip(st.columns(3), KONF, v, (TEAL, BIRU, NAVY)):
        kartu(kol, f"VaR harian {c:.0%}", rp(x * H["dana"]), f"{pc(x, 4)} dari dana", warna)
    st.write("")
    tv = pd.DataFrame({"Kepercayaan": [f"{c:.0%}" for c in KONF], "VaR harian": v * 100,
                       "VaR harian (Rp)": v * H["dana"], "VaR tahunan": v * np.sqrt(HARI) * 100,
                       "VaR tahunan (Rp)": v * np.sqrt(HARI) * H["dana"]})
    tv_tampil = pd.DataFrame({"Tingkat kepercayaan": tv["Kepercayaan"],
                              "VaR tahunan": tv["VaR tahunan"].map(lambda x: f"{x:.4f}%"),
                              "Dana investasi": rp(H["dana"]),
                              "VaR tahunan ": tv["VaR tahunan (Rp)"].map(rp)})
    tabel(tv_tampil, hide_index=True)
    urut = [2, 1, 0]   # 99%, 95%, 90%
    fig = go.Figure(go.Bar(x=[f"Kepercayaan {KONF[n]:.0%}" for n in urut], y=[v[n] * H["dana"] for n in urut],
                           marker_color=[NAVY, BIRU, TEAL], text=[rp(v[n] * H["dana"]) for n in urut],
                           textposition="outside", cliponaxis=False))
    grafik(fig, "VaR harian dalam rupiah", yaxis_title="Rupiah")
    arti(f"dengan dana {rp(H['dana'])}, pada tingkat kepercayaan **95%** kerugian harian diperkirakan "
         f"**tidak melebihi {rp(v[1] * H['dana'])}** ({pc(v[1], 3)} dari dana). Artinya dari 100 hari perdagangan, "
         f"sekitar 5 hari kerugian bisa lebih besar dari angka itu. Pada kepercayaan 99%, batasnya naik menjadi "
         f"{rp(v[2] * H['dana'])} (hanya sekitar 1 dari 100 hari yang lebih buruk). Makin tinggi tingkat "
         "kepercayaan, makin besar batas kerugian yang disiapkan.")
    st.download_button("⬇️ Unduh tabel VaR (CSV)",
                       tv.rename(columns={n: f"{n} (%)" for n in ("VaR harian", "VaR tahunan")}).to_csv(index=False), "var_evt.csv")


def panduan():
    hero("Tutorial dan Panduan", "Cara menggunakan dashboard dan arti istilah penting dengan bahasa sederhana")
    bagian("Cara Memakai Aplikasi")
    st.markdown("1. **Atur data** di panel kiri: tanggal awal dan akhir, saham JII, serta risk free rate "
                "(otomatis dari BI-Rate sesuai periode, atau isi manual).\n"
                "2. **Isi dana investasi awal** (contoh: Rp 1.000.000.000), lalu klik **Jalankan Analisis**.\n"
                "3. Buka tab **Pembentukan Portofolio Optimal** untuk melihat saham yang lolos, karakteristik return, korelasi, "
                "komposisi portofolio optimal, dan jumlah lot yang dibeli.\n"
                "4. Buka tab **Analisis Risiko (VaR)** untuk melihat nilai ekstrem, pengujian distribusi, "
                "dan batas kerugian (VaR) dalam rupiah.\n"
                "5. Baca kotak **Interpretasi** di setiap bagian. Kotak itu menjelaskan hasilnya dengan "
                "kalimat sederhana.")
    bagian("Kamus Istilah (Bahasa Sederhana)")
    st.table(pd.DataFrame([
        ("Return", "Persentase untung atau rugi harga saham dibanding hari sebelumnya."),
        ("Expected return (GM)", "Rata-rata pertumbuhan harian saham selama periode data, dihitung dengan "
                                 "memperhitungkan efek bunga berbunga."),
        ("Risiko (standar deviasi)", "Seberapa besar return naik-turun. Makin besar, makin tidak pasti."),
        ("Risk free rate", "Imbal hasil instrumen yang dianggap aman (di sini BI-Rate). Saham harus "
                           "mengalahkannya agar layak dipilih."),
        ("Korelasi", "Seberapa searah dua saham bergerak. Korelasi rendah membuat diversifikasi lebih efektif."),
        ("Efficient frontier", "Kumpulan komposisi saham yang memberi return tertinggi untuk tiap tingkat risiko."),
        ("Indeks Sharpe", "Keuntungan di atas bunga bebas risiko untuk setiap satu unit risiko. "
                          "Makin tinggi makin efisien."),
        ("Loss", "Kerugian harian portofolio (return dikali minus satu)."),
        ("Nilai ekstrem", "Hari-hari dengan kerugian sangat besar yang jarang terjadi."),
        ("GEV dan GPD", "Dua model matematika untuk menggambarkan hari-hari ekstrem: GEV memakai hari terburuk "
                        "tiap minggu, GPD memakai semua hari yang melewati batas tertentu."),
        ("Uji Kolmogorov-Smirnov", "Pengujian apakah model GEV atau GPD cocok dengan data ekstrem."),
        ("AIC", "Skor pemilihan model. Model dengan AIC lebih kecil dianggap lebih baik."),
        ("Value at Risk (VaR)", "Batas kerugian yang diperkirakan tidak terlampaui pada tingkat kepercayaan "
                                "tertentu, misalnya 95%.")],
        columns=["Istilah", "Artinya"]).set_index("Istilah"))


for tab, halaman in zip(st.tabs(["🏠 Beranda", "📘 Tutorial dan Panduan", "📊 Pembentukan Portofolio Optimal",
                                 "🛡️ Analisis Risiko (VaR)"]),
                        [beranda, panduan, optimasi, risiko]):
    with tab:
        halaman()
