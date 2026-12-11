"""Aplikasi Streamlit: Prediksi Penyakit Jantung Koroner
Model: Regresi Logistik Biner dan Random Forest (FP Data Mining dan Visualisasi)
Jalankan lokal: streamlit run app.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

BASE = Path(__file__).parent
st.set_page_config(page_title="Prediksi Penyakit Jantung", page_icon="🫀", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(BASE / "model_jantung.joblib")


@st.cache_data
def load_data():
    return pd.read_excel(BASE / "heart_clean.xlsx", sheet_name="data_bersih_kode")


M = load_model()
D = load_data()
L = M["labels"]
NUM = {"age": "Usia (tahun)", "trtbps": "Tekanan darah istirahat (mmHg)", "chol": "Kolesterol (mg/dL)",
       "thalachh": "Denyut jantung maksimum", "oldpeak": "Depresi ST (oldpeak)"}
PAL = {0: "#4C9BE8", 1: "#E8604C"}

st.title("🫀 Prediksi Penyakit Jantung Koroner")
st.caption("Regresi logistik biner dan random forest pada Heart Attack Analysis & Prediction Dataset "
           "(296 pasien setelah praproses). Aplikasi ini adalah alat bantu pembelajaran, bukan alat diagnosis.")

tab1, tab2, tab3 = st.tabs(["Prediksi pasien", "Eksplorasi data", "Kinerja model"])

# ---------------------------------------------------------------- Prediksi
with tab1:
    st.subheader("Masukkan data klinis pasien")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.slider("Usia (tahun)", 25, 80, 55)
        sex = st.radio("Jenis kelamin", [1, 0], format_func=lambda x: L["sex"][x], horizontal=True)
        cp = st.selectbox("Tipe nyeri dada", [0, 1, 2, 3], format_func=lambda x: L["cp"][x])
        trtbps = st.slider("Tekanan darah istirahat (mmHg)", 90, 200, 130)
    with c2:
        chol = st.slider("Kolesterol serum (mg/dL)", 120, 570, 240)
        fbs = st.radio("Gula darah puasa > 120 mg/dL", [0, 1], format_func=lambda x: "Ya" if x else "Tidak", horizontal=True)
        restecg_abn = st.radio("EKG istirahat", [0, 1], format_func=lambda x: "Abnormal" if x else "Normal", horizontal=True)
        thalachh = st.slider("Denyut jantung maksimum", 70, 205, 150)
    with c3:
        exng = st.radio("Angina akibat olahraga", [0, 1], format_func=lambda x: L["exng"][x], horizontal=True)
        oldpeak = st.slider("Depresi ST (oldpeak)", 0.0, 6.5, 0.8, 0.1)
        slp = st.selectbox("Kemiringan segmen ST", [2, 1, 0], format_func=lambda x: L["slp"][x])
        caa = st.selectbox("Jumlah pembuluh utama tersumbat (fluoroskopi)", [0, 1, 2, 3])
        thall = st.selectbox("Hasil uji thalium", [2, 1, 3], format_func=lambda x: L["thall"][x])

    x = pd.DataFrame([dict(age=age, sex=sex, cp=cp, trtbps=trtbps, chol=chol, fbs=fbs, restecg_abn=restecg_abn,
                           thalachh=thalachh, exng=exng, oldpeak=oldpeak, slp=slp, caa=caa, thall=thall)])
    p_lr = M["lr"].predict_proba(x[M["feats_lr"]])[0, 1]
    p_rf = M["rf"].predict_proba(x[M["feats_rf"]])[0, 1]
    thr = st.slider("Ambang klasifikasi (threshold)", 0.1, 0.9, 0.5, 0.05,
                    help="Menurunkan ambang menaikkan sensitivitas dengan konsekuensi lebih banyak positif palsu.")

    st.divider()
    k1, k2 = st.columns(2)
    for col, name, p in [(k1, "Regresi logistik", p_lr), (k2, "Random forest", p_rf)]:
        with col:
            label = "SAKIT (penyempitan koroner > 50%)" if p >= thr else "TIDAK SAKIT"
            st.metric(name, f"{p:.1%}", label, delta_color="inverse" if p >= thr else "normal")
            st.progress(float(p))
    st.info("Peluang yang ditampilkan adalah peluang pasien termasuk kelas **sakit** menurut model.")

# ---------------------------------------------------------------- Eksplorasi
with tab2:
    st.subheader("Eksplorasi data bersih")
    a, b = st.columns(2)
    with a:
        v = st.selectbox("Variabel numerik", list(NUM), format_func=NUM.get)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for k in [0, 1]:
            sns.kdeplot(D.loc[D.penyakit == k, v], fill=True, alpha=.35, color=PAL[k], label=L["penyakit"][k], ax=ax)
        ax.set(xlabel=NUM[v], ylabel="Densitas"); ax.legend()
        st.pyplot(fig)
    with b:
        cats = {"sex": "Jenis kelamin", "cp": "Tipe nyeri dada", "exng": "Angina akibat olahraga", "slp": "Kemiringan ST",
                "caa": "Jumlah pembuluh tersumbat", "thall": "Hasil uji thalium", "fbs": "Gula darah puasa"}
        c = st.selectbox("Variabel kategorik", list(cats), format_func=cats.get)
        ct = pd.crosstab(D[c].map(L[c]), D.penyakit.map(L["penyakit"]), normalize="index") * 100
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ct[["Tidak sakit", "Sakit"]].plot(kind="barh", stacked=True, color=[PAL[0], PAL[1]], ax=ax, width=.7)
        ax.set(xlabel="Persentase (%)", ylabel=""); ax.set_xlim(0, 100); ax.legend(fontsize=8)
        st.pyplot(fig)
    st.dataframe(D, width='stretch', height=250)

# ---------------------------------------------------------------- Kinerja
with tab3:
    st.subheader("Kinerja pada data uji (20%, n = 60)")
    st.dataframe(pd.DataFrame(M["eval"]).T.style.format("{:.3f}"), width='stretch')
    a, b = st.columns(2)
    with a:
        st.markdown("**Odds ratio regresi logistik**")
        orr = pd.DataFrame(M["or_tab"]).drop("const")
        st.dataframe(orr[["Koefisien (B)", "p-value", "Odds ratio", "OR 95% bawah", "OR 95% atas"]].style.format("{:.3f}"),
                     width='stretch')
    with b:
        st.markdown("**Kepentingan variabel random forest (permutasi, penurunan AUC)**")
        imp = pd.DataFrame(M["importance"]).sort_values("Permutasi (penurunan AUC)")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.barh(imp["Variabel"], imp["Permutasi (penurunan AUC)"], color=PAL[1])
        st.pyplot(fig)
