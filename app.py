from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Klasifikasi Biji Labu", page_icon="🎃")


# Nama fitur yang ditampilkan (nama asli tetap dipakai oleh model)
LABEL = {
    "Area": "Luas", "Perimeter": "Keliling",
    "Major_Axis_Length": "Panjang Biji", "Minor_Axis_Length": "Lebar Biji",
    "Convex_Area": "Luas Cembung", "Equiv_Diameter": "Diameter Setara",
    "Eccentricity": "Kelonjongan (Eccentricity)", "Solidity": "Kepadatan (Solidity)",
    "Extent": "Rasio Isi Kotak", "Roundness": "Kebulatan",
    "Aspect_Ration": "Rasio Panjang/Lebar", "Compactness": "Kekompakan",
}


@st.cache_resource
def muat_model():
    return joblib.load(Path(__file__).parent / "model_terbaik.pkl")


data = muat_model()
fitur = data["fitur"]

st.title("🎃 Klasifikasi Jenis Biji Labu")
st.write("Masukkan hasil pengukuran biji untuk memprediksi jenisnya.")
st.caption(
    f"Model: {data['nama']} | Akurasi data uji: {data['metrik']['Accuracy']:.2%} "
    f"| Skor F1: {data['metrik']['F1']:.2%}"
)

# Isi awal dan tombol contoh (diambil dari data latih)
for f in fitur:
    st.session_state.setdefault(f, float(data["contoh"][data["kelas"][0]][f]))


def isi_contoh(nama_kelas):
    for f in fitur:
        st.session_state[f] = float(data["contoh"][nama_kelas][f])


for kolom, nama_kelas in zip(st.columns(2), data["kelas"]):
    kolom.button(f"Contoh {nama_kelas}", on_click=isi_contoh, args=(nama_kelas,))

kolom = st.columns(3)
nilai = {}
for i, f in enumerate(fitur):
    nilai[f] = kolom[i % 3].number_input(
        LABEL[f], min_value=0.0, format="%.4f", key=f,
        help=f"Rentang data latih: {data['min'][f]:.4f} - {data['max'][f]:.4f}",
    )

if st.button("Prediksi", type="primary"):
    di_luar = [f for f in fitur if not data["min"][f] <= nilai[f] <= data["max"][f]]
    if di_luar:
        st.warning("Di luar rentang data latih, hasil kurang dapat dipercaya: "
                   + ", ".join(LABEL[f] for f in di_luar))
    X = pd.DataFrame([nilai], columns=fitur)
    model = data["model"]
    hasil = int(model.predict(X)[0])
    st.success(f"Hasil prediksi: **{data['kelas'][hasil]}**")
    peluang = model.predict_proba(X)[0]
    st.dataframe(
        pd.DataFrame({"Kelas": data["kelas"], "Peluang": [f"{p:.2%}" for p in peluang]}),
        hide_index=True,
    )
