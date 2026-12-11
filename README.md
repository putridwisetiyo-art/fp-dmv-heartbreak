# Aplikasi Streamlit Prediksi Penyakit Jantung

## Menjalankan secara lokal
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Unggah isi folder ini (app.py, model_jantung.joblib, heart_clean.xlsx, requirements.txt) ke repositori GitHub publik.
2. Masuk ke https://share.streamlit.io dengan akun GitHub, pilih **Create app**, lalu pilih repositori, cabang, dan file `app.py`.
3. Pada **Advanced settings**, pilih Python 3.13 agar sama dengan versi pelatihan model.
4. Tautan aplikasi (`https://<nama-app>.streamlit.app`) dicantumkan pada artikel dan pengumpulan tugas.

Catatan: versi scikit-learn harus sama dengan versi saat model disimpan (1.9.1). Bila berbeda, jalankan ulang notebook untuk membuat ulang `model_jantung.joblib`.
