# Prediksi UPDRS Parkinson (PDS Tugas Besar)
Regresi motor_UPDRS dan total_UPDRS dari fitur suara (UCI Parkinsons Telemonitoring).
Demo akademik, bukan alat diagnosis.

## Install (Python 3.11)
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Jalankan (dari folder root proyek)
Aktifkan virtual environment dulu. Tiap perintah punya fungsi berbeda, jalankan sesuai kebutuhan.
 
**1. Tes otomatis** : memastikan data, model, dan API berjalan benar.
 
    pytest
 
**2. Notebook** : EDA, preprocessing, training, dan evaluasi. Menjalankan ulang akan menimpa isi `models/` dan `data/processed/`.
 
    jupyter notebook notebooks/parkinsons_pipeline.ipynb
 
**3. API** : menyediakan endpoint prediksi. Dokumentasi: http://localhost:8000/docs
 
    uvicorn src.api.main:app --reload
 
**4. Demo web** : form input dan hasil prediksi. API (langkah 3) harus tetap berjalan di terminal lain.
 
    python -m streamlit run streamlit_app.py
 
**5. Docker (opsional)** : pengganti langkah 3 dan 4, sekaligus menjalankan Prometheus dan Grafana. Butuh Docker Desktop. Jangan dijalankan bersamaan karena port bentrok. Konfigurasi ini belum diuji.
 
    docker compose -f docker/docker-compose.yml up --build
 
Hentikan server dengan `Ctrl+C`.

## Struktur
- data/ : raw dan processed
- notebooks/ : satu notebook (EDA, preprocessing, modeling, evaluasi, demo)
- src/ : data_prep, modeling, evaluation, api
- models/ : model, scaler, nama fitur
- docker/, tests/

## Catatan hasil
- Pada test set (9 subject yang tidak ikut training), semua model R2 < 0,
  artinya lebih buruk daripada menebak rata-rata.
- Model tersimpan adalah XGBoost (sesuai rencana), bukan yang terbaik pada CV.
- Prediction interval hanya perkiraan dari residual out-of-fold (target 90%),
  coverage pada subject baru belum diuji.
- Tiap file xgboost_*.pkl berisi pipeline (scaler + model) dan lebar interval.
  scaler.pkl disimpan terpisah sebagai referensi.

## Lisensi dataset
UCI Parkinsons Telemonitoring (Tsanas & Little), CC BY 4.0.
[Dataset Link](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring)
