# AquaGreen AI — Prototipe Deteksi Polusi Laut Berbasis Green Computing & Sustainable AI

Aplikasi web sederhana namun elegan dengan arsitektur **Backend (FastAPI + SQLite + AI Ringan INT8)** dan **Frontend (HTML/CSS/JS murni tanpa framework berat)** untuk deteksi, klasifikasi, pengelolaan data, visualisasi grafik, dan pelaporan pencemaran laut (*Sampah Plastik*, *Jaring Ikan Bekas/Ghost Net*, *Tumpahan Minyak Permukaan*, *Limbah Organik/Alga*, dan *Perairan Bersih*).

---

## Struktur Proyek

```text
d:\AI Marine Pullution Detection\
├── run.py                             # Peluncur 1-perintah aplikasi lokal
├── start_demo.ps1                     # Skrip cepat Windows PowerShell
├── start_demo.sh                      # Skrip cepat Linux/macOS
├── requirements.txt                   # Dependensi minimal Python (FastAPI, Uvicorn, NumPy)
├── README.md                          # Panduan instalasi & demonstrasi
├── EVALUASI_UAS.md                    # Ringkasan evaluasi Green Computing & Keberlanjutan
├── backend/                           # Layanan REST API, AI Engine, & Database SQLite
│   ├── __init__.py
│   ├── config.py                      # Kelas polusi, profil resolusi, sampel demo, benchmark
│   ├── database.py                    # Persistensi SQLite (detections, inference_cache, telemetry_logs)
│   ├── schemas.py                     # Validasi skema Pydantic
│   ├── main.py                        # FastAPI app, endpoint deteksi, CRUD, cache, ekspor CSV/JSON
│   ├── models/
│   │   └── ecomarine_int8.npz         # Bobot model kuantisasi INT8 (~4,2 KB)
│   ├── data/
│   │   └── marine_pollution.db        # Database lokal SQLite (terisi otomatis saat pertama jalan)
│   └── services/
│       ├── ai_engine.py               # Engine EcoMarine-MobileNet-INT8 + adapter opsional ONNX
│       ├── green_metrics.py           # Estimasi efisiensi bandwidth, energi (mWh), & CO2e
│       ├── image_codec.py             # Codec PNG murni NumPy+zlib + dukungan opsional Pillow
│       ├── model_trainer.py           # Pelatih & kuantisasi bobot INT8
│       └── sustainable_ai.py          # Asisten EcoMind-SLM-RAG (TF-IDF NumPy + live SQLite + opsi Ollama/Gemini)
├── frontend/                          # Antarmuka Web Ringan & Responsif
│   ├── index.html                     # Struktur semantik 6 tampilan utama + dialog modal
│   ├── css/
│   │   └── styles.css                 # Desain Coastal Clean Light + stylesheet cetak PDF
│   ├── js/
│   │   ├── app.js                     # State UI, navigasi tab, jalur cache nol-unggah, CRUD, filter
│   │   ├── green-chat.js              # Antarmuka chat interaktif EcoMind AI + meter energi sesi
│   │   ├── green-optimizer.js         # Kompresi & resize HTML5 Canvas + SHA-256 hash di browser
│   │   ├── detection-canvas.js        # Visualisasi bounding box, label kelas, & confidence score
│   │   └── charts.js                  # Grafik SVG interaktif offline (Donat, Efisiensi, Tren Harian)
│   └── samples/                       # 5 foto drone pesisir bawaan untuk demo instan
└── tests/
    └── test_api_and_ai.py             # Pengujian unit & integrasi ASGI end-to-end
```

---

## Cara Instalasi & Menjalankan Secara Lokal

### Prasyarat
- **Python 3.10+** (disarankan Python 3.11)

### 1. Instal Dependensi Ringan
```bash
pip install -r requirements.txt
```

### 2. Jalankan Aplikasi
Pilih salah satu cara paling mudah:
- **Via Python langsung:**
  ```bash
  python run.py
  ```
- **Via PowerShell (Windows):**
  ```powershell
  .\start_demo.ps1
  ```
- **Via Uvicorn langsung:**
  ```bash
  python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
  ```

### 3. Akses di Browser
- **Aplikasi Web:** `http://127.0.0.1:8000`
- **Dokumentasi API (Swagger UI):** `http://127.0.0.1:8000/docs`

### Menjalankan Pengujian Otomatis
```bash
python -m unittest discover -s tests -v
```

---

## Alur Demonstrasi Presentasi UAS

1. **Dashboard**: Menampilkan total citra teranalisis, zona risiko tinggi/kritis, rata-rata latensi & rasio *Cache Hit*, penghematan energi/bandwidth, serta riwayat inspeksi terbaru.
2. **Deteksi AI**:
   - Unggah foto pantai/laut (tunggal atau banyak sekaligus/*batch*), atau klik salah satu dari 5 sampel drone bawaan.
   - Lihat visualisasi *bounding box*, label kelas, skor *confidence*, dampak ekologis, serta log penghematan ukuran file, latensi, energi (`mWh`), dan CO₂ (`mgCO2e`).
   - Klik ulang sampel yang sama untuk menunjukkan **Smart SHA-256 Cache Hit** (0 byte diunggah ulang via `/api/analyze-cached`, latensi < 1 ms).
3. **Data**: Uji filter multi-kriteria (kata kunci, kategori, keparahan, status verifikasi, tanggal), tambah catatan manual, edit status verifikasi, lihat ulang visualisasi, atau hapus catatan.
4. **Grafik**: Tampilkan 3 grafik SVG interaktif (distribusi kategori, perbandingan efisiensi model vs baseline berat, dan tren pemantauan harian).
5. **Laporan**: Filter cakupan laporan, cetak langsung ke PDF (`Cetak / PDF`), atau unduh file **CSV** / **JSON**.
6. **Green AI**: Demonstrasikan **Asisten Sustainable AI (EcoMind)** dengan menanyakan langsung kondisi lokasi kritis, audit telemetri, mekanisme INT8/SHA-256, dan mitigasi polusi laut — sekaligus menyoroti energi sesi chat yang jauh lebih hemat dibanding Cloud LLM besar.

---

## Panduan Deploy Online (Gratis & Tanpa Docker)

Proyek ini sudah dilengkapi konfigurasi siap deploy (`render.yaml`, `Procfile`, `runtime.txt`, dan `.gitignore`).

### Opsi 1 — Deploy ke Render.com (Paling Mudah & Gratis)
1. Buat repository baru di GitHub (mis. `aquagreen-ai`), lalu unggah proyek ini:
   ```powershell
   git init
   git add .
   git commit -m "Initial AquaGreen AI release"
   git branch -M main
   git remote add origin https://github.com/<username>/aquagreen-ai.git
   git push -u origin main
   ```
2. Buka [https://dashboard.render.com](https://dashboard.render.com) → klik **New +** → **Web Service** (atau **Blueprint** untuk membaca `render.yaml` otomatis).
3. Hubungkan repository GitHub Anda, lalu pastikan pengaturannya:
   - **Runtime / Language:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/api/health`
4. Klik **Create Web Service** → tunggu ~1–2 menit hingga status **Live** dan URL publik `https://aquagreen-ai.onrender.com` siap dibuka saat presentasi.

### Opsi 2 — Deploy ke Railway.app
1. Push proyek ke GitHub seperti langkah di atas.
2. Buka [https://railway.app](https://railway.app) → **New Project** → **Deploy from GitHub repo** → pilih repository Anda.
3. Railway otomatis membaca `Procfile` dan `requirements.txt` tanpa konfigurasi Docker. Buka menu **Settings → Networking → Generate Domain** untuk mendapatkan link publik.

> **Catatan Penyimpanan pada Free Tier:** Pada layanan *free tier* Render/Railway, berkas database SQLite dan upload akan reset ketika container *sleep* atau di-redeploy, tetapi 7 data awal serta 5 sampel bawaan otomatis dibuat ulang saat startup sehingga demo tetap siap pakai kapan saja. Untuk penyimpanan persisten permanen di produksi, pasang volume disk dan atur environment variable `AQUAGREEN_DATA_DIR`.
