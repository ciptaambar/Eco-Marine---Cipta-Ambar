# Ringkasan Evaluasi Green Computing & Keberlanjutan (Bahan Presentasi / Laporan UAS)

## 1. Latar Belakang & Tujuan Proyek
Pemantauan pencemaran laut menggunakan citra drone atau kamera pesisir sering kali mengandalkan model *deep learning* berkapasitas besar di server cloud yang memakan bandwidth tinggi dan daya GPU besar. **AquaGreen AI** dirancang sebagai prototipe sistem deteksi polusi laut yang menyeimbangkan **akurasi pemantauan lingkungan (SDG 14)** dengan **efisiensi energi komputasi (Green AI & SDG 13)**.

---

## 2. Penerapan Prinsip Green Computing & Sustainable AI

### A. Arsitektur Model Ringan & Kuantisasi INT8
- Aplikasi menggunakan engine **`EcoMarine-MobileNet-INT8`** dengan ekstraksi fitur spektral-spasial terstruktur (grid proposal `24x24` + kontras latar multi-skala *Difference-of-Boxes*) yang dikombinasikan dengan *classifier head* MLP terkuantisasi **INT8** (`backend/models/ecomarine_int8.npz`, ukuran berkas hanya **~4,2 KB**).
- Dibandingkan dengan model berat non-kuantisasi (*YOLOv8x FP32* ~136,7 MB yang umum membutuhkan akselerator GPU ~220 W), model ini berjalan mulus pada CPU lokal biasa (~15 W TDP) dengan latensi puluhan milidetik dan jejak memori yang sangat kecil.
- Arsitektur juga mendukung adapter opsional `ONNXRuntime` apabila model `YOLOv8n` terkuantisasi ingin dipasang di masa mendatang tanpa mengubah antarmuka.

### B. Optimasi & Kompresi Input Pra-Inferensi (Client-Side)
- Modul `frontend/js/green-optimizer.js` memproses gambar mentah di sisi klien (*browser HTML5 Canvas*) sebelum dikirim ke backend:
  - Citra resolusi kamera/drone diperkecil secara adaptif sesuai profil (`Eco 256px`, `Balanced 320px`, atau `Detail 416px`) dan dikompresi ulang.
  - Pada uji sampel beresolusi 800&times;600 (~1,2–1,39 MB), pra-optimasi ke profil `Balanced 320px` memangkas ukuran payload transfer secara signifikan (~85–95% pengurangan byte apabila WebP/JPEG aktif atau ukuran piksel diturunkan).
  - Hal ini menghemat bandwidth jaringan, mempercepat waktu dekode server, dan mengurangi ruang penyimpanan disk.

### C. Deduplikasi & Caching Hasil Deteksi (SHA-256)
- Setiap citra dihitung sidik jari kriptografi **SHA-256** (`original_hash`) sebelum diproses.
- Apabila citra identik pada profil resolusi yang sama diunggah kembali, server mencocokkan kunci cache pada tabel `inference_cache` (SQLite) dan mengembalikan hasil deteksi tersimpan dalam waktu **< 1 ms** (*Cache Hit*) dengan **0% eksekusi ulang model AI**.

### D. Pencatatan Telemetri & Akuntansi Energi Transparan
- Setiap proses inferensi mencatat metrik terukur ke tabel `telemetry_logs`:
  - `original_bytes` vs `optimized_bytes` dan persentase penghematan bandwidth.
  - `preprocess_ms` dan `inference_ms` yang diukur langsung menggunakan `time.perf_counter()`.
  - Estimasi konsumsi energi (`mWh`) dengan rumus transparan:
    $$\text{Energi}_{\text{mWh}} = \left(P_{\text{CPU}} \times \frac{t_{\text{inferensi}}}{3.600.000} \times 1000\right) + \left(\text{MB}_{\text{transfer}} \times 0,015\right)$$
  - Estimasi pengurangan emisi karbon ($\text{mgCO}_2\text{e}$) menggunakan faktor emisi jaringan listrik rata-rata Indonesia (~`0,78 kgCO2e/kWh`).

---

## 3. Manfaat Lingkungan & Konservasi Laut
1. **Mitigasi Mikroplastik:** Mempercepat identifikasi titik penumpukan sampah plastik permukaan sebelum terurai menjadi mikroplastik.
2. **Pencegahan *Ghost Fishing*:** Mendeteksi gumpalan jaring ikan bekas bertekstur rapat agar segera ditarik dan tidak menjerat penyu atau biota laut lainnya.
3. **Deteksi Dini Tumpahan Minyak:** Mengklasifikasikan lapisan minyak permukaan sebagai risiko **Kritis** untuk mempercepat respons penanggulangan darurat (*oil boom*).
4. **Pemantauan Eutrofikasi & Alga:** Mengenali zona ledakan alga/busa organik untuk indikasi awal pencemaran nutrien pesisir.

---

## 4. Keterbatasan & Arah Pengembangan Lanjutan
- **Keterbatasan saat ini:** Classifier INT8 bawaan menggunakan fitur spektral-spasial terkalibrasi tanpa pelatihan pada puluhan ribu citra lapangan riil dengan pencahayaan ekstrem (malam hari atau gelombang badai). Oleh karena itu, aplikasi menyediakan fitur **Status Verifikasi Petugas** dan **Edit Kategori** pada Pengelolaan Data sebagai mekanisme *Human-in-the-Loop*.
- **Pengembangan lanjutan:** Pelatihan ulang model *MobileNetV3-Small / YOLOv8n* pada dataset publik maritim (*TrashCan*, *TACO*, *FloatingObjects*) lalu mengekspornya ke format **ONNX INT8** untuk langsung dipasang ke adapter `ONNXRuntime` yang telah disiapkan di `backend/services/ai_engine.py`.
