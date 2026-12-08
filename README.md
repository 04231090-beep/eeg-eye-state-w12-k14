# 🧠 EEG Eye-State Intelligent Monitoring — Progres Minggu 12

Repository ini berisi progres **Minggu 12** Tugas Besar Mata Kuliah Kecerdasan Buatan (TE2514031) oleh **Kelompok 14**, yang berfokus pada eksplorasi data (EDA), pembagian data kronologis (*anti-data leakage*), model *baseline* LSTM, serta kerangka awal aplikasi Streamlit.

> **Catatan:** Sistem ini merupakan prototipe pemantauan berbasis sinyal EEG dan **bukan alat diagnosis medis**.

---

## 👥 Anggota Kelompok 14
* **Alwan Akmal Larik** (04231009)
* **Nur Hayati S.** (04231069)
* **Tiara Alyssa** (04231087)
* **Wahyu Ianatul Mubasirin** (04231090)

---

## 📌 Ruang Lingkup Progres Minggu 12
Sesuai rencana kerja proyek, fokus pada tahap ini meliputi:
1. **Akuisisi & Pemahaman Dataset:** Mengunduh dataset UCI EEG Eye State (ID 264) dengan 14 channel (`AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4`) dan target `eyeDetection` (`0 = terbuka`, `1 = tertutup`).
2. **Preprocessing Anti-Data Leakage:**
   * Split kronologis **70% Train, 15% Validation, 15% Test** tanpa pengacakan (*shuffle*).
   * *Outlier clipping* menggunakan batas $Q1 - 3\cdot\text{IQR}$ dan $Q3 + 3\cdot\text{IQR}$ serta standardisasi (*mean* dan *std*) yang dihitung **hanya dari data train**.
   * Pembentukan *sliding window* berukuran `seq_len = 16` secara terpisah di tiap split.
3. **Exploratory Data Analysis (EDA):** Analisis statistik deskriptif, pengecekan *missing value*, distribusi kelas per split, *boxplot* sebelum & sesudah *clipping*, serta *heatmap* korelasi antar channel.
4. **Model A (Baseline LSTM):** Pelatihan arsitektur awal `LSTM(32) → Dropout(0.2) → Dense(16, ReLU) → Dense(1, Sigmoid)` pada seluruh 14 channel dengan 5 *random seed* berbeda.
5. **Kerangka Awal Streamlit:** Penyiapan struktur aplikasi web untuk integrasi model pada tahap berikutnya.

---

## 📁 Struktur Repository (Minggu 12)
```text
eeg-eye-state-w12/
├── README.md                  # Dokumentasi progres Minggu 12
├── requirements.txt           # Daftar library yang dibutuhkan
├── .gitignore                 # File pengecualian Git
├── notebooks/                 # Tempat file notebook (.ipynb) EDA & Baseline
├── artifacts/                 # Tempat hasil EDA (eda_summary.json, grafik PNG, baseline)
└── app/
    └── app.py                 # Kerangka awal (skeleton) dashboard Streamlit
```

---

## 🚀 Cara Menjalankan Kerangka Streamlit
```bash
# 1. Instal dependensi
pip install -r requirements.txt

# 2. Jalankan kerangka aplikasi
streamlit run app/app.py
```

---

## 🗓️ Rencana Tahap Selanjutnya
* **Minggu 13:** Implementasi *Genetic Algorithm* (GA) untuk seleksi channel EEG dan perbandingan Baseline vs GA+LSTM.
* **Minggu 14:** Implementasi *Particle Swarm Optimization* (PSO) untuk *tuning hyperparameter* dan perbandingan 4 konfigurasi model.
* **Minggu 15–16:** Integrasi *Fuzzy Inference System* (Mamdani), *deployment* online penuh, dan laporan akhir.
  # EEG Eye-State Intelligent Monitoring: Dashboard Streamlit (Kelompok 14)

Tugas Besar Kecerdasan Buatan (TE2514031), Institut Teknologi Kalimantan, Gasal 2026/2027.
Anggota: Nur Hayati.S (04231069), Wahyu Ianatul Mubasirin (04231090), Tiara alyssa (04231087), ALWAN AKMAL LARIK (04231009).

Dashboard untuk menyajikan hasil dan **mensimulasikan** sistem hibrida:
Dataset UCI EEG Eye State (ID 264) → preprocessing → **GA** (seleksi kanal) → **PSO** (hyperparameter) → **LSTM** → **Fuzzy Mamdani** (status pemantauan) → dashboard.

> **Bukan alat diagnosis medis.** Status *Awake / Transition / Drowsiness Indication* adalah kategori keluaran sistem berbasis durasi prediksi mata tertutup.

## Isi halaman (8 halaman, menu sidebar)

| Halaman | Isi | Sumber data | Butuh TensorFlow? |
|---|---|---|---|
| Overview | Problem, dataset, arsitektur, status pengerjaan | statis | tidak |
| Dataset Explorer | Split dan proporsi kelas, outlier, struktur data; **unggah CSV** untuk eksplorasi (statistik, distribusi target, korelasi) | laporan W12/W14 + CSV unggahan | tidak |
| GA Optimization | Formulasi fitness, hasil 5 seed, konvergensi, kanal terpilih, tabel Baseline vs GA+NN; **kalkulator fitness** dan decoder kromosom | laporan W13 | tidak |
| PSO Optimization | Search space, rumus update, anggaran, kurva F1 validasi, hyperparameter terbaik, biaya | laporan W14 | tidak |
| Neural Network | Arsitektur, konfigurasi model A sampai D, protokol pelatihan, metrik uji, checkpoint | laporan W14 | tidak |
| Fuzzy Inference | Membership function, 9 aturan, **simulasi satu titik** (aturan aktif) dan **simulasi timeline sintetis** | `src/fuzzy.py` | tidak |
| Prediction / Simulation | **Mode A:** checkpoint `.keras` + CSV EEG mentah → probabilitas → closed_ratio → status fuzzy. **Mode B:** CSV probabilitas → status fuzzy | unggahan pengguna | mode A: ya |
| Model Comparison | Tabel empat model, grafik F1 dan accuracy, garis acuan "semua terbuka", biaya pencarian, catatan protokol | laporan W14 | tidak |

Seluruh halaman selain *Prediction mode A* berjalan tanpa TensorFlow, sehingga ringan untuk di-deploy.

## Struktur repository

```
app/streamlit_app.py            dashboard (semua halaman)
src/fuzzy.py                    Fuzzy Mamdani (NumPy): membership, aturan, inferensi, penjelasan aturan aktif
src/inference.py                preprocessing, windowing, pencocokan checkpoint, pemuatan Keras, metrik
data_docs/results_documented.json   angka hasil dari laporan W12-W14 (sumber halaman hasil)
artifacts/                      TARUH di sini: preprocessor.json dan checkpoint *.keras (untuk simulasi mode A)
docs/                           laporan gabungan W12-W14 (PDF dan DOCX)
notebooks/                      TARUH di sini: notebook eksperimen kelompok
.streamlit/config.toml          tema
requirements.txt                dependensi dashboard (ringan)
requirements-tf.txt             requirements.txt + tensorflow-cpu (untuk mode A)
```

## Menjalankan di komputer sendiri

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # tanpa TensorFlow
streamlit run app/streamlit_app.py
```

Untuk simulasi dengan checkpoint Keras (Prediction mode A), pasang TensorFlow:

```bash
pip install -r requirements-tf.txt
```

Aplikasi terbuka di `http://localhost:8501`.

## Menyiapkan artefak untuk simulasi (mode A)

Salin dari hasil eksperimen ke folder `artifacts/` (atau unggah langsung lewat halaman Prediction):

| Berkas | Keterangan |
|---|---|
| `preprocessor.json` | Parameter dari **data train**: kunci `lo`, `hi` (batas clipping Q1 − 3·IQR dan Q3 + 3·IQR), `mean`, `std`. Masing-masing berupa 14 nilai (list menurut urutan kanal di bawah, atau dict `{nama_kanal: nilai}`). |
| `*.keras` | Checkpoint model (mis. model D seed 0). |

Urutan 14 kanal (wajib konsisten dengan pelatihan): `AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4`.

**Pencocokan model otomatis.** Dashboard membaca bentuk input checkpoint dan mencocokkannya dengan konfigurasi hasil W14:

| Model | Kanal | Window | Unit | Dropout | Learning rate |
|---|---|---|---|---|---|
| A Baseline | 14 | 16 | 32 | 0,2 | 0,001 |
| B GA + LSTM | 8 (FC5, T7, P7, O2, P8, F4, F8, AF4) | 16 | 32 | 0,2 | 0,001 |
| C PSO + LSTM | 14 | 37 | 27 | 0,048 | 0,0001 |
| D GA + PSO + LSTM | 8 (FC5, T7, P7, O2, P8, F4, F8, AF4) | 37 | 27 | 0,048 | 0,0001 |

Jika checkpoint kalian memakai kanal atau window lain, dashboard menampilkan pesan bahwa bentuk input tidak cocok; sesuaikan `data_docs/results_documented.json` (bagian `w14.models`).

## Cara memakai simulasi

**1. Fuzzy tanpa model (paling cepat, tanpa file apa pun).** Buka *Fuzzy Inference*.
- Tab *Simulasi satu titik*: atur `p_closed` dan `closed_ratio`, lihat skor, status, dan aturan yang aktif.
- Tab *Simulasi timeline*: atur durasi mata terbuka → menutup → tertutup → membuka, derau, dan jendela `closed_ratio`; grafik menampilkan probabilitas, rasio, skor, dan status berwarna. Masukan bersifat **sintetis** (menguji lapisan keputusan, bukan model LSTM).

**2. CSV probabilitas (Prediction → mode B).** Unggah CSV dengan kolom `p_closed` (0 sampai 1, urut waktu; kolom `eyeDetection` opsional). Dashboard menghitung `closed_ratio` dan status fuzzy, serta metrik bila ada label.

**3. Checkpoint + CSV EEG mentah (Prediction → mode A).**
1. Unggah checkpoint `.keras` (atau pilih dari `artifacts/`).
2. Pastikan `preprocessor.json` ada di `artifacts/` atau unggah.
3. Unggah CSV EEG mentah: 14 kolom kanal dengan nama persis seperti di atas, minimal sebanyak `window` baris, urut waktu; kolom `eyeDetection` (0/1) opsional.
4. Dashboard mengenali konfigurasi model, membuat window per kanal terpilih, memprediksi `p_closed`, menghitung `closed_ratio` (jendela dapat diatur, default 1 detik pada 128 Hz), menerapkan fuzzy, lalu menampilkan grafik, tabel, dan unduhan CSV hasil. Bila ada `eyeDetection`, ditampilkan Accuracy, Precision, Recall, F1 (kelas positif = tertutup), dan confusion matrix.

Catatan: setiap window berisi `window` langkah, sehingga jumlah prediksi = jumlah baris − window + 1. Label window = label langkah terakhir.

## Deploy online (Streamlit Community Cloud)

1. Push repository ke GitHub (publik, **tanpa token, password, atau data pribadi**; ukuran tiap berkas < 100 MB).
2. Buka share.streamlit.io → **New app** → pilih repository dan branch.
3. **Main file path:** `app/streamlit_app.py`. Deploy.
4. Semua halaman kecuali Prediction mode A langsung berfungsi. Untuk mode A di server, tambahkan baris `tensorflow-cpu` ke `requirements.txt` sebelum deploy (instalasi lebih lama dan memakai memori lebih besar). Alternatif: jalankan mode A secara lokal saat demo.
5. Uji URL dengan jendela Incognito (harus terbuka tanpa login).
6. Siapkan cadangan demo lokal bila koneksi bermasalah.

## Sumber angka dan cara memperbarui

Halaman hasil membaca `data_docs/results_documented.json`, yang disusun dari tiga laporan kelompok (W12_proposal_EDA, W13_GA_Progress, W14_PSO_NN_Progress). Tidak ada angka lain yang ditambahkan. Jika kalian menjalankan ulang eksperimen, ubah nilai pada berkas itu (struktur: `dataset`, `ga_w13`, `w14`) dan dashboard akan menyesuaikan.

## Ringkasan temuan yang ditampilkan (jujur)

- Pencarian GA dan PSO menaikkan skor **validasi**, tetapi pada **data uji** tidak ada peningkatan yang dapat dibuktikan: F1 kelas tertutup 0,087 sampai 0,156 dan accuracy 0,42 sampai 0,59, di bawah accuracy prediksi "semua terbuka" (0,9341).
- Proporsi mata tertutup berubah antarpartisi kronologis (train 53,30%, validasi 44,36%, uji 6,59%); ini penyebab yang paling mungkin dan tertulis sebagai dugaan.
- Hasil W13 (5 seed, 7 kanal) dan W14 (2 seed, 8 kanal dari GA terpisah, 10 epoch, target diselaraskan) memakai protokol berbeda dan **tidak disandingkan** sebagai satu eksperimen.
- Fuzzy sudah dapat disimulasikan; evaluasinya pada keluaran model uji belum dijalankan.

## Status pengujian dashboard

Seluruh halaman dan kedua mode Prediction telah diuji alurnya dengan pustaka `streamlit` dan model Keras **tiruan** pada data sintetis, serta fungsi fuzzy, preprocessing, windowing, dan metrik diuji langsung. Belum diuji dengan Streamlit dan TensorFlow asli. Setelah deploy, lakukan uji berikut:

- [ ] Semua 8 halaman terbuka tanpa error.
- [ ] Fuzzy → simulasi satu titik dan timeline menghasilkan grafik.
- [ ] Prediction mode B dengan CSV `p_closed` berjalan.
- [ ] Prediction mode A dengan checkpoint model D dan CSV EEG berjalan; jumlah prediksi = baris − 36.
- [ ] URL dapat dibuka dari Incognito.

## Pemecahan masalah

| Pesan | Penyebab dan solusi |
|---|---|
| `TensorFlow belum terpasang` | Pasang `requirements-tf.txt` (lokal) atau tambahkan `tensorflow-cpu` ke `requirements.txt` (deploy). |
| `preprocessor.json tidak memuat kunci: [...]` | Berkas harus memuat `lo`, `hi`, `mean`, `std` (14 nilai). |
| `Kolom tidak ditemukan: [...]` | Nama kolom CSV harus persis `AF3, F7, ..., AF4`. |
| `Data hanya N baris, minimal W` | CSV lebih pendek daripada window model (16 atau 37). |
| `Input checkpoint ... tidak cocok` | Checkpoint bukan konfigurasi A sampai D; sesuaikan `w14.models` pada `results_documented.json`. |
| Halaman hasil kosong atau error JSON | Pastikan `data_docs/results_documented.json` ikut ter-commit. |

## Dataset dan rujukan

Roesler, O. (2013). *EEG Eye State*. UCI Machine Learning Repository. https://doi.org/10.24432/C57G7J
Kennedy, J., & Eberhart, R. (1995). Particle swarm optimization. *ICNN*. https://doi.org/10.1109/ICNN.1995.488968
Repository W12: https://github.com/04231090-beep/eeg-eye-state-w12-k14

