# Apotek Afhiat Farma — Hybrid Demand Forecasting & Restock Recommendation API

Layanan REST API berbasis **FastAPI** dan **CatBoost** untuk memprediksi permintaan obat multi-horizon (**H+1, H+2, H+3**) serta memberikan rekomendasi pengadaan stok (*restock*) otomatis untuk **589 SKU** di **Apotek Afhiat Farma**.

---

## Daftar Isi
- [Deskripsi Singkat Proyek](#deskripsi-singkat-proyek)
- [Permasalahan yang Diselesaikan](#permasalahan-yang-diselesaikan)

1. [Arsitektur & Alur Kerja Sistem](#1-arsitektur--alur-kerja-sistem)
2. [Analisis Keseimbangan Data & Segmentasi SKU](#2-analisis-keseimbangan-data--segmentasi-sku)
3. [Perbandingan Model & Teknik Peningkatan Kinerja](#3-perbandingan-model--teknik-peningkatan-kinerja)
4. [Evaluasi pada Data Uji (Holdout Set)](#4-evaluasi-pada-data-uji-holdout-set)
5. [Aturan Keputusan Restock](#5-aturan-keputusan-restock)
6. [Struktur Direktori Proyek](#6-struktur-direktori-proyek)
7. [Setup Environment, Tautan Model ML, & Cara Menjalankan Aplikasi](#7-setup-environment-tautan-model-ml--cara-menjalankan-aplikasi)
8. [Panduan Pengujian API di Swagger UI](#8-panduan-pengujian-api-di-swagger-ui)
9. [Penanganan Input Tidak Valid & Error Handling](#9-penanganan-input-tidak-valid--error-handling)
10. [Catatan Integrasi Backend & Frontend](#10-catatan-integrasi-backend--frontend)
11. [Pemenuhan Main Quest (Checklist Wajib)](#11-pemenuhan-main-quest-checklist-wajib)
12. [Side Quest: Pengembangan Model AI serta Penyajian dan Integrasi Model](#12-side-quest-pengembangan-model-ai-serta-penyajian-dan-integrasi-model)
13. [Sumber Data, Library, dan Referensi](#13-sumber-data-library-dan-referensi)

---

## Deskripsi Singkat Proyek

Repositori ini berisi **layanan AI (REST API) untuk peramalan permintaan dan rekomendasi restock obat** pada sistem pengelolaan stok obat digital Apotek Afhiat Farma. Layanan dibangun dengan **FastAPI** dan **CatBoost**, dilatih pada data penjualan harian 589 SKU, dan dipanggil oleh backend aplikasi web apotek untuk menampilkan status restock pada dashboard. Repositori ini memuat kode layanan API, kode pelatihan model (folder `notebooks/`), dan pengujian otomatis. **Berkas model tidak disertakan di repositori** dan diunduh dari Google Drive (lihat bagian [Tautan Model ML](#tautan-model-ml)).

Ringkas isi README ini: setup environment dan cara menjalankan aplikasi pada [bagian 7](#7-setup-environment-tautan-model-ml--cara-menjalankan-aplikasi), kontrak API pada bagian 5 dan 8–10, serta evaluasi model pada bagian 3–4.

---

## Permasalahan yang Diselesaikan

Apotek Afhiat Farma mengelola **589 SKU** obat. Keputusan kapan dan berapa banyak obat harus dipesan membutuhkan perkiraan kebutuhan beberapa hari ke depan: stok yang terlalu sedikit membuat penjualan hilang, sedangkan stok yang terlalu banyak membuat obat menumpuk. Kesulitannya, permintaan harian per obat sangat **jarang dan tidak beraturan** (*intermittent*); sebagian besar catatan harian bernilai `0`, sehingga model peramalan biasa mudah menebak terlalu rendah.

Model pada repositori ini menyelesaikan masalah tersebut sebagai bagian dari sistem pengelolaan stok obat digital apotek:

* **Masukan:** kode SKU (`id_obat`), stok fisik saat ini dari database backend, dan (opsional) riwayat penjualan harian terbaru.
* **Keluaran:** prediksi penjualan **H+1, H+2, H+3**, kebutuhan 3 hari pada kuantil **P50/P80/P90**, serta **status restock** (`Order Now`, `Monitor`, `Sufficient`) beserta jumlah yang disarankan untuk dipesan.
* **Pengguna hasil:** tim backend dan frontend, yang menampilkan rekomendasi tersebut pada dashboard apotek.

---

## 1. Arsitektur & Alur Kerja Sistem

Sistem dirancang untuk menjembatani data transaksi Point-of-Sale (POS) historis dengan stok fisik *real-time* di database apotek:

```text
[Data POS Historis (589 SKU)]
        │
        ▼
[Segmentasi SKU: ADI & Hari Terjual] ──► Segmen 1 (Fast/Medium)
        │                   ──► Segmen 2 (Intermittent/Lumpy)
        │                   ──► Segmen 3 (Ultra-Sparse)
        ▼
[Pelatihan 8 Model CatBoost] (Point Forecast + Quantile P50, P80, P90)
        │
        ▼
[Koreksi Quantile dari Data Validasi] ──► koreksi.json & sku_registry.parquet
        │
        ▼
[FastAPI REST Service] ◄── Stok Fisik Real-Time & Riwayat POS (DB Backend)
        │
        ▼
[Keputusan Restock & Kuantitas Order] ──► Dashboard Apotek (Frontend)
```

---

## 2. Analisis Keseimbangan Data & Segmentasi SKU

Sebagian besar catatan harian SKU bernilai `0` (tidak ada transaksi). Data ini **tidak seimbang**: nilai `0` jauh lebih banyak daripada hari dengan penjualan, dan sebaran penjualan antar-SKU sangat timpang (hanya 43 SKU yang tergolong cepat/menengah, sedangkan 201 SKU hampir tidak pernah laku). Kondisi ini ditangani dengan **membagi SKU ke dalam 3 segmen** yang dihitung hanya dari data latih (s.d. 25 Oktober 2026), sehingga tiap kelompok dimodelkan sesuai karakternya dan SKU yang hampir tidak pernah laku tidak memengaruhi model SKU yang aktif:

| Segmen | Jumlah SKU | Aturan | Model |
| :--- | :---: | :--- | :--- |
| `Segmen_1_Fast_Medium` | 43 | ADI < 5 dan terjual minimal 5 hari pada 21 Sep–25 Okt | CatBoost (H+1, H+2, H+3, quantile) |
| `Segmen_2_Intermittent_Lumpy` | 345 | SKU selain segmen 1 dan 3 | CatBoost (H+1, H+2, H+3, quantile) |
| `Segmen_3_Ultra_Sparse` | 201 | Tidak terjual pada 21 Sep–25 Okt dan maksimal 12 hari terjual pada data latih | Tanpa model: prediksi 0, quantile empiris dari data validasi |

---

## 3. Perbandingan Model & Teknik Peningkatan Kinerja

* **Fitur:** *lag* dan statistik bergulir penjualan, fitur kalender, harga, satuan, kelompok kategori, dan ADI (segmen 2).
* **Model produksi:** CatBoost dengan parameter tetap (500 iterasi, `depth` 4, `learning_rate` 0,03, `l2_leaf_reg` 10 untuk segmen 1 dan 12 untuk segmen 2). Loss RMSE untuk prediksi titik dan MultiQuantile untuk P50/P80/P90.
* **Koreksi:** faktor kalibrasi prediksi titik (1,085 segmen 1; 1,320 segmen 2) dan koreksi residual quantile, keduanya dihitung dari data validasi.

| Metrik (data uji, 589 SKU) | Baseline rata-rata 28 hari | Hybrid multi-segmen |
| :--- | :---: | :---: |
| WAPE total toko harian (H+1) | 18,58% | **13,33%** |
| RMSE kebutuhan 3 hari per SKU | 1,029 | **0,997** |
| Bias total kebutuhan 3 hari | -12% | **-2%** |

Model hybrid dipilih terutama karena bias totalnya kecil dan akurasi agregatnya lebih baik. Akurasi per SKU masih rendah (WAPE di atas 100%) karena permintaan sangat jarang, sehingga angka 13,33% tidak boleh dibaca sebagai akurasi per obat.

**Perbandingan seluruh model per segmen**

Semua model dibandingkan dengan metrik yang sama pada data uji (11–27 Nov 2026), yaitu MAE, RMSE, WAPE, dan bias untuk **total kebutuhan 3 hari (H+1 s.d. H+3)** per SKU. Bias negatif berarti prediksi terlalu rendah (risiko stok kosong), bias positif berarti terlalu tinggi (risiko stok menumpuk). Angka **tebal** adalah yang terbaik di antara model selain Baseline Zero, yang hanya menjadi batas bawah karena selalu memprediksi 0 (WAPE 100% dan bias -100%).

*Segmen 1 — Fast/Medium (43 SKU)*

| Model | MAE | RMSE | WAPE | Bias | Keterangan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 1. Baseline Zero | 2,7597 | 4,0077 | 100,00% | -100,00% | Pembanding |
| 2. Baseline rata-rata 28 hari (RM28 ×3) | 1,7674 | 2,5653 | 64,04% | -12,58% | Pembanding |
| 3. CatBoost global (mentah) | **1,7002** | 2,5264 | **61,61%** | -14,29% | |
| 4. AutoETS per SKU (musiman 7 hari) | 1,7470 | 2,6681 | 63,30% | -35,84% | |
| 5. CatBoost global + kalibrasi | 1,7252 | **2,4996** | 62,51% | **-6,97%** | **Terpilih** |

*Segmen 2 — Intermittent/Lumpy (345 SKU)*

| Model | MAE | RMSE | WAPE | Bias | Keterangan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 1. Baseline Zero | 0,4286 | 1,0916 | 100,00% | -100,00% | Pembanding |
| 2. Baseline rata-rata 28 hari (RM28 ×3) | 0,5392 | 0,9520 | 125,81% | -7,58% | Pembanding |
| 3. Direct CatBoost global (mentah) | 0,5337 | 0,9249 | 124,51% | -14,21% | |
| 4. Hurdle CatBoost (mentah) | **0,5285** | 0,9190 | **123,31%** | -11,81% | |
| 5. TSB per SKU (rolling) | 0,5346 | 0,9629 | 124,73% | **-3,13%** | |
| 6. Direct CatBoost global + kalibrasi | 0,5736 | 0,9157 | 133,82% | +13,26% | **Terpilih** |
| 7. Hurdle CatBoost + kalibrasi | 0,5595 | **0,9119** | 130,54% | +9,98% | |

*Segmen 3 — Ultra-Sparse (201 SKU)*

| Model | MAE | RMSE | WAPE | Bias | Keterangan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 1. Baseline Zero | 0,0839 | 0,3665 | 100,00% | -100,00% | **Terpilih** (kuantil empiris dari data validasi) |
| 2. Baseline rata-rata 28 hari (RM28 ×3) | 0,1252 | 0,3702 | 149,21% | -40,54% | Pembanding |

*Gabungan seluruh 589 SKU (kebutuhan 3 hari)*

| Model | MAE | RMSE | WAPE | Bias |
| :--- | :---: | :---: | :---: | :---: |
| Baseline Zero | 0,4812 | 1,3843 | 100,00% | -100,00% |
| Baseline rata-rata 28 hari (RM28 ×3) | **0,4876** | 1,0286 | **101,34%** | -11,63% |
| Hybrid multi-segmen (terpilih) | 0,4905 | **0,9966** | 101,95% | **-1,95%** |

### Kesimpulan: Model Terbaik, Kelebihan, dan Kekurangan

Tidak ada satu model yang terbaik di semua metrik, sehingga model dipilih per segmen dengan mempertimbangkan risiko stok kosong. Baseline Zero tidak dipilih untuk Segmen 1 dan 2 karena tidak pernah memprediksi permintaan, sehingga tidak bisa dipakai untuk rekomendasi restock.

| Segmen | Model terpilih | Kelebihan | Kekurangan |
| :--- | :--- | :--- | :--- |
| 1 (43 SKU) | CatBoost global + kalibrasi | Bias paling kecil (-6,97%, dibanding -14,29% mentah dan -35,84% AutoETS) dan RMSE terendah, sehingga lebih aman dari stok kosong. Satu model global untuk 43 SKU. | MAE dan WAPE sedikit lebih buruk daripada CatBoost mentah (62,51% vs 61,61%) dan hanya sekitar 1,5 poin lebih baik daripada baseline RM28. Cakupan P80 (74%) masih di bawah target 80%. AutoETS justru sedikit lebih baik pada WAPE harian H+1 (95,14% vs 98,53%), tetapi bias -38,76%. |
| 2 (345 SKU) | Direct CatBoost global + kalibrasi | Memperbaiki prediksi mentah yang terlalu rendah (-14,21%) dan memiliki RMSE terendah kedua (0,9157). Satu model per horizon sehingga lebih sederhana dilayani lewat API daripada Hurdle (dua tahap). | Paling banyak menebak berlebih (+13,26%) sehingga MAE dan WAPE-nya terburuk di antara model berbasis ML (133,82%) dan berisiko stok menumpuk. Hurdle + kalibrasi sedikit lebih baik di ketiga metrik (selisih kecil). TSB memiliki bias terkecil (-3,13%) tetapi RMSE paling tinggi di antara model non-baseline (0,9629). |
| 3 (201 SKU) | Prediksi 0 + kuantil empiris | Tidak memicu `Order Now` palsu pada obat yang hampir tidak pernah laku. MAE, RMSE, dan WAPE lebih baik daripada RM28. | Tidak dapat mengantisipasi penjualan yang tetap terjadi (253 unit pada data uji); keputusan hanya bergantung pada kuantil empiris dan stok. |
| Gabungan | Hybrid multi-segmen | Bias total terkecil (-1,95%), RMSE terendah (0,9966), dan WAPE total toko harian H+1 turun dari 18,58% menjadi 13,33%. | MAE dan WAPE per SKU sedikit lebih buruk daripada baseline RM28 (101,95% vs 101,34%). Bias total yang kecil sebagian berasal dari saling mengimbangi antar segmen (Segmen 2 berlebih, Segmen 3 kurang). |

Karena itu, **model hybrid layak dipakai untuk keputusan restock**, bukan untuk membaca akurasi per obat. Nilai yang paling bisa diandalkan adalah total kebutuhan dan status restock, sedangkan prediksi satu obat pada satu hari tetap sangat tidak pasti.

---

## 4. Evaluasi pada Data Uji (Holdout Set)

Pembagian waktu: latih s.d. 25 Okt 2026 (14–20 Sep dikeluarkan dari target), validasi 26 Okt–10 Nov, uji 11–27 Nov 2026. Pembagian ini berbeda dari kolom `split` bawaan dataset.

| Cakupan quantile (data uji) | P50 | P80 | P90 |
| :--- | :---: | :---: | :---: |
| Segmen 1 | 42% | 74% | 89% |
| Segmen 2 | 76% | 83% | 91% |
| Segmen 3 | 93% | 93% | 93% |

P80 segmen 1 masih di bawah target. Cakupan tinggi pada segmen 2 (P50) dan segmen 3 disebabkan banyaknya nilai nol.

**Keterbatasan**
* Model produksi dilatih ulang s.d. 27 Nov 2026, sedangkan metrik di atas berasal dari model yang dilatih s.d. 10 Nov 2026.
* Stok historis pada dataset hanya estimasi dan tidak digunakan sebagai fitur.
* Jika `riwayat_penjualan_harian` tidak dikirim, prediksi memakai riwayat s.d. 27 Nov 2026 seolah-olah tanggal tersebut adalah kemarin. Untuk penggunaan harian, backend wajib mengirim riwayat terbaru yang berakhir sehari sebelum `tanggal_prediksi`, termasuk hari tanpa penjualan (0).

Eksperimen awal (LightGBM, Optuna, *early stopping*) merupakan eksplorasi dan bukan model produksi.

---

## 5. Aturan Keputusan Restock

API menggabungkan hasil prediksi kebutuhan 3 hari ke depan dengan **`stok_saat_ini`** (stok fisik *real-time* dari database backend) menggunakan aturan berikut:

| Status Restock | Kondisi Logika | Rekomendasi Kuantitas Order (`rekomendasi_restock_qty`) |
| :--- | :--- | :--- |
| **`Order Now`** | `round(buffer_3d_p80) > 0` **dan** `stok_saat_ini <= round(demand_3d_p50)` | $\lceil \text{buffer\_3d\_p80} - \text{stok\_saat\_ini} \rceil$ |
| **`Monitor`** | (`round(buffer_3d_p80) > 0` **dan** `P50 < stok_saat_ini <= P80`) **atau** (`round(buffer_3d_p80) == 0` **dan** `stok_saat_ini == 0`) | $\max(0, \lceil \text{buffer\_3d\_p80} - \text{stok\_saat\_ini} \rceil)$ |
| **`Sufficient`** | `stok_saat_ini > round(buffer_3d_p80)` (termasuk SKU *ultra-sparse* dengan `p80 == 0` dan `stok >= 1`) | `0` |
| **`Stok Belum Diketahui`** | `stok_saat_ini` bernilai `null` | $\lceil \text{buffer\_3d\_p80} \rceil$ (referensi target buffer) |
| **`Data Belum Cukup`** | `id_obat` belum terdaftar di 589 SKU | `0` (tidak ada rekomendasi) |

---

## 6. Struktur Direktori Proyek

```text
afhiat_farma_api/
├── app/
│   ├── __init__.py
│   ├── main.py                  # Entrypoint FastAPI, routing, CORS, & konfigurasi Swagger UI
│   ├── schemas.py               # Skema validasi request/response Pydantic
│   └── services/
│       └── forecast_service.py  # Engine inferensi CatBoost, fitur, kalibrasi, & aturan restock
├── models_prod/                 # TIDAK ada di repositori: unduh dari Google Drive (8 file .cbm, koreksi.json, sku_registry.parquet)
├── modal_app.py                 # Konfigurasi deployment online di Modal
├── notebooks/
│   ├── 01_preprocess_dan_segmentasi.ipynb
│   ├── 02_benchmark_pengerjaan1.ipynb
│   ├── 03_pengerjaan 2 dan 3.ipynb
│   └── 04_export_model_dan_perbaikan.ipynb
├── tests/
│   └── test_api.py              # Pengujian otomatis endpoint & logika tiap segmen (pytest)
├── .gitignore                   # Mengecualikan .venv, __pycache__, dan models_prod/
├── requirements.txt             # Daftar dependensi Python
├── runtime.txt                  # Versi Python untuk platform hosting
└── README.md                    # Dokumentasi proyek & panduan pengujian
```

---

## 7. Setup Environment, Tautan Model ML, & Cara Menjalankan Aplikasi

### Prasyarat
* Python **3.10+** (mendukung macOS, Linux, dan Windows) dan `git`.
* Akses ke folder Google Drive berisi model (lihat [Tautan Model ML](#tautan-model-ml)).

### Setup Environment

**1. Salin repositori dan masuk ke foldernya**
```bash
git clone <URL repositori>
cd <nama folder repositori>
```

**2. Buat virtual environment dan pasang dependensi**

macOS / Linux (`zsh` / `bash`):
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**3. Unduh model dan letakkan pada folder `models_prod/`** (langkah rinci pada bagian di bawah).

**4. Variabel environment.** Layanan forecasting **tidak memerlukan berkas `.env` atau kredensial** apa pun, sehingga tidak ada `.env.example`. Satu-satunya langkah login adalah `modal setup`, dan hanya diperlukan jika ingin men-*deploy* ke Modal (bagian 11).

### Tautan Model ML

Berkas model produksi disimpan di Google Drive dan tidak disertakan di repositori:

**[Unduh model ML (Google Drive)](https://drive.google.com/drive/folders/1Wb3tEHRpaMoxGYnB2SzIUug1ijw3RwFy?usp=drive_link)**

Folder tersebut berisi 8 file model CatBoost (`.cbm`), `koreksi.json`, dan `sku_registry.parquet`. Cara memakainya:

1. Unduh seluruh isi folder Drive.
2. Buat folder `models_prod/` di *root* proyek (sejajar dengan `app/`) dan letakkan seluruh berkas tersebut langsung di dalamnya.
3. Aplikasi memuat model dari `models_prod/` secara otomatis saat *startup*; tidak ada kode tambahan yang perlu dijalankan.

Struktur akhir yang diharapkan:
```text
models_prod/
├── *.cbm            (8 file model)
├── koreksi.json
└── sku_registry.parquet
```
Akses folder Drive telah dibagikan kepada akun `capstone@student.devacademy.id` (lihat dan unduh).

### Cara Menjalankan Aplikasi

Pastikan virtual environment aktif dan folder `models_prod/` sudah terisi, lalu jalankan server API:
```bash
uvicorn app.main:app --reload --port 8000
```
Server berjalan di **`http://127.0.0.1:8000`** dan otomatis mengarahkan browser ke **Swagger UI** (`/docs`). Pengecekan cepat: buka `http://127.0.0.1:8000/health`; respons yang benar memuat `"status": "ok"` dan `"total_registered_skus": 589`. Skenario pengujian lengkap ada pada bagian 8.

Jika `models_prod/` kosong atau tidak lengkap, layanan tidak dapat memuat model dan endpoint prediksi membalas `503` (bagian 9).

### Menjalankan Pengujian Otomatis (`pytest`)
Pastikan seluruh model dan aturan bisnis berjalan normal sebelum menyalakan server:
```bash
python -m pytest -v
```
Output yang diharapkan: `2 passed`.

---

## 8. Panduan Pengujian API di Swagger UI

Buka browser dan kunjungi **`http://127.0.0.1:8000/docs`** (alternatif ReDoc tersedia di `http://127.0.0.1:8000/redoc`). Panduan yang sama dapat dicoba pada layanan online di [https://ziraaaxo--afhiat-farma-forecast-api-fastapi-app.modal.run/docs](https://ziraaaxo--afhiat-farma-forecast-api-fastapi-app.modal.run/docs); ganti alamat lokal dengan URL tersebut.

### Langkah 1: Verifikasi Kesehatan Layanan & Katalog SKU
1. Klik **`GET /health`** $\rightarrow$ klik **Try it out** $\rightarrow$ klik **Execute**.
   * Pastikan response status **`200 OK`** dengan `"status": "ok"` dan `"total_registered_skus": 589`.
2. Klik **`GET /skus/{id_obat}`** $\rightarrow$ klik **Try it out** $\rightarrow$ masukkan `PRD578` $\rightarrow$ klik **Execute**.
   * Pastikan muncul profil SKU (*Vitamin*, kemasan *Strip*, `segmen`: `Segmen_1_Fast_Medium`).

### Langkah 2: Uji Skenario Prediksi Satuan (`POST /predict`)
Klik **`POST /predict`** $\rightarrow$ klik **Try it out**, lalu uji skenario berikut dengan menyalin JSON ke kolom **Request body** dan menekan **Execute**:

#### Skenario A — Obat Cepat Laku dengan Stok Kritis (*Segmen 1: Fast/Medium*)
Menguji pemicuan status **`Order Now`** saat stok fisik hampir habis:
```json
{
  "id_obat": "PRD578",
  "stok_saat_ini": 1,
  "tanggal_prediksi": "2026-11-28"
}
```
* **Hasil yang diharapkan:** `segmen` = `"Segmen_1_Fast_Medium"`, `status_restock` = `"Order Now"`, dan `rekomendasi_restock_qty > 0`.

#### Skenario B — Obat Cepat Laku dengan Stok Aman (*Cek Threshold `Sufficient`*)
```json
{
  "id_obat": "PRD578",
  "stok_saat_ini": 20,
  "tanggal_prediksi": "2026-11-28"
}
```
* **Hasil yang diharapkan:** `status_restock` berubah menjadi `"Sufficient"` dan `rekomendasi_restock_qty` = `0`.

#### Skenario C — Obat Laku Sesekali (*Segmen 2: Intermittent/Lumpy*)
```json
{
  "id_obat": "PRD061",
  "stok_saat_ini": 1,
  "tanggal_prediksi": "2026-11-28"
}
```
* **Hasil yang diharapkan:** `segmen` = `"Segmen_2_Intermittent_Lumpy"`, nilai `demand_3d_p50 <= buffer_3d_p80 <= demand_3d_p90`.

#### Skenario D — Obat Jarang Laku (*Segmen 3: Ultra-Sparse — Pencegahan False Alarm*)
```json
{
  "id_obat": "PRD337",
  "stok_saat_ini": 0,
  "tanggal_prediksi": "2026-11-28"
}
```
* **Hasil yang diharapkan:** `status_restock` = `"Monitor"` (jika stok `0`) atau `"Sufficient"` (jika stok `1`), dan **tidak** memicu `"Order Now"`.

#### Skenario E — Prediksi dengan Riwayat Transaksi POS Terbaru (28 Hari)
```json
{
  "id_obat": "PRD523",
  "stok_saat_ini": 3,
  "tanggal_prediksi": "2026-12-01",
  "riwayat_penjualan_harian": [
    1, 2, 2, 2, 0, 3, 4,
    3, 6, 1, 2, 5, 2, 1,
    1, 2, 6, 4, 5, 3, 1,
    2, 4, 3, 2, 4, 5, 6
  ]
}
```
* **Hasil yang diharapkan:** Fitur *rolling* dihitung ulang secara *live* dan menghasilkan estimasi kebutuhan 3 hari yang menyesuaikan tren 7 hari terakhir.

### Langkah 3: Uji Prediksi Massal untuk Dashboard (`POST /predict/batch`)
Klik **`POST /predict/batch`** $\rightarrow$ **Try it out** $\rightarrow$ masukkan payload gabungan lintas segmen + 1 SKU baru (`PRD999`):
```json
{
  "items": [
    { "id_obat": "PRD578", "stok_saat_ini": 1, "tanggal_prediksi": "2026-11-28" },
    { "id_obat": "PRD523", "stok_saat_ini": 4, "tanggal_prediksi": "2026-11-28" },
    { "id_obat": "PRD061", "stok_saat_ini": 1, "tanggal_prediksi": "2026-11-28" },
    { "id_obat": "PRD337", "stok_saat_ini": 0, "tanggal_prediksi": "2026-11-28" },
    { "id_obat": "PRD999", "stok_saat_ini": 5, "tanggal_prediksi": "2026-11-28" }
  ]
}
```
* **Hasil yang diharapkan:** `"count": 5`, muncul ringkasan `"summary_status"`, dan `"PRD999"` dikembalikan sebagai `"Unknown_New_SKU"` dengan status `"Data Belum Cukup"`.

---

## 9. Penanganan Input Tidak Valid & Error Handling

API dilengkapi validasi skema **Pydantic** dan penanganan pengecualian terstruktur agar sistem tetap stabil saat menerima masukan tidak valid:

| Jenis Kesalahan / Kasus Khusus | HTTP Status | Respons / Perilaku Sistem |
| :--- | :---: | :--- |
| `riwayat_penjualan_harian` kurang dari 28 nilai atau bernilai negatif | `422 Unprocessable Entity` | Ditolak oleh validasi. |
| Format `tanggal_prediksi` salah (bukan `YYYY-MM-DD`) atau `stok_saat_ini < 0` | `422 Unprocessable Entity` | Mengembalikan detail field dan pesan validasi yang jelas dari Pydantic. |
| Kode `id_obat` tidak ditemukan pada endpoint `GET /skus/{id_obat}` | `404 Not Found` | Mengembalikan JSON `{"detail": "SKU '...' tidak ditemukan di registry."}`. |
| Kode `id_obat` baru (belum ada di 589 SKU latih) pada `POST /predict` | `200 OK` (*Graceful Fallback*) | Tidak gagal; mengembalikan `Unknown_New_SKU` dengan status `Data Belum Cukup` tanpa rekomendasi jumlah. |
| `stok_saat_ini` bernilai `null` | `200 OK` | Mengembalikan status `"Stok Belum Diketahui"` beserta nilai kuantil buffer P80 sebagai acuan. |
| Permintaan `POST /predict/batch` kosong (`items: []`) atau melebihi 1.000 item | `422 Unprocessable Entity` | Menolak payload di luar batas (`min_length=1`, `max_length=1000`) untuk menjaga latensi server. |
| Layanan model belum selesai dimuat saat *startup* | `503 Service Unavailable` | Mengembalikan JSON `{"detail": "Forecast service belum siap."}`. |

---

## 10. Catatan Integrasi Backend & Frontend

* **Sumber `stok_saat_ini`:** Backend wajib mengirimkan angka stok fisik *real-time* dari tabel inventori database aplikasi (bukan kolom `stok_lag_1` dari dataset POS historis).
* **Rendering Dashboard Frontend:** Gunakan endpoint `POST /predict/batch` untuk mengambil status seluruh daftar obat sekaligus, lalu manfaatkan objek `summary_status` untuk menampilkan kartu ringkasan jumlah obat berstatus **`Order Now`**, **`Monitor`**, dan **`Sufficient`**. Status **`Stok Belum Diketahui`** dan **`Data Belum Cukup`** juga perlu ditampilkan.
* **Riwayat penjualan:** Kirim `riwayat_penjualan_harian` terbaru (minimal 28 hari, urut dari lama ke baru, hari tanpa penjualan diisi `0`) yang berakhir sehari sebelum `tanggal_prediksi`.

---

## 11. Pemenuhan Main Quest (Checklist Wajib)

Semua butir *Main Quest (Minimum Viable Product)* untuk tech stack **Next Gen AI Engineer** telah dikerjakan.

| No | Butir Main Quest | Status | Penjelasan & Lokasi |
| :---: | :--- | :---: | :--- |
| 1 | Menjelaskan permasalahan yang mau diselesaikan model di README | ✅ | Bagian [Permasalahan yang Diselesaikan](#permasalahan-yang-diselesaikan). |
| 2 | Membangun model AI yang disesuaikan dengan keadaan data dari tim Data Science | ✅ | Data sangat jarang (mayoritas `0`), sehingga SKU dibagi menjadi 3 segmen dan tiap segmen memakai model berbeda (bagian 2–4). |
| 3 | Menerapkan tahapan preprocessing sebelum data dipakai model | ✅ | Lihat rincian di bawah tabel. |
| 4 | Menggunakan data/library/sumber lain dengan mencantumkan sumbernya | ✅ | Bagian [Sumber Data, Library, dan Referensi](#13-sumber-data-library-dan-referensi). |
| 5 | Fitur tambahan generatif AI dengan API model proprietary | ✅ | Fitur GenAI proyek ini adalah chatbot panduan pemakaian website yang memanfaatkan API model proprietary. Komponen tersebut berada di luar kode repositori forecasting ini, sehingga implementasinya tidak dijelaskan di sini. |
| 6 | Membandingkan minimal 2 model dengan metrik sama, lengkap dengan tabel dan alasan pemilihan | ✅ | Bagian 3: tabel seluruh model per segmen, tabel gabungan, dan kesimpulan kelebihan serta kekurangan. |
| 7 | Bekerja sama dengan Full-stack membuat REST API (FastAPI/Flask) agar model bisa diakses online oleh backend | ✅ | FastAPI pada `app/main.py`, kontrak pada bagian 5 dan 8–10, dan deployment online di Modal (lihat bawah). |

**Preprocessing (butir 3)** — dikerjakan pada `notebooks/01_preprocess_dan_segmentasi.ipynb` dan `02_benchmark_pengerjaan1.ipynb`:

* Menyatukan 103 label kategori obat menjadi 14 kelompok terapi (`kategori_grup`).
* Menutup anomali 14–20 Sep 2026 (masa transisi POS dan toko tutup 20 Sep): riwayat penjualan pada rentang itu diisi dengan nilai t-7 **hanya untuk membentuk fitur lag dan rolling**. Rentang tersebut juga dikeluarkan dari target latih (*purge*).
* Menghitung ulang fitur *lag* (1, 2, 3, 7, 14, 28 hari), rata-rata dan simpangan baku bergulir, jumlah hari terjual, dan hari sejak penjualan terakhir, semuanya hanya memakai data sebelum hari prediksi agar tidak terjadi kebocoran data.
* Pembagian waktu kronologis (tanpa acak): *warmup*, latih tahap 1, transisi (*purged*), latih tahap 2, validasi, dan uji.
* Segmentasi SKU berdasarkan ADI dan jumlah hari terjual, dihitung hanya dari data latih (bagian 2).

**Serving model sebagai REST API online (butir 7)**

* Endpoint utama: `GET /health`, `GET /skus/{id_obat}`, `POST /predict`, dan `POST /predict/batch`. Backend juga dapat memakai alias `POST /api/v1/predict` dan `POST /api/v1/predict/batch`.
* `modal_app.py` membungkus aplikasi FastAPI yang sama sebagai layanan web di Modal (CPU 1, memori 1 GB), dengan folder `app/` dan `models_prod/` disalin ke dalam image:

```bash
pip install modal
modal setup                      # login sekali
modal deploy modal_app.py        # mencetak URL publik layanan
```

* Folder `models_prod/` harus sudah ada di komputer lokal (diunduh dari Google Drive) sebelum `modal deploy`, karena disalin ke dalam image.
* Setelah di-*deploy*, backend memanggil URL publik tersebut. **Layanan yang sudah berjalan:** `https://ziraaaxo--afhiat-farma-forecast-api-fastapi-app.modal.run` (Swagger UI: [`/docs`](https://ziraaaxo--afhiat-farma-forecast-api-fastapi-app.modal.run/docs), ReDoc: `/redoc`, pengecekan layanan: `/health`).
* CORS dibuka sehingga frontend juga dapat memanggil API langsung.

---

## 12. Side Quest: Pengembangan Model AI serta Penyajian dan Integrasi Model

Bagian *Side Quest / Checklist Opsional (Nilai Tambah)* yang dikerjakan pada kategori **Pengembangan Model AI** (12.1) dan **Penyajian dan Integrasi Model** (12.2).

### 12.1 Pengembangan Model AI

| Butir Side Quest | Status | Penjelasan & Lokasi |
| :--- | :---: | :--- |
| Memeriksa keseimbangan jumlah data antarkelas pada dataset dari tim Data Science dan menanganinya jika tidak seimbang, lalu menjelaskan penanganannya di README | ✅ | Data tidak seimbang: sebagian besar catatan harian bernilai `0` dan sebaran penjualan antar-SKU timpang. Penanganannya adalah membagi 589 SKU menjadi 3 segmen (43, 345, dan 201 SKU) berdasarkan ADI dan jumlah hari terjual yang dihitung hanya dari data latih. Segmen 1 dan 2 dimodelkan terpisah, sedangkan Segmen 3 (hampir tidak pernah laku) tidak dimodelkan dan memakai prediksi 0 dengan kuantil empiris. Lihat bagian 2 dan perbandingan per segmen pada bagian 3. |
| Menerapkan teknik untuk meningkatkan kinerja model, seperti augmentasi data atau penyetelan *hyperparameter*, lalu menuliskan pengaruhnya terhadap hasil model di README | ✅ | Teknik yang diterapkan: kalibrasi prediksi titik (faktor 1,085 untuk Segmen 1 dan 1,320 untuk Segmen 2), koreksi residual kuantil dari data validasi, dan regularisasi CatBoost (`l2_leaf_reg` 10 dan 12, `depth` 4, `learning_rate` 0,03). Pengaruh kalibrasi pada data uji ada di tabel bawah. Eksplorasi LightGBM dan Optuna hanya percobaan awal; hasilnya tidak dilaporkan dan parameter produksi tetap. |
| Menguji model menggunakan data uji yang disisihkan dengan metrik yang sesuai dengan jenis tugasnya, lalu menuliskan hasilnya di README | ✅ | Data uji (11–27 Nov 2026) dipisah secara kronologis dari data latih dan validasi. Karena tugasnya peramalan permintaan, metrik yang dipakai adalah MAE, RMSE, WAPE, dan bias kebutuhan 3 hari per SKU, serta cakupan kuantil P50/P80/P90. Hasil ada pada bagian 3 dan 4. |

**Pengaruh kalibrasi terhadap hasil model (data uji, kebutuhan 3 hari)**

| Segmen | Model | MAE | RMSE | WAPE | Bias |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | CatBoost global (mentah) | 1,7002 | 2,5264 | 61,61% | -14,29% |
| 1 | CatBoost global + kalibrasi | 1,7252 | 2,4996 | 62,51% | -6,97% |
| 2 | Direct CatBoost global (mentah) | 0,5337 | 0,9249 | 124,51% | -14,21% |
| 2 | Direct CatBoost global + kalibrasi | 0,5736 | 0,9157 | 133,82% | +13,26% |

Kalibrasi menurunkan RMSE dan memperkecil bias pada Segmen 1, tetapi MAE dan WAPE sedikit memburuk. Pada Segmen 2, kalibrasi menurunkan RMSE namun menggeser bias dari terlalu rendah menjadi terlalu tinggi dan memperburuk MAE serta WAPE. Kalibrasi tetap dipakai karena prediksi yang terlalu rendah berisiko membuat stok kosong; pertimbangan lengkap ada pada kesimpulan bagian 3.

### 12.2 Penyajian dan Integrasi Model

Bagian *Side Quest / Checklist Opsional (Nilai Tambah)* yang dikerjakan pada kategori **Penyajian dan Integrasi Model**:

| Butir Side Quest | Status | Penjelasan & Lokasi |
| :--- | :---: | :--- |
| Menyepakati kontrak API bersama tim Full-stack (endpoint, format request/response, kode error) sebelum pengembangan dimulai | ✅ | Kontrak disepakati bersama tim Full-stack. Isinya: endpoint dan contoh payload (bagian 8), skema request/response pada `app/schemas.py`, kode error (bagian 9), serta aturan pengiriman data (bagian 10). |
| Menangani input tidak valid dan kegagalan layanan AI (termasuk API generatif lambat atau mencapai batas kuota gratis) dengan pesan jelas bagi pengguna | ✅ | Pada layanan forecasting, input tidak valid ditolak dengan `422` dan pesan field dari Pydantic, SKU tidak ditemukan menghasilkan `404`, SKU baru dibalas `200` dengan status `Data Belum Cukup`, dan model yang belum siap dimuat dibalas `503` (tabel bagian 9). Endpoint forecasting tidak memanggil API generatif, sehingga lambat atau habisnya kuota API generatif tidak memengaruhi layanan ini. Penanganan kegagalan API generatif berada pada komponen chatbot. |
| Mengintegrasikan solusi ke kanal yang dipakai UMKM, seperti Telegram atau WhatsApp | ⬜ Belum | Belum diimplementasikan. API sudah berbentuk REST sehingga dapat dipanggil dari bot kanal tersebut jika dikerjakan nanti. |
| Menyediakan dokumentasi API yang dapat dicoba langsung, seperti Swagger atau OpenAPI | ✅ | Swagger UI pada `/docs` dan ReDoc pada `/redoc`, dengan contoh payload siap pakai pada tiap endpoint (`openapi_examples`) dan panduan pengujian pada bagian 8. |

---

## 13. Sumber Data, Library, dan Referensi

**Data**

| Sumber | Pemakaian |
| :--- | :--- |
| Dataset Apotek Afhiat Farma (`Fitur_v2_Campuran.xlsx`), disiapkan oleh tim Data Science | Campuran data transaksi asli apotek dan data sintetis beserta fitur turunannya; menjadi satu-satunya sumber data latih, validasi, dan uji. |

Tidak ada API data publik atau dataset eksternal lain yang dipakai pada model forecasting.

**Library dan layanan**

| Item | Pemakaian | Sumber |
| :--- | :--- | :--- |
| CatBoost | Model produksi (prediksi titik dan MultiQuantile) | https://catboost.ai |
| StatsForecast (Nixtla) | Pembanding AutoETS dan TSB | https://nixtlaverse.nixtla.io/statsforecast |
| scikit-learn | Perhitungan MAE dan RMSE | https://scikit-learn.org |
| pandas, NumPy, PyArrow, openpyxl | Pengolahan data, penyimpanan Parquet, dan pembacaan Excel | https://pandas.pydata.org, https://numpy.org, https://arrow.apache.org/docs/python, https://openpyxl.readthedocs.io |
| FastAPI, Uvicorn, Pydantic | REST API, server, dan validasi skema | https://fastapi.tiangolo.com, https://www.uvicorn.org, https://docs.pydantic.dev |
| pytest, httpx | Pengujian otomatis API | https://docs.pytest.org, https://www.python-httpx.org |
| Modal | Hosting layanan secara online | https://modal.com |
| Google Colab | Lingkungan pelatihan dan eksperimen | https://colab.research.google.com |
| Google Drive | Penyimpanan berkas model produksi | https://drive.google.com |
| LightGBM, Optuna | Hanya eksperimen awal; bukan model produksi | https://lightgbm.readthedocs.io, https://optuna.org |

**Referensi metode**

* Teunter, R. H., Syntetos, A. A., & Babai, M. Z. (2011). *Intermittent demand: Linking forecasting to inventory obsolescence.* European Journal of Operational Research, 214(3), 606–615. Dasar metode TSB yang dipakai sebagai pembanding Segmen 2.
