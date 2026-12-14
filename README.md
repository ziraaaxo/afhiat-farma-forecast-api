# Apotek Afhiat Farma — Hybrid Demand Forecasting & Restock Recommendation API

Layanan REST API berbasis **FastAPI** dan **CatBoost** untuk memprediksi permintaan obat multi-horizon (**H+1, H+2, H+3**) serta memberikan rekomendasi pengadaan stok (*restock*) otomatis untuk **589 SKU** di **Apotek Afhiat Farma**.

---

## Daftar Isi
1. [Arsitektur & Alur Kerja Sistem](#1-arsitektur--alur-kerja-sistem)
2. [Analisis Keseimbangan Data & Segmentasi SKU](#2-analisis-keseimbangan-data--segmentasi-sku)
3. [Perbandingan Model & Teknik Peningkatan Kinerja](#3-perbandingan-model--teknik-peningkatan-kinerja)
4. [Evaluasi pada Data Uji (Holdout Set)](#4-evaluasi-pada-data-uji-holdout-set)
5. [Aturan Keputusan Restock](#5-aturan-keputusan-restock)
6. [Struktur Direktori Proyek](#6-struktur-direktori-proyek)
7. [Instalasi & Menjalankan Server Lokal](#7-instalasi--menjalankan-server-lokal)
8. [Panduan Pengujian API di Swagger UI](#8-panduan-pengujian-api-di-swagger-ui)
9. [Penanganan Input Tidak Valid & Error Handling](#9-penanganan-input-tidak-valid--error-handling)
10. [Catatan Integrasi Backend & Frontend](#10-catatan-integrasi-backend--frontend)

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

Sebagian besar catatan harian SKU bernilai `0` (tidak ada transaksi). Kondisi ini ditangani dengan **membagi SKU ke dalam 3 segmen** yang dihitung hanya dari data latih (s.d. 25 Oktober 2026):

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

**Perbandingan dua model pada Segmen 1 (data uji, kebutuhan 3 hari)**

| Model | WAPE | RMSE | Bias |
| :--- | :---: | :---: | :---: |
| AutoETS per SKU | 63,3% | 2,67 | -36% |
| CatBoost global + kalibrasi (**terpilih**) | 62,5% | 2,50 | -7% |

CatBoost dipilih terutama karena AutoETS konsisten menebak terlalu rendah, yang berisiko bikin stok kosong.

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
├── models_prod/                 # Artefak model produksi (8 file .cbm, koreksi.json, sku_registry.parquet)
├── notebooks/
│   └── 01.ipynb
│   ├── 02.ipynb      
│   ├── 03.ipynb               
│   ├── 04.ipynb                       
├── tests/
│   └── test_api.py              # Pengujian otomatis endpoint & logika tiap segmen (pytest)
└── Dockerfile    
└── README.md                    # Dokumentasi proyek & panduan pengujian        
├── requirements.txt             # Daftar dependensi Python
├── runtime.txt       
```

---

## 7. Instalasi & Menjalankan Server Lokal

### Prasyarat
* Python **3.10+** (mendukung macOS, Linux, dan Windows).
* Folder `models_prod/` sudah diekstrak di *root* direktori proyek.

### Langkah Instalasi

**macOS / Linux (`zsh` / `bash`):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Menjalankan Pengujian Otomatis (`pytest`)
Pastikan seluruh model dan aturan bisnis berjalan normal sebelum menyalakan server:
```bash
python -m pytest -v
```
Output yang diharapkan: `2 passed`.

### Menjalankan Server API
```bash
uvicorn app.main:app --reload --port 8000
```
Server akan berjalan di **`http://127.0.0.1:8000`** dan otomatis mengarahkan browser ke halaman **Swagger UI** (`/docs`).

---

## 8. Panduan Pengujian API di Swagger UI

Buka browser dan kunjungi **`http://127.0.0.1:8000/docs`** (alternatif ReDoc tersedia di `http://127.0.0.1:8000/redoc`).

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