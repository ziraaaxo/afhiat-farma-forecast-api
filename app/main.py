from collections import Counter
from contextlib import asynccontextmanager
from typing import Annotated, Optional

from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ErrorResponse,
    PredictRequest,
    PredictResponse,
)
from app.services.forecast_service import DemandForecastService

forecast_service: Optional[DemandForecastService] = None

OPENAPI_TAGS = [
    {
        "name": "System",
        "description": "Pengecekan kesehatan layanan, versi model produksi, dan metadata kalibrasi.",
    },
    {
        "name": "Catalog",
        "description": "Lookup profil dan segmen permintaan 589 SKU Apotek Afhiat Farma.",
    },
    {
        "name": "Forecasting",
        "description": "Prediksi permintaan 3 hari ke depan (H+1..H+3), kuantil buffer (P50/P80/P90), dan rekomendasi status restock.",
    },
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global forecast_service
    forecast_service = DemandForecastService()
    yield


app = FastAPI(
    title="Apotek Afhiat Farma — Demand Forecasting & Restock API",
    description=(
        "REST API prediksi permintaan obat multi-horizon (**H+1, H+2, H+3**) dan rekomendasi restock "
        "berbasis segmentasi SKU (*Fast/Medium*, *Intermittent/Lumpy*, dan *Ultra-Sparse*).\n\n"
        "### Aturan Keputusan Stok (`status_restock`)\n"
        "- **Order Now**: `stok_saat_ini <= round(demand_3d_p50)` (untuk SKU aktif dengan `round(buffer_3d_p80) > 0`)\n"
        "- **Monitor**: `round(demand_3d_p50) < stok_saat_ini <= round(buffer_3d_p80)` atau SKU jarang laku (`p80 == 0`) dengan stok `0`\n"
        "- **Sufficient**: `stok_saat_ini > round(buffer_3d_p80)`\n"
        "- **Stok Belum Diketahui**: `stok_saat_ini` bernilai `null`\n"
        "- **Data Belum Cukup**: SKU belum terdaftar, tidak ada prediksi"
    ),
    version="2.0.0",
    openapi_tags=OPENAPI_TAGS,
    docs_url="/docs",
    redoc_url="/redoc",
    swagger_ui_parameters={
        "docExpansion": "list",
        "defaultModelsExpandDepth": 2,
        "filter": True,
        "tryItOutEnabled": True,
        "displayRequestDuration": True,
        "syntaxHighlight.theme": "monokai",
    },
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_service() -> DemandForecastService:
    if forecast_service is None:
        raise HTTPException(status_code=503, detail="Forecast service belum siap.")
    return forecast_service


@app.get("/", include_in_schema=False)
def root_redirect_to_swagger():
    """Otomatis arahkan browser ke tampilan Swagger UI."""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["System"], summary="Cek status server & model aktif")
def health_check():
    svc = _get_service()
    return {
        "status": "ok",
        "model_version": svc.meta["model_version"],
        "trained_until": svc.meta["trained_until"],
        "total_registered_skus": len(svc.sku_map),
        "notes": svc.meta["notes"],
    }


@app.get(
    "/skus/{id_obat}",
    tags=["Catalog"],
    summary="Ambil metadata & segmen satu SKU",
    responses={404: {"model": ErrorResponse, "description": "SKU tidak ditemukan di registry"}},
)
def get_sku_metadata(id_obat: str):
    svc = _get_service()
    sku_id = str(id_obat).strip()
    if sku_id not in svc.sku_map:
        raise HTTPException(status_code=404, detail=f"SKU '{sku_id}' tidak ditemukan di registry.")
    info = svc.sku_map[sku_id]
    return {
        "id_obat": sku_id,
        "kategori": info.get("kategori"),
        "kategori_grup": info.get("kategori_grup"),
        "satuan": info.get("satuan"),
        "harga_jual": info.get("harga_jual"),
        "segmen": info.get("segmen"),
        "adi_tr": round(float(info.get("adi_tr", 0.0)), 2),
    }


SINGLE_PREDICT_EXAMPLES = {
    "1_stok_kritis": {
        "summary": "1. Stok Kritis (Cek Order Now / Monitor)",
        "description": "Simulasi pengecekan SKU menggunakan stok fisik real-time dari database backend.",
        "value": {
            "id_obat": "PRD578",
            "stok_saat_ini": 1,
            "tanggal_prediksi": "2026-11-28",
        },
    },
    "2_stok_aman": {
        "summary": "2. Stok Cukup (Sufficient)",
        "description": "Simulasi ketika stok fisik di rak apotek melebihi batas buffer P80 3 hari.",
        "value": {
            "id_obat": "PRD578",
            "stok_saat_ini": 15,
            "tanggal_prediksi": "2026-11-28",
        },
    },
    "3_dengan_riwayat_pos_live": {
        "summary": "3. Payload Lengkap dari DB POS Petrus (28 Hari Terakhir)",
        "description": "Mengirim array penjualan harian terbaru dari database transaksi agar fitur rolling terhitung live.",
        "value": {
            "id_obat": "PRD578",
            "stok_saat_ini": 2,
            "tanggal_prediksi": "2026-11-28",
            "riwayat_penjualan_harian": [
                0, 1, 0, 2, 1, 0, 0,
                1, 3, 0, 1, 0, 2, 1,
                0, 0, 1, 2, 0, 1, 1,
                0, 2, 1, 0, 1, 2, 1,
            ],
        },
    },
    "4_stok_belum_diketahui": {
        "summary": "4. Stok Null (Stok Belum Diketahui)",
        "description": "Jika backend belum memiliki angka stok fisik, API tetap mengembalikan prediksi & saran kuantitas buffer P80.",
        "value": {
            "id_obat": "PRD578",
            "stok_saat_ini": None,
            "tanggal_prediksi": "2026-11-28",
        },
    },
}


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Forecasting"],
    summary="Prediksi permintaan & status restock 1 SKU",
)
@app.post("/api/v1/predict", response_model=PredictResponse, include_in_schema=False)
def predict_single(
    req: Annotated[PredictRequest, Body(openapi_examples=SINGLE_PREDICT_EXAMPLES)],
):
    svc = _get_service()
    return svc.predict_sku(
        id_obat=req.id_obat,
        stok_saat_ini=req.stok_saat_ini,
        tanggal_prediksi=req.tanggal_prediksi,
        riwayat_penjualan_harian=req.riwayat_penjualan_harian,
    )


BATCH_PREDICT_EXAMPLES = {
    "batch_dashboard": {
        "summary": "Batch Beberapa SKU untuk Tabel Dashboard",
        "description": "Kirim daftar SKU beserta stok real-time sekaligus untuk merender tabel status restock di frontend.",
        "value": {
            "items": [
                {"id_obat": "PRD578", "stok_saat_ini": 1, "tanggal_prediksi": "2026-11-28"},
                {"id_obat": "PRD523", "stok_saat_ini": 4, "tanggal_prediksi": "2026-11-28"},
                {"id_obat": "PRD337", "stok_saat_ini": 0, "tanggal_prediksi": "2026-11-28"},
            ]
        },
    }
}


@app.post(
    "/predict/batch",
    response_model=BatchPredictResponse,
    tags=["Forecasting"],
    summary="Prediksi massal (Batch) untuk dashboard & evaluasi stok harian",
)
@app.post("/api/v1/predict/batch", response_model=BatchPredictResponse, include_in_schema=False)
def predict_batch(
    req: Annotated[BatchPredictRequest, Body(openapi_examples=BATCH_PREDICT_EXAMPLES)],
):
    svc = _get_service()
    predictions = [
        svc.predict_sku(
            id_obat=item.id_obat,
            stok_saat_ini=item.stok_saat_ini,
            tanggal_prediksi=item.tanggal_prediksi,
            riwayat_penjualan_harian=item.riwayat_penjualan_harian,
        )
        for item in req.items
    ]
    counts = dict(Counter(p["status_restock"] for p in predictions))
    return {
        "count": len(predictions),
        "summary_status": counts,
        "predictions": predictions,
    }