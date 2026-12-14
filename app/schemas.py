from datetime import date
from typing import Annotated, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

StockStatus = Literal["Order Now", "Monitor", "Sufficient", "Stok Belum Diketahui", "Data Belum Cukup"]


class PredictRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id_obat": "PRD578",
                "stok_saat_ini": 2,
                "tanggal_prediksi": "2026-11-28",
            }
        }
    )

    id_obat: str = Field(
        ...,
        description="Kode unik SKU obat yang terdaftar di Apotek Afhiat Farma (589 SKU).",
        examples=["PRD578"],
    )
    stok_saat_ini: Optional[float] = Field(
        None,
        ge=0,
        description="Stok fisik real-time dari database backend (bukan stok_lag_1 POS historis). Isi null jika stok belum diketahui.",
        examples=[2],
    )
    tanggal_prediksi: Optional[str] = Field(
        None,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Tanggal origin prediksi (H+1 dimulai pada tanggal ini), format YYYY-MM-DD. Default: hari ini.",
        examples=["2026-11-28"],
    )
    riwayat_penjualan_harian: Optional[list[Annotated[float, Field(ge=0, allow_inf_nan=False)]]] = Field(
        None,
        min_length=28,
        description="Opsional: array qty penjualan harian terbaru (minimal 28 hari terakhir, urut kronologis dari lama ke baru) dari DB transaksi backend.",
    )

    @field_validator("tanggal_prediksi")
    @classmethod
    def cek_tanggal(cls, v):
        if v is not None:
            date.fromisoformat(v)  # tanggal tidak ada -> 422
        return v


class PredictResponse(BaseModel):
    id_obat: str = Field(..., description="Kode unik SKU obat.")
    kategori: Optional[str] = Field(None, description="Kategori asli obat di apotek.")
    satuan: Optional[str] = Field(None, description="Satuan kemasan (Strip, Botol, Box, Tube, dll).")
    segmen: str = Field(
        ...,
        description="Segmen permintaan SKU: Segmen_1_Fast_Medium, Segmen_2_Intermittent_Lumpy, Segmen_3_Ultra_Sparse, atau Unknown_New_SKU.",
    )
    tanggal_prediksi: str = Field(..., description="Tanggal origin prediksi (YYYY-MM-DD).")
    stok_saat_ini: Optional[float] = Field(None, description="Stok fisik saat ini yang dikirim backend.")
    pred_h1: float = Field(..., description="Prediksi titik penjualan hari ke-1 (H+1).")
    pred_h2: float = Field(..., description="Prediksi titik penjualan hari ke-2 (H+2).")
    pred_h3: float = Field(..., description="Prediksi titik penjualan hari ke-3 (H+3).")
    pred_3d_sum: float = Field(..., description="Total prediksi titik penjualan akumulasi 3 hari (H+1 s.d. H+3).")
    demand_3d_p50: float = Field(..., description="Kuantil P50 (median) kebutuhan 3 hari — ambang batas status 'Order Now'.")
    buffer_3d_p80: float = Field(..., description="Kuantil P80 (buffer aman 80%) kebutuhan 3 hari — ambang batas status 'Monitor' & target restock.")
    demand_3d_p90: float = Field(..., description="Kuantil P90 (batas konservatif 90%) kebutuhan 3 hari.")
    rekomendasi_restock_qty: int = Field(
        ...,
        description="Jumlah unit yang disarankan untuk dipesan: ceil(buffer_3d_p80 - stok_saat_ini) jika status Order Now/Monitor, atau 0 jika Sufficient.",
    )
    status_restock: StockStatus = Field(
        ...,
        description="Keputusan restock otomatis: 'Order Now', 'Monitor', 'Sufficient', atau 'Stok Belum Diketahui'.",
    )


class BatchPredictRequest(BaseModel):
    items: list[PredictRequest] = Field(..., min_length=1, max_length=1000)


class BatchPredictResponse(BaseModel):
    count: int = Field(..., description="Total SKU yang diproses.")
    summary_status: dict[str, int] = Field(..., description="Rekap jumlah SKU per status_restock untuk ringkasan dashboard.")
    predictions: list[PredictResponse]


class ErrorResponse(BaseModel):
    detail: str