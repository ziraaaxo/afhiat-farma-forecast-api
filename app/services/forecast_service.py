import json
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor


def classify_stock_status(stock: Optional[float], p50_3d: float, p80_3d: float) -> str:
    """Klasifikasi status restock berbasis stok fisik real-time dan kuantil 3 hari."""
    if stock is None or pd.isna(stock):
        return "Stok Belum Diketahui"
    p50, p80 = round(float(p50_3d)), round(float(p80_3d))
    if p80 == 0:  # Barang hampir tidak pernah laku -> cegah false alarm 'Order Now'
        return "Monitor" if stock <= 0 else "Sufficient"
    if stock <= p50:
        return "Order Now"
    if stock <= p80:
        return "Monitor"
    return "Sufficient"


class DemandForecastService:
    """Service singleton untuk inferensi multi-horizon (H=1..3) dan kuantil (P50/P80/P90)."""

    def __init__(self, model_dir: Optional[str] = None):
        if model_dir is None:
            env_dir = os.getenv("MODEL_DIR")
            if env_dir:
                self.model_dir = Path(env_dir)
            else:
                # Resolusi otomatis relatif terhadap root repositori afhiat_farma_api
                repo_root = Path(__file__).resolve().parents[2]
                self.model_dir = repo_root / "models_prod"
        else:
            self.model_dir = Path(model_dir)

        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Folder artefak model tidak ditemukan di '{self.model_dir}'. "
                "Pastikan models_prod.zip sudah diekstrak ke root repositori."
            )

        with open(self.model_dir / "koreksi.json", "r", encoding="utf-8") as f:
            self.meta: dict[str, Any] = json.load(f)

        self.cat_features: list[str] = self.meta["cat_features"]
        self.features: list[str] = self.meta["features"]

        # Muat master SKU + riwayat 35 hari terakhir untuk 589 SKU
        reg_df = pd.read_parquet(self.model_dir / "sku_registry.parquet")
        reg_df["id_obat"] = reg_df["id_obat"].astype(str)
        self.sku_map: dict[str, dict[str, Any]] = reg_df.set_index("id_obat").to_dict(orient="index")

        # Muat 8 model CatBoost (.cbm) ke memori saat startup
        self.models: dict[str, dict[str, CatBoostRegressor]] = {}
        for seg_name in ["Segmen_1_Fast_Medium", "Segmen_2_Intermittent_Lumpy"]:
            m_files = self.meta["segments"][seg_name]["model_files"]
            self.models[seg_name] = {}
            for key, fname in m_files.items():
                cb = CatBoostRegressor()
                cb.load_model(str(self.model_dir / fname))
                self.models[seg_name][key] = cb

    def _build_feature_row(
        self,
        id_obat: str,
        sku_info: dict[str, Any],
        target_date: pd.Timestamp,
        sales_hist: list[float],
    ) -> pd.DataFrame:
        """Menyusun 1 baris DataFrame fitur persis sesuai skema training v2."""
        arr = np.asarray(sales_hist, dtype=float)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if len(arr) < 28:
            arr = np.pad(arr, (28 - len(arr), 0), constant_values=0.0)
        last_28 = arr[-28:]

        # Lag relatif terhadap hari origin t (lag_1 = t-1, dst.)
        lag_1 = float(last_28[-1])
        lag_2 = float(last_28[-2])
        lag_3 = float(last_28[-3])
        lag_7 = float(last_28[-7])
        lag_14 = float(last_28[-14])
        lag_21 = float(last_28[-21])
        lag_28 = float(last_28[-28])

        rm_7 = float(np.mean(last_28[-7:]))
        rm_14 = float(np.mean(last_28[-14:]))
        rm_28 = float(np.mean(last_28))
        rstd_28 = float(np.std(last_28, ddof=0))

        hari_jual_7 = float(np.sum(last_28[-7:] > 0))
        hari_jual_14 = float(np.sum(last_28[-14:] > 0))
        hari_jual_28 = float(np.sum(last_28 > 0))
        rata_qty_jual_28 = float(np.sum(last_28) / hari_jual_28) if hari_jual_28 > 0 else 0.0
        rm_hari_sama_4 = (lag_7 + lag_14 + lag_21 + lag_28) / 4.0

        pos_indices = np.where(arr > 0)[0]
        hari_sejak_jual = 365.0 if len(pos_indices) == 0 else float(len(arr) - pos_indices[-1])

        hari_minggu = int(target_date.weekday())
        tgl_bulan = int(target_date.day)
        bulan = int(target_date.month)

        row = {
            "id_obat": str(id_obat),
            "kategori_grup": str(sku_info["kategori_grup"]),
            "satuan": str(sku_info["satuan"]),
            "harga_jual": float(sku_info["harga_jual"]),
            "adi_tr": float(sku_info["adi_tr"]),
            "lag_1": lag_1,
            "lag_2": lag_2,
            "lag_3": lag_3,
            "lag_7": lag_7,
            "lag_14": lag_14,
            "lag_28": lag_28,
            "rm_7": rm_7,
            "rm_14": rm_14,
            "rm_28": rm_28,
            "rstd_28": rstd_28,
            "hari_jual_7": hari_jual_7,
            "hari_jual_14": hari_jual_14,
            "hari_jual_28": hari_jual_28,
            "rata_qty_jual_28": rata_qty_jual_28,
            "rm_hari_sama_4": rm_hari_sama_4,
            "hari_sejak_jual": hari_sejak_jual,
            "hari_minggu": hari_minggu,
            "akhir_pekan": 1 if hari_minggu >= 5 else 0,
            "tgl_bulan": tgl_bulan,
            "bulan": bulan,
            "minggu_tahun": int(target_date.isocalendar().week),
            "kuartal": int((bulan - 1) // 3 + 1),
            "periode_gajian": 1 if (tgl_bulan <= 5 or tgl_bulan >= 25) else 0,
        }
        return pd.DataFrame([row])[self.features]

    def _compute_restock_qty(self, stock: Optional[float], p80_3d: float, status: str) -> int:
        if round(float(p80_3d)) == 0:
            return 0
        if stock is None or pd.isna(stock):
            return int(np.ceil(p80_3d))
        if status in ("Order Now", "Monitor"):
            return max(0, int(np.ceil(float(p80_3d) - float(stock))))
        return 0

    def predict_sku(
        self,
        id_obat: str,
        stok_saat_ini: Optional[float] = None,
        tanggal_prediksi: Optional[date | datetime | str] = None,
        riwayat_penjualan_harian: Optional[list[float]] = None,
    ) -> dict[str, Any]:
        sku_id = str(id_obat).strip()
        target_dt = pd.Timestamp(tanggal_prediksi) if tanggal_prediksi else pd.Timestamp.today().normalize()

        # 1. Fallback aman jika ada SKU baru di luar 589 SKU terdaftar
        if sku_id not in self.sku_map:
            return {
                "id_obat": sku_id,
                "kategori": None,
                "satuan": None,
                "segmen": "Unknown_New_SKU",
                "tanggal_prediksi": target_dt.strftime("%Y-%m-%d"),
                "stok_saat_ini": stok_saat_ini,
                "pred_h1": 0.0,
                "pred_h2": 0.0,
                "pred_h3": 0.0,
                "pred_3d_sum": 0.0,
                "demand_3d_p50": 0.0,
                "buffer_3d_p80": 0.0,
                "demand_3d_p90": 0.0,
                "rekomendasi_restock_qty": 0,
                "status_restock": "Data Belum Cukup",
            }

        sku_info = self.sku_map[sku_id]
        segmen = sku_info["segmen"]
        seg_cfg = self.meta["segments"][segmen]

        # 2. Routing Segmen 3 (Ultra-Sparse / Dead-Stock)
        if segmen == "Segmen_3_Ultra_Sparse":
            eq = seg_cfg["empirical_quantiles"]
            q50, q80, q90 = float(eq["q50_3d"]), float(eq["q80_3d"]), float(eq["q90_3d"])
            status = classify_stock_status(stok_saat_ini, q50, q80)
            rekom_qty = self._compute_restock_qty(stok_saat_ini, q80, status)
            return {
                "id_obat": sku_id,
                "kategori": sku_info.get("kategori"),
                "satuan": sku_info.get("satuan"),
                "segmen": segmen,
                "tanggal_prediksi": target_dt.strftime("%Y-%m-%d"),
                "stok_saat_ini": stok_saat_ini,
                "pred_h1": 0.0,
                "pred_h2": 0.0,
                "pred_h3": 0.0,
                "pred_3d_sum": 0.0,
                "demand_3d_p50": round(q50, 2),
                "buffer_3d_p80": round(q80, 2),
                "demand_3d_p90": round(q90, 2),
                "rekomendasi_restock_qty": rekom_qty,
                "status_restock": status,
            }

        # 3. Routing Segmen 1 (Fast/Medium) & Segmen 2 (Intermittent/Lumpy)
        sales_hist = (
            riwayat_penjualan_harian
            if (riwayat_penjualan_harian is not None and len(riwayat_penjualan_harian) > 0)
            else list(sku_info["recent_sales_35d"])
        )
        X = self._build_feature_row(sku_id, sku_info, target_dt, sales_hist)
        cal_factor = float(seg_cfg["cal_factor"])
        deltas = seg_cfg["quantile_delta"]
        seg_models = self.models[segmen]

        p_h1 = float(np.clip(seg_models["h1"].predict(X)[0], 0.0, None)) * cal_factor
        p_h2 = float(np.clip(seg_models["h2"].predict(X)[0], 0.0, None)) * cal_factor
        p_h3 = float(np.clip(seg_models["h3"].predict(X)[0], 0.0, None)) * cal_factor
        p_3d = p_h1 + p_h2 + p_h3

        q_raw = np.clip(seg_models["quantile_3d"].predict(X)[0], 0.0, None)
        q50 = float(np.clip(q_raw[0] + deltas["q50_3d"], 0.0, None))
        q80 = float(np.clip(q_raw[1] + deltas["q80_3d"], 0.0, None))
        q90 = float(np.clip(q_raw[2] + deltas["q90_3d"], 0.0, None))

        # Pastikan urutan kuantil tetap monotonik (P50 <= P80 <= P90)
        q80 = max(q50, q80)
        q90 = max(q80, q90)

        status = classify_stock_status(stok_saat_ini, q50, q80)
        rekom_qty = self._compute_restock_qty(stok_saat_ini, q80, status)

        return {
            "id_obat": sku_id,
            "kategori": sku_info.get("kategori"),
            "satuan": sku_info.get("satuan"),
            "segmen": segmen,
            "tanggal_prediksi": target_dt.strftime("%Y-%m-%d"),
            "stok_saat_ini": stok_saat_ini,
            "pred_h1": round(p_h1, 2),
            "pred_h2": round(p_h2, 2),
            "pred_h3": round(p_h3, 2),
            "pred_3d_sum": round(p_3d, 2),
            "demand_3d_p50": round(q50, 2),
            "buffer_3d_p80": round(q80, 2),
            "demand_3d_p90": round(q90, 2),
            "rekomendasi_restock_qty": rekom_qty,
            "status_restock": status,
        }