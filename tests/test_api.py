from fastapi.testclient import TestClient
from app.main import app


def test_health_and_all_segments():
    with TestClient(app) as client:
        # 1. Cek health endpoint & jumlah 589 SKU
        res_health = client.get("/health")
        assert res_health.status_code == 200
        body_health = res_health.json()
        assert body_health["status"] == "ok"
        assert body_health["total_registered_skus"] == 589

        # 2. Ambil 1 contoh SKU dari tiap segmen langsung dari registry
        from app.main import forecast_service

        seg_samples = {}
        for sku_id, info in forecast_service.sku_map.items():
            seg = info["segmen"]
            if seg not in seg_samples:
                seg_samples[seg] = sku_id
            if len(seg_samples) == 3:
                break

        # 3. Uji Segmen 1 (Fast/Medium) dengan stok 0
        s1_id = seg_samples["Segmen_1_Fast_Medium"]
        r1 = client.post("/predict", json={"id_obat": s1_id, "stok_saat_ini": 0, "tanggal_prediksi": "2026-11-28"})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["segmen"] == "Segmen_1_Fast_Medium"
        assert d1["demand_3d_p50"] <= d1["buffer_3d_p80"] <= d1["demand_3d_p90"]
        assert d1["status_restock"] in ("Order Now", "Monitor")

        # 4. Uji Segmen 3 (Ultra-Sparse) -> cegah false alarm Order Now
        s3_id = seg_samples["Segmen_3_Ultra_Sparse"]
        r3_stok1 = client.post("/predict", json={"id_obat": s3_id, "stok_saat_ini": 1, "tanggal_prediksi": "2026-11-28"})
        assert r3_stok1.status_code == 200
        assert r3_stok1.json()["status_restock"] == "Sufficient"

        r3_stok0 = client.post("/predict", json={"id_obat": s3_id, "stok_saat_ini": 0, "tanggal_prediksi": "2026-11-28"})
        assert r3_stok0.status_code == 200
        assert r3_stok0.json()["status_restock"] == "Monitor"

        # 5. Uji input riwayat_penjualan_harian (integrasi live POS backend)
        r_live = client.post(
            "/predict",
            json={
                "id_obat": s1_id,
                "stok_saat_ini": 2,
                "tanggal_prediksi": "2026-12-01",
                "riwayat_penjualan_harian": [1, 2, 0, 3, 2, 1, 4] * 4,
            },
        )
        assert r_live.status_code == 200
        assert r_live.json()["pred_3d_sum"] >= 0

        # 6. Uji Batch Predict (gabungan 3 segmen + 1 SKU baru)
        r_batch = client.post(
            "/predict/batch",
            json={
                "items": [
                    {"id_obat": seg_samples["Segmen_1_Fast_Medium"], "stok_saat_ini": 1},
                    {"id_obat": seg_samples["Segmen_2_Intermittent_Lumpy"], "stok_saat_ini": 2},
                    {"id_obat": seg_samples["Segmen_3_Ultra_Sparse"], "stok_saat_ini": 0},
                    {"id_obat": "PRD999", "stok_saat_ini": 5},
                ]
            },
        )
        assert r_batch.status_code == 200
        assert r_batch.json()["count"] == 4

def test_input_tidak_valid_dan_sku_baru():
    with TestClient(app) as client:
        base = {"id_obat": "PRD578", "stok_saat_ini": 1, "tanggal_prediksi": "2026-11-28"}

        def post(**ubah):
            return client.post("/predict", json={**base, **ubah})

        assert post(tanggal_prediksi="2026-13-45").status_code == 422
        assert post(riwayat_penjualan_harian=[3]).status_code == 422
        assert post(riwayat_penjualan_harian=[-1] * 28).status_code == 422
        assert post(id_obat="PRD999").json()["status_restock"] == "Data Belum Cukup"