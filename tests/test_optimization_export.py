from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from link_budget_app.frequency_optimization import run_frequency_optimization
from link_budget_app.optimization_config import OptimizationConfig, OptimizationWeatherScenario, ScanAxis
from link_budget_app.optimization_exporters import export_optimization_bundle


def export_config() -> OptimizationConfig:
    config = OptimizationConfig(
        frequency_ghz=ScanAxis(100.0, 130.0, 5.0),
        distance_km=ScanAxis(1.0, 2.0, 1.0),
        diameter_m=ScanAxis(0.20, 0.30, 0.10),
        pointing_errors_deg=[0.0, 0.05],
        weather_scenarios=[
            OptimizationWeatherScenario("standard_clear", "标准晴空", 15.0, 50.0),
            OptimizationWeatherScenario("rain", "测试雨", 20.0, 90.0, rain_rate_mm_per_h=10.0),
        ],
        top_n=2,
    )
    config.plots.representative_scenario_ids = ["standard_clear"]
    config.plots.representative_diameter_m = 0.20
    config.plots.representative_pointing_error_deg = 0.0
    config.plots.component_distance_km = 1.0
    config.plots.coverage_distances_km = [1.0]
    config.plots.png_dpi = 72
    return config


class OptimizationExportTests(unittest.TestCase):
    def test_complete_bundle_is_machine_readable(self) -> None:
        result = run_frequency_optimization(export_config())
        with tempfile.TemporaryDirectory() as temp:
            bundle = export_optimization_bundle(result, base_dir=Path(temp), include_plots=True)
            required = [
                bundle.valleys_csv,
                bundle.slice_status_csv,
                bundle.optimum_grid_csv,
                bundle.coverage_regions_csv,
                bundle.coverage_summary_csv,
                bundle.parameters_csv,
                bundle.workbook_xlsx,
                bundle.preview_xlsx,
                bundle.config_json,
                bundle.metadata_json,
                bundle.surfaces_npz,
                bundle.figures_pdf,
                bundle.manifest_json,
            ]
            self.assertTrue(all(path is not None and path.is_file() and path.stat().st_size > 0 for path in required))

            with bundle.valleys_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), len(result.valley_rows))
            self.assertNotIn("f_min_ghz", rows[0])
            self.assertEqual(float(rows[0]["低谷频率 (GHz)"]), result.valley_rows[0]["f_min_ghz"])

            config_json = json.loads(bundle.config_json.read_text(encoding="utf-8"))
            metadata_json = json.loads(bundle.metadata_json.read_text(encoding="utf-8"))
            self.assertEqual(config_json["top_n"], 2)
            self.assertIn("models", metadata_json)

            with np.load(bundle.surfaces_npz, allow_pickle=False) as payload:
                self.assertEqual(payload["best_frequency_ghz"].shape, (2, 2, 2, 2))
                self.assertIn("typical_standard_clear_equivalent_loss_db", payload.files)

            workbook = load_workbook(bundle.workbook_xlsx, read_only=True, data_only=False)
            self.assertTrue(
                {"概览", "谷区汇总", "切片状态", "最佳频率网格", "覆盖区间", "覆盖统计", "参数表"}.issubset(
                    set(workbook.sheetnames)
                )
            )
            for sheet in workbook.worksheets[1:]:
                headers = next(sheet.values)
                self.assertTrue(all(any("\u4e00" <= char <= "\u9fff" for char in header) for header in headers if header), headers)
            workbook.close()

            preview = load_workbook(bundle.preview_xlsx, read_only=False, data_only=False)
            self.assertEqual(preview.sheetnames, ["概览", "代表切片谷区", "代表切片覆盖区", "参数表"])
            for sheet in preview.worksheets:
                self.assertEqual(sheet.page_setup.orientation, "landscape")
                self.assertEqual(sheet.page_setup.fitToWidth, 1)
                self.assertEqual(sheet.page_setup.fitToHeight, 1)
            self.assertLessEqual(preview["代表切片谷区"].max_column, 12)
            self.assertLessEqual(preview["代表切片覆盖区"].max_column, 10)
            preview.close()

            pngs = list(bundle.figures_dir.glob("*.png"))
            svgs = list(bundle.figures_dir.glob("*.svg"))
            self.assertEqual(len(pngs), len(svgs))
            self.assertGreaterEqual(len(pngs), 12)

            manifest = json.loads(bundle.manifest_json.read_text(encoding="utf-8"))
            manifest_files = {item["path"]: item for item in manifest["files"]}
            relative = bundle.valleys_csv.relative_to(bundle.root).as_posix()
            self.assertEqual(
                manifest_files[relative]["sha256"],
                hashlib.sha256(bundle.valleys_csv.read_bytes()).hexdigest(),
            )
            self.assertFalse(any(path.name.startswith(".") and path.name.endswith(".incomplete") for path in Path(temp).iterdir()))


if __name__ == "__main__":
    unittest.main()
