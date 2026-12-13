from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import zipfile
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def inspect_csv(path: Path, numeric_fields: list[str]) -> dict:
    count = 0
    nonfinite = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = sorted(set(numeric_fields) - set(fields))
        if missing:
            raise AssertionError(f"{path.name} 缺少字段：{missing}")
        for row in reader:
            count += 1
            for field in numeric_fields:
                value = row.get(field, "")
                if value != "" and not math.isfinite(float(value)):
                    nonfinite += 1
    if nonfinite:
        raise AssertionError(f"{path.name} 含 {nonfinite} 个非有限数值")
    return {"rows": count, "columns": len(fields), "fields": fields}


def _stream_token_counts(handle, tokens: list[bytes]) -> dict[str, int]:
    longest = max(map(len, tokens))
    counts = {token.decode("ascii"): 0 for token in tokens}
    carry = b""
    while True:
        chunk = handle.read(1024 * 1024)
        if not chunk:
            break
        data = carry + chunk
        safe_length = max(0, len(data) - longest + 1)
        for token in tokens:
            start = 0
            while True:
                position = data.find(token, start)
                if position < 0 or position >= safe_length:
                    break
                counts[token.decode("ascii")] += 1
                start = position + len(token)
        carry = data[safe_length:]
    for token in tokens:
        counts[token.decode("ascii")] += carry.count(token)
    return counts


def inspect_xlsx(path: Path, expected_rows: dict[str, int]) -> dict:
    with zipfile.ZipFile(path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise AssertionError(f"XLSX CRC失败：{bad_member}")
        sheet_xml = sorted(
            (
                name
                for name in archive.namelist()
                if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
            ),
            key=lambda name: int(Path(name).stem.replace("sheet", "")),
        )
        xml_stats = []
        for name in sheet_xml:
            with archive.open(name) as handle:
                counts = _stream_token_counts(handle, [b"<row ", b"<f>", b"<f ", b' t="e"'])
            xml_stats.append({"xml": name, **counts})

    workbook = load_workbook(path, read_only=True, data_only=False)
    try:
        if len(workbook.worksheets) != len(xml_stats):
            raise AssertionError("工作表名称与XML数量不一致")
        sheets = {}
        for worksheet, stats in zip(workbook.worksheets, xml_stats):
            row_count = int(stats["<row "])
            if worksheet.title in expected_rows and row_count != expected_rows[worksheet.title]:
                raise AssertionError(
                    f"{worksheet.title} 行数 {row_count}，预期 {expected_rows[worksheet.title]}"
                )
            if stats["<f>"] or stats["<f "] or stats[' t="e"']:
                raise AssertionError(f"{worksheet.title} 含公式或错误单元格：{stats}")
            sheets[worksheet.title] = {
                "rows": row_count,
                "max_row": worksheet.max_row,
                "max_column": worksheet.max_column,
                "formula_cells": int(stats["<f>"] + stats["<f "]),
                "error_cells": int(stats[' t="e"']),
            }
        return {"crc_ok": True, "sheets": sheets}
    finally:
        workbook.close()


def verify_bundle(bundle: Path) -> dict:
    bundle = bundle.resolve()
    metadata = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    manifest_errors = []
    for item in manifest["files"]:
        path = bundle / item["path"]
        if not path.is_file():
            manifest_errors.append(f"missing:{item['path']}")
            continue
        if path.stat().st_size != item["bytes"]:
            manifest_errors.append(f"size:{item['path']}")
        if sha256(path) != item["sha256"]:
            manifest_errors.append(f"sha256:{item['path']}")
    if manifest_errors:
        raise AssertionError(f"manifest校验失败：{manifest_errors[:10]}")

    csv_stats = {
        "valleys": inspect_csv(
            bundle / "valleys.csv",
            [
                "distance_km",
                "diameter_m",
                "pointing_error_deg",
                "f_min_ghz",
                "L_min_db",
                "f_left_1db_ghz",
                "f_right_1db_ghz",
                "width_1db_ghz",
                "hpbw_deg",
                "theta_to_hpbw_ratio",
            ],
        ),
        "slice_status": inspect_csv(
            bundle / "slice_status.csv",
            ["distance_km", "diameter_m", "pointing_error_deg", "best_frequency_ghz", "minimum_equivalent_loss_db"],
        ),
        "optimum_grid": inspect_csv(
            bundle / "optimum_grid.csv",
            ["distance_km", "diameter_m", "pointing_error_deg", "best_frequency_ghz", "minimum_equivalent_loss_db"],
        ),
        "coverage_regions": inspect_csv(
            bundle / "coverage_regions.csv",
            ["distance_km", "diameter_m", "pointing_error_deg", "f_left_ghz", "f_right_ghz", "width_ghz", "coverage_count"],
        ),
        "coverage_summary": inspect_csv(
            bundle / "coverage_summary.csv",
            [
                "distance_km",
                "diameter_m",
                "pointing_error_deg",
                "maximum_coverage_count",
                "union_width_ghz",
                "all_scenario_common_width_ghz",
            ],
        ),
        "parameters": inspect_csv(bundle / "parameters.csv", []),
    }
    expected_counts = metadata["result_counts"]
    mappings = {
        "valleys": "valley_rows",
        "slice_status": "slice_status_rows",
        "coverage_regions": "coverage_region_rows",
        "coverage_summary": "coverage_summary_rows",
    }
    for csv_name, metadata_name in mappings.items():
        if csv_stats[csv_name]["rows"] != expected_counts[metadata_name]:
            raise AssertionError(f"{csv_name} CSV行数与metadata不一致")
    if csv_stats["optimum_grid"]["rows"] != expected_counts["slice_status_rows"]:
        raise AssertionError("optimum_grid CSV行数与切片数不一致")

    expected_workbook_rows = {
        "谷区汇总": csv_stats["valleys"]["rows"] + 1,
        "切片状态": csv_stats["slice_status"]["rows"] + 1,
        "最佳频率网格": csv_stats["optimum_grid"]["rows"] + 1,
        "覆盖区间": csv_stats["coverage_regions"]["rows"] + 1,
        "覆盖统计": csv_stats["coverage_summary"]["rows"] + 1,
        "参数表": csv_stats["parameters"]["rows"] + 1,
    }
    xlsx_stats = inspect_xlsx(bundle / "frequency_optimization_results.xlsx", expected_workbook_rows)
    preview_stats = inspect_xlsx(bundle / "frequency_optimization_preview.xlsx", {})

    with np.load(bundle / "surfaces_and_maps.npz", allow_pickle=False) as arrays:
        expected_shape = (
            metadata["grid"]["weather_scenarios"],
            metadata["grid"]["pointing_error_cases"],
            metadata["grid"]["distance_points"],
            metadata["grid"]["diameter_points"],
        )
        if arrays["best_frequency_ghz"].shape != expected_shape:
            raise AssertionError("best_frequency_ghz NPZ维度错误")
        if arrays["minimum_equivalent_loss_db"].shape != expected_shape:
            raise AssertionError("minimum_equivalent_loss_db NPZ维度错误")
        coverage_shape = expected_shape[1:] + (metadata["grid"]["frequency_points"],)
        if arrays["coverage_count"].shape != coverage_shape:
            raise AssertionError("coverage_count NPZ维度错误")
        for name in arrays.files:
            value = arrays[name]
            if np.issubdtype(value.dtype, np.number) and not np.all(np.isfinite(value)):
                raise AssertionError(f"NPZ数组{name}含非有限值")
        if int(arrays["coverage_count"].max()) > metadata["grid"]["weather_scenarios"]:
            raise AssertionError("跨场景覆盖数超过场景总数")
        npz_stats = {
            "array_count": len(arrays.files),
            "best_frequency_shape": list(arrays["best_frequency_ghz"].shape),
            "coverage_count_shape": list(arrays["coverage_count"].shape),
            "maximum_coverage_count": int(arrays["coverage_count"].max()),
        }

    figures = bundle / "figures"
    figure_stats = {
        "png": len(list(figures.glob("*.png"))),
        "svg": len(list(figures.glob("*.svg"))),
        "pdf": len(list(figures.glob("*.pdf"))),
    }
    if figure_stats != {"png": 44, "svg": 44, "pdf": 1}:
        raise AssertionError(f"图件数量错误：{figure_stats}")

    return {
        "bundle": str(bundle),
        "manifest_entries_verified": len(manifest["files"]),
        "csv": csv_stats,
        "xlsx": xlsx_stats,
        "preview_xlsx": preview_stats,
        "npz": npz_stats,
        "figures": figure_stats,
        "status": "PASS",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    report = verify_bundle(args.bundle)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(output, encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
