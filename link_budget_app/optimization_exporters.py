from __future__ import annotations

import csv
import json
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.properties import PageSetupProperties

from .frequency_optimization import OptimizationResult
from .optimization_config import OptimizationConfig, optimization_config_to_dict


EXCEL_MAX_DATA_ROWS = 1_048_575


@dataclass
class OptimizationBundle:
    root: Path
    valleys_csv: Path
    slice_status_csv: Path
    optimum_grid_csv: Path
    coverage_regions_csv: Path
    coverage_summary_csv: Path
    parameters_csv: Path
    workbook_xlsx: Path
    preview_xlsx: Path
    config_json: Path
    metadata_json: Path
    surfaces_npz: Path
    figures_dir: Path | None
    figures_pdf: Path | None
    manifest_json: Path


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"不能序列化 {type(value).__name__}")


def _new_bundle_paths(base_dir: Path | None) -> tuple[Path, Path]:
    base = (base_dir or Path.cwd() / "results").resolve()
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final = base / f"frequency_optimization_{stamp}"
    suffix = 1
    while final.exists() or (base / f".{final.name}.incomplete").exists():
        final = base / f"frequency_optimization_{stamp}_{suffix:02d}"
        suffix += 1
    candidate = base / f".{final.name}.incomplete"
    candidate.mkdir(parents=False, exist_ok=False)
    return candidate, final


TABLE_LABELS = {
    'scenario_id':'天气编号', 'scenario_name':'天气场景', 'scenario_names':'天气场景', 'scenario_ids':'天气编号',
    'distance_km':'地表距离 (km)', 'diameter_m':'天线口径 (m)', 'pointing_error_deg':'单端指向误差 (°)',
    'valley_rank':'低谷序号', 'f_min_ghz':'低谷频率 (GHz)', 'L_min_db':'低谷等效损耗 (dB)',
    'f_left_1db_ghz':'低谷左端 (GHz)', 'f_right_1db_ghz':'低谷右端 (GHz)', 'width_1db_ghz':'低谷宽度 (GHz)',
    'edge_clipped':'低谷触及边界', 'no_interior_valley':'无内部低谷',
    'fspl_db':'自由空间路径损耗 (dB)', 'gas_loss_db':'气体吸收 (dB)', 'rain_loss_db':'雨衰 (dB)',
    'fog_loss_db':'雾衰 (dB)', 'atmospheric_loss_db':'大气总损耗 (dB)',
    'tx_gain_dbi':'发射天线增益 (dBi)', 'rx_gain_dbi':'接收天线增益 (dBi)',
    'tx_pointing_loss_db':'发射指向损耗 (dB)', 'rx_pointing_loss_db':'接收指向损耗 (dB)',
    'hpbw_deg':'半功率波束宽度 (°)', 'theta_to_hpbw_ratio':'指向误差与波束宽度比',
    'severe_pointing_mismatch':'指向误差过大', 'pointing_model_limit_exceeded':'超出指向模型范围',
    'fog_model_applied':'已计入雾衰', 'fog_model_in_range':'雾衰模型适用',
    'fog_interval_fully_in_range':'雾层区间均适用', 'fog_engineering_extrapolation':'雾衰工程外推',
    'equivalent_loss_reconstruction_error_db':'等效损耗复算误差 (dB)',
    'shift_from_standard_clear_ghz':'相对标准晴空频移 (GHz)', 'shift_from_scenario_median_ghz':'相对各天气中位频移 (GHz)',
    'detected_valley_count':'检出低谷数', 'exported_valley_count':'导出低谷数',
    'best_frequency_ghz':'最佳频率 (GHz)', 'minimum_equivalent_loss_db':'最小等效损耗 (dB)', 'boundary_optimum':'最佳点在边界',
    'f_left_ghz':'覆盖左端 (GHz)', 'f_right_ghz':'覆盖右端 (GHz)', 'width_ghz':'区间宽度 (GHz)',
    'coverage_count':'覆盖天气数', 'is_all_scenarios':'覆盖全部天气', 'is_maximum_coverage':'最大覆盖', 'is_single_scenario':'单天气覆盖',
    'scenario_count':'天气场景数', 'maximum_coverage_count':'最大覆盖天气数', 'union_width_ghz':'覆盖并集宽度 (GHz)',
    'all_scenario_common_width_ghz':'全场景公共区宽度 (GHz)', 'maximum_coverage_width_ghz':'最大覆盖区宽度 (GHz)',
    'has_all_scenario_common_region':'存在全场景公共区', 'parameter_name':'参数', 'code_variable':'代码变量',
    'unit':'单位', 'default_value':'默认值', 'current_value':'当前值', 'allowed_or_scan_range':'允许或扫描范围',
    'source_file':'来源', 'scannable':'可扫描', 'notes':'备注',
}

VALLEY_FIELDS = ('scenario_id', 'scenario_name', 'distance_km', 'diameter_m', 'pointing_error_deg',
                'valley_rank', 'f_min_ghz', 'L_min_db', 'f_left_1db_ghz', 'f_right_1db_ghz', 'width_1db_ghz')


def _write_csv(path: Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writerow({field: TABLE_LABELS.get(field, field) for field in fieldnames})
        for row in rows:
            writer.writerow({key: "" if value is None else value for key, value in row.items()})


def iter_optimum_grid(result: OptimizationResult) -> Iterator[dict]:
    for scenario_index, (scenario_id, scenario_name) in enumerate(
        zip(result.scenario_ids, result.scenario_names)
    ):
        for error_index, error_value in enumerate(result.pointing_errors_deg):
            for distance_index, distance_value in enumerate(result.distance_km):
                for diameter_index, diameter_value in enumerate(result.diameter_m):
                    yield {
                        "scenario_id": scenario_id,
                        "scenario_name": scenario_name,
                        "distance_km": float(distance_value),
                        "diameter_m": float(diameter_value),
                        "pointing_error_deg": float(error_value),
                        "best_frequency_ghz": float(
                            result.best_frequency_ghz[
                                scenario_index, error_index, distance_index, diameter_index
                            ]
                        ),
                        "minimum_equivalent_loss_db": float(
                            result.minimum_equivalent_loss_db[
                                scenario_index, error_index, distance_index, diameter_index
                            ]
                        ),
                        "boundary_optimum": bool(
                            result.boundary_optimum_mask[
                                scenario_index, error_index, distance_index, diameter_index
                            ]
                        ),
                    }


def parameter_rows(result: OptimizationResult) -> list[dict]:
    config = result.config
    defaults = OptimizationConfig()

    def axis_value(axis) -> str:
        return f"{axis.start:g}:{axis.step:g}:{axis.stop:g}"

    rows = [
        {
            "parameter_name": "频率",
            "code_variable": "frequency_ghz",
            "unit": "GHz",
            "default_value": axis_value(defaults.frequency_ghz),
            "current_value": axis_value(config.frequency_ghz),
            "allowed_or_scan_range": "100–350 GHz",
            "source_file": "link_budget_app/optimization_config.py",
            "scannable": True,
            "notes": "真正优化变量；等间隔数组，包含终点",
        },
        {
            "parameter_name": "距离",
            "code_variable": "distance_km",
            "unit": "km",
            "default_value": axis_value(defaults.distance_km),
            "current_value": axis_value(config.distance_km),
            "allowed_or_scan_range": ">0，方案默认不超过10 km",
            "source_file": "link_budget_app/optimization_config.py",
            "scannable": True,
            "notes": "外层扫描条件",
        },
        {
            "parameter_name": "两端相同天线口径",
            "code_variable": "diameter_m",
            "unit": "m",
            "default_value": axis_value(defaults.diameter_m),
            "current_value": axis_value(config.diameter_m),
            "allowed_or_scan_range": ">0，当前工程上限0.5 m",
            "source_file": "link_budget_app/optimization_config.py",
            "scannable": True,
            "notes": "圆口径卡塞格伦，两端同口径",
        },
        {
            "parameter_name": "孔径效率",
            "code_variable": "aperture_efficiency_pct",
            "unit": "%",
            "default_value": defaults.aperture_efficiency_pct,
            "current_value": config.aperture_efficiency_pct,
            "allowed_or_scan_range": "0-100",
            "source_file": "link_budget_app/optimization_config.py",
            "scannable": False,
            "notes": "本阶段固定常数，默认40%",
        },
        {
            "parameter_name": "面形误差RMS",
            "code_variable": "surface_rms_m",
            "unit": "m",
            "default_value": defaults.surface_rms_m,
            "current_value": config.surface_rms_m,
            "allowed_or_scan_range": ">=0或空",
            "source_file": "link_budget_app/optimization_config.py",
            "scannable": False,
            "notes": "仅保留接口，本阶段不施加Ruze效率扣减",
        },
        {
            "parameter_name": "启用面形误差扣减",
            "code_variable": "apply_surface_rms",
            "unit": "boolean",
            "default_value": defaults.apply_surface_rms,
            "current_value": config.apply_surface_rms,
            "allowed_or_scan_range": "本阶段必须为false",
            "source_file": "link_budget_app/optimization_config.py",
            "scannable": False,
            "notes": "后续接口",
        },
        {
            "parameter_name": "单端残余指向误差",
            "code_variable": "pointing_errors_deg",
            "unit": "deg",
            "default_value": ",".join(f"{v:g}" for v in defaults.pointing_errors_deg),
            "current_value": ",".join(f"{v:g}" for v in config.pointing_errors_deg),
            "allowed_or_scan_range": ">=0，离散列表",
            "source_file": "link_budget_app/optimization_config.py",
            "scannable": True,
            "notes": "总角偏差；两端采用相同误差并分别计损耗",
        },
        {
            "parameter_name": "谷区阈值",
            "code_variable": "valley_threshold_db",
            "unit": "dB",
            "default_value": defaults.valley_threshold_db,
            "current_value": config.valley_threshold_db,
            "allowed_or_scan_range": ">0",
            "source_file": "link_budget_app/optimization_config.py",
            "scannable": False,
            "notes": "连续区间满足L_eq<=L_min+delta_L",
        },
        {
            "parameter_name": "每切片输出谷区数",
            "code_variable": "top_n",
            "unit": "count",
            "default_value": defaults.top_n,
            "current_value": config.top_n,
            "allowed_or_scan_range": "正整数",
            "source_file": "link_budget_app/optimization_config.py",
            "scannable": False,
            "notes": "本轮用户确认默认3",
        },
        {
            "parameter_name": "极化",
            "code_variable": "polarization",
            "unit": "enum",
            "default_value": defaults.polarization,
            "current_value": config.polarization,
            "allowed_or_scan_range": "horizontal|vertical|circular",
            "source_file": "link_budget_app/optimization_config.py",
            "scannable": False,
            "notes": "用于P.838极化倾角，默认水平极化",
        },
        {
            "parameter_name": "路径仰角",
            "code_variable": "path_elevation_deg",
            "unit": "deg",
            "default_value": defaults.path_elevation_deg,
            "current_value": config.path_elevation_deg,
            "allowed_or_scan_range": "-90至90",
            "source_file": "link_budget_app/optimization_config.py",
            "scannable": False,
            "notes": "地面近水平默认0度",
        },
    ]
    default_by_id = {item.scenario_id: item for item in defaults.weather_scenarios}
    for scenario in config.weather_scenarios:
        default = default_by_id.get(scenario.scenario_id)
        for label, code, unit, allowed, note in [
            ("温度", "temperature_c", "degC", "工程可修改", "用于气体与雾衰"),
            ("相对湿度", "relative_humidity_pct", "%", "0-100", "用于气体吸收"),
            ("总气压", "pressure_hpa", "hPa", ">0", "P.676输入为总压，函数内部扣除水汽分压"),
            ("雨强", "rain_rate_mm_per_h", "mm/h", ">=0", "均匀覆盖全路径的确定性场景"),
            ("雾液态水含量", "fog_liquid_water_g_per_m3", "g/m^3", ">=0", "200 GHz以上为工程外推"),
        ]:
            rows.append(
                {
                    "parameter_name": f"{scenario.scenario_name}-{label}",
                    "code_variable": f"weather_scenarios[{scenario.scenario_id}].{code}",
                    "unit": unit,
                    "default_value": getattr(default, code) if default is not None else "",
                    "current_value": getattr(scenario, code),
                    "allowed_or_scan_range": allowed,
                    "source_file": "link_budget_app/data/optimization_default.json",
                    "scannable": True,
                    "notes": note,
                }
            )
    return rows


def _npz_payload(result: OptimizationResult) -> dict[str, np.ndarray]:
    payload: dict[str, np.ndarray] = {
        "frequency_ghz": result.frequency_ghz,
        "distance_km": result.distance_km,
        "diameter_m": result.diameter_m,
        "scenario_ids": np.asarray(result.scenario_ids),
        "scenario_names": np.asarray(result.scenario_names),
        "pointing_errors_deg": result.pointing_errors_deg,
        "best_frequency_ghz": result.best_frequency_ghz,
        "minimum_equivalent_loss_db": result.minimum_equivalent_loss_db,
        "boundary_optimum_mask": result.boundary_optimum_mask,
        "coverage_count": result.coverage_count,
    }
    for scenario_id, surface in result.typical_surfaces.items():
        prefix = f"typical_{scenario_id}_"
        payload[prefix + "frequency_ghz"] = surface.frequency_ghz
        payload[prefix + "distance_km"] = surface.distance_km
        payload[prefix + "equivalent_loss_db"] = surface.equivalent_loss_db
        payload[prefix + "fspl_db"] = surface.fspl_db
        payload[prefix + "gas_loss_db"] = surface.gas_loss_db
        payload[prefix + "rain_loss_db"] = surface.rain_loss_db
        payload[prefix + "fog_loss_db"] = surface.fog_loss_db
        payload[prefix + "gain_per_end_dbi"] = surface.gain_per_end_dbi
        payload[prefix + "pointing_loss_per_end_db"] = surface.pointing_loss_per_end_db
        payload[prefix + "hpbw_deg"] = surface.hpbw_deg
        payload[prefix + "theta_to_hpbw_ratio"] = surface.theta_to_hpbw_ratio
        payload[prefix + "diameter_m"] = np.asarray(surface.diameter_m)
        payload[prefix + "pointing_error_deg"] = np.asarray(surface.pointing_error_deg)
    return payload


def _header_cell(ws, value: str):
    cell = WriteOnlyCell(ws, value=value)
    cell.font = Font(name="Microsoft YaHei", bold=True, color="FFFFFF")
    cell.fill = PatternFill("solid", fgColor="1F4E78")
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    return cell


def _add_table_sheets(
    workbook: Workbook,
    base_name: str,
    rows: Iterable[dict],
    fieldnames: list[str],
) -> None:
    sheet_index = 1
    current_row_count = 0
    ws = None
    for row in rows:
        if ws is None or current_row_count >= EXCEL_MAX_DATA_ROWS:
            name = base_name if sheet_index == 1 else f"{base_name}_{sheet_index}"
            ws = workbook.create_sheet(name[:31])
            ws.freeze_panes = "A2"
            ws.append([_header_cell(ws, TABLE_LABELS.get(value, value)) for value in fieldnames])
            for column_index, field in enumerate(fieldnames, start=1):
                ws.column_dimensions[get_column_letter(column_index)].width = min(max(len(field) + 2, 12), 28)
            current_row_count = 0
            sheet_index += 1
        ws.append(["" if row.get(field) is None else row.get(field, "") for field in fieldnames])
        current_row_count += 1
    if ws is None:
        ws = workbook.create_sheet(base_name[:31])
        ws.append([_header_cell(ws, TABLE_LABELS.get(value, value)) for value in fieldnames])


def _write_workbook(result: OptimizationResult, parameters: list[dict], path: Path) -> None:
    workbook = Workbook(write_only=True)
    overview = workbook.create_sheet("概览")
    overview.column_dimensions["A"].width = 30
    overview.column_dimensions["B"].width = 100
    overview.append([_header_cell(overview, "项目"), _header_cell(overview, "内容")])
    overview_rows = [
        ("结果类型", "传播—天线等效损耗视图（不含射频链路预算）"),
        ("核心指标", "传播—天线等效损耗 L_eq，越小越好"),
        ("频率网格", f"{result.frequency_ghz[0]:g}-{result.frequency_ghz[-1]:g} GHz，共{len(result.frequency_ghz)}点"),
        ("距离网格", f"{result.distance_km[0]:g}-{result.distance_km[-1]:g} km，共{len(result.distance_km)}点"),
        ("口径网格", f"{result.diameter_m[0]:g}-{result.diameter_m[-1]:g} m，共{len(result.diameter_m)}点"),
        ("气象场景", "、".join(result.scenario_names)),
        ("残余指向误差", ", ".join(f"{value:g}°" for value in result.pointing_errors_deg)),
        ("谷区阈值", f"{result.config.valley_threshold_db:g} dB"),
        ("每切片谷区数", result.config.top_n),
        ("谷区记录数", len(result.valley_rows)),
        ("切片状态记录数", len(result.slice_status_rows)),
        ("警告", "\n".join(result.warnings) if result.warnings else "无"),
    ]
    for key, value in overview_rows:
        overview.append([key, value])

    _add_table_sheets(workbook, "谷区汇总", iter(result.valley_rows), list(result.valley_rows[0]) if result.valley_rows else list(VALLEY_FIELDS))
    _add_table_sheets(
        workbook,
        "切片状态",
        iter(result.slice_status_rows),
        list(result.slice_status_rows[0]) if result.slice_status_rows else [],
    )
    optimum_fields = [
        "scenario_id",
        "scenario_name",
        "distance_km",
        "diameter_m",
        "pointing_error_deg",
        "best_frequency_ghz",
        "minimum_equivalent_loss_db",
        "boundary_optimum",
    ]
    _add_table_sheets(workbook, "最佳频率网格", iter_optimum_grid(result), optimum_fields)
    _add_table_sheets(
        workbook,
        "覆盖区间",
        iter(result.coverage_region_rows),
        list(result.coverage_region_rows[0]) if result.coverage_region_rows else [],
    )
    _add_table_sheets(
        workbook,
        "覆盖统计",
        iter(result.coverage_summary_rows),
        list(result.coverage_summary_rows[0]) if result.coverage_summary_rows else [],
    )
    _add_table_sheets(workbook, "参数表", iter(parameters), list(parameters[0]) if parameters else [])
    workbook.save(path)


def _style_preview_sheet(ws) -> None:
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(name="Microsoft YaHei", bold=True, color="FFFFFF")
    body_font = Font(name="Microsoft YaHei", size=9)
    thin = Side(style="thin", color="D9E2E3")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 42
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = body_font
            cell.border = border
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            if isinstance(cell.value, float):
                cell.number_format = "0.000"
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    ws.sheet_view.showGridLines = False
    ws.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True, autoPageBreaks=False)
    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 1
    ws.page_margins.left = 0.2
    ws.page_margins.right = 0.2
    ws.page_margins.top = 0.35
    ws.page_margins.bottom = 0.35
    ws.page_margins.header = 0.15
    ws.page_margins.footer = 0.15
    ws.oddFooter.center.text = "第 &P 页，共 &N 页"
    ws.oddFooter.center.size = 8
    for column_index in range(1, ws.max_column + 1):
        width = max(
            len(str(ws.cell(row_index, column_index).value or ""))
            for row_index in range(1, min(ws.max_row, 100) + 1)
        )
        ws.column_dimensions[get_column_letter(column_index)].width = min(max(width + 2, 12), 36)


def _add_preview_table_sheets(
    workbook: Workbook,
    base_title: str,
    rows: list[dict],
    fields: list[str],
    *,
    max_data_rows: int,
) -> None:
    chunks = [rows[index : index + max_data_rows] for index in range(0, len(rows), max_data_rows)] or [[]]
    for index, chunk in enumerate(chunks, start=1):
        title = base_title if len(chunks) == 1 else f"{base_title}_{index}"
        ws = workbook.create_sheet(title)
        ws.append([TABLE_LABELS.get(field, field) for field in fields])
        for row in chunk:
            ws.append(["" if row.get(field) is None else row.get(field, "") for field in fields])
        _style_preview_sheet(ws)


def _write_preview_workbook(result: OptimizationResult, parameters: list[dict], path: Path) -> None:
    """Write a compact, renderable view of the same static result schema."""
    workbook = Workbook()
    overview = workbook.active
    overview.title = "概览"
    overview.append(["项目", "内容"])
    overview.append(["说明", "该文件用于快速查看和渲染；完整静态记录见 frequency_optimization_results.xlsx 与 CSV。"])
    overview.append(["核心指标", "L_eq=FSPL+气体+雨+雾+两端指向损耗-两端天线增益，越小越好。"])
    overview.append(["频率", f"{result.frequency_ghz[0]:g}-{result.frequency_ghz[-1]:g} GHz；{len(result.frequency_ghz)}点"])
    overview.append(["距离", f"{result.distance_km[0]:g}-{result.distance_km[-1]:g} km；{len(result.distance_km)}点"])
    overview.append(["口径", f"{result.diameter_m[0]:g}-{result.diameter_m[-1]:g} m；{len(result.diameter_m)}点"])
    overview.append(["天气场景", "、".join(result.scenario_names)])
    overview.append(["谷区记录", len(result.valley_rows)])
    overview.append(["警告", "\n".join(result.warnings) if result.warnings else "无"])
    _style_preview_sheet(overview)
    overview.column_dimensions["A"].width = 22
    overview.column_dimensions["B"].width = 100
    for row in range(2, overview.max_row + 1):
        overview.row_dimensions[row].height = 34 if row != overview.max_row else 75

    target_distance = float(
        result.distance_km[np.argmin(np.abs(result.distance_km - result.config.plots.component_distance_km))]
    )
    target_diameter = float(
        result.diameter_m[np.argmin(np.abs(result.diameter_m - result.config.plots.representative_diameter_m))]
    )
    target_error = float(
        result.pointing_errors_deg[
            np.argmin(np.abs(result.pointing_errors_deg - result.config.plots.representative_pointing_error_deg))
        ]
    )
    scenario_order = {scenario_id: index for index, scenario_id in enumerate(result.scenario_ids)}
    valleys = [
        row
        for row in result.valley_rows
        if abs(row["distance_km"] - target_distance) < 1e-9
        and abs(row["diameter_m"] - target_diameter) < 1e-9
        and abs(row["pointing_error_deg"] - target_error) < 1e-9
    ]
    valleys.sort(key=lambda row: (scenario_order.get(row["scenario_id"], 999), row["valley_rank"]))
    valley_fields = [
        "scenario_name",
        "distance_km",
        "diameter_m",
        "pointing_error_deg",
        "valley_rank",
        "f_min_ghz",
        "L_min_db",
        "f_left_1db_ghz",
        "f_right_1db_ghz",
        "width_1db_ghz",
        "edge_clipped",
        "fog_engineering_extrapolation",
    ] if result.valley_rows else []
    _add_preview_table_sheets(
        workbook,
        "代表切片谷区",
        valleys,
        valley_fields,
        max_data_rows=35,
    )

    requested_distances = {
        float(result.distance_km[np.argmin(np.abs(result.distance_km - value))])
        for value in result.config.plots.coverage_distances_km
    }
    coverage = [
        row
        for row in result.coverage_region_rows
        if abs(row["diameter_m"] - target_diameter) < 1e-9
        and abs(row["pointing_error_deg"] - target_error) < 1e-9
        and row["distance_km"] in requested_distances
    ]
    coverage.sort(key=lambda row: (row["distance_km"], row["f_left_ghz"]))
    coverage_fields = [
        "distance_km",
        "diameter_m",
        "pointing_error_deg",
        "f_left_ghz",
        "f_right_ghz",
        "width_ghz",
        "coverage_count",
        "scenario_names",
        "is_all_scenarios",
        "is_maximum_coverage",
    ] if result.coverage_region_rows else []
    _add_preview_table_sheets(
        workbook,
        "代表切片覆盖区",
        coverage[:1000],
        coverage_fields,
        max_data_rows=35,
    )

    parameter_fields = list(parameters[0]) if parameters else []
    _add_preview_table_sheets(
        workbook,
        "参数表",
        parameters,
        parameter_fields,
        max_data_rows=30,
    )
    workbook.save(path)


def export_optimization_bundle(
    result: OptimizationResult,
    *,
    base_dir: Path | None = None,
    include_plots: bool = True,
) -> OptimizationBundle:
    """Write one immutable, timestamped result bundle.

    The bundle is assembled in an incomplete directory and renamed only after
    every requested artifact and its manifest have been written successfully.
    """
    candidate, final = _new_bundle_paths(base_dir)
    figures_dir: Path | None = None
    figures_pdf: Path | None = None
    try:
        valleys_csv = candidate / "valleys.csv"
        slice_status_csv = candidate / "slice_status.csv"
        optimum_grid_csv = candidate / "optimum_grid.csv"
        coverage_regions_csv = candidate / "coverage_regions.csv"
        coverage_summary_csv = candidate / "coverage_summary.csv"
        parameters_csv = candidate / "parameters.csv"
        workbook_xlsx = candidate / "frequency_optimization_results.xlsx"
        preview_xlsx = candidate / "frequency_optimization_preview.xlsx"
        config_json = candidate / "config.json"
        metadata_json = candidate / "metadata.json"
        surfaces_npz = candidate / "surfaces_and_maps.npz"
        manifest_json = candidate / "manifest.json"

        valley_fields = list(result.valley_rows[0]) if result.valley_rows else list(VALLEY_FIELDS)
        status_fields = list(result.slice_status_rows[0]) if result.slice_status_rows else []
        coverage_fields = list(result.coverage_region_rows[0]) if result.coverage_region_rows else []
        coverage_summary_fields = list(result.coverage_summary_rows[0]) if result.coverage_summary_rows else []
        optimum_fields = [
            "scenario_id",
            "scenario_name",
            "distance_km",
            "diameter_m",
            "pointing_error_deg",
            "best_frequency_ghz",
            "minimum_equivalent_loss_db",
            "boundary_optimum",
        ]
        parameters = parameter_rows(result)
        parameter_fields = list(parameters[0]) if parameters else []

        _write_csv(valleys_csv, result.valley_rows, valley_fields)
        _write_csv(slice_status_csv, result.slice_status_rows, status_fields)
        _write_csv(optimum_grid_csv, iter_optimum_grid(result), optimum_fields)
        _write_csv(coverage_regions_csv, result.coverage_region_rows, coverage_fields)
        _write_csv(coverage_summary_csv, result.coverage_summary_rows, coverage_summary_fields)
        _write_csv(parameters_csv, parameters, parameter_fields)
        config_json.write_text(
            json.dumps(optimization_config_to_dict(result.config), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        metadata_payload = dict(result.metadata)
        metadata_payload["warnings"] = result.warnings
        metadata_json.write_text(
            json.dumps(metadata_payload, ensure_ascii=False, indent=2, default=_json_default),
            encoding="utf-8",
        )
        np.savez_compressed(surfaces_npz, **_npz_payload(result))
        _write_workbook(result, parameters, workbook_xlsx)
        _write_preview_workbook(result, parameters, preview_xlsx)

        if include_plots:
            from .optimization_plots import export_optimization_plots

            figures_dir = candidate / "figures"
            figures_pdf = export_optimization_plots(result, figures_dir)

        from .link_export import write_bundle_manifest
        write_bundle_manifest(candidate, final.name, result.metadata['grid']['scalar_slice_points'])
        if final.exists():
            raise FileExistsError(f"拒绝覆盖已有结果目录：{final}")
        candidate.rename(final)

        def published(path: Path | None) -> Path | None:
            return None if path is None else final / path.relative_to(candidate)

        return OptimizationBundle(
            root=final,
            valleys_csv=published(valleys_csv),
            slice_status_csv=published(slice_status_csv),
            optimum_grid_csv=published(optimum_grid_csv),
            coverage_regions_csv=published(coverage_regions_csv),
            coverage_summary_csv=published(coverage_summary_csv),
            parameters_csv=published(parameters_csv),
            workbook_xlsx=published(workbook_xlsx),
            preview_xlsx=published(preview_xlsx),
            config_json=published(config_json),
            metadata_json=published(metadata_json),
            surfaces_npz=published(surfaces_npz),
            figures_dir=published(figures_dir),
            figures_pdf=published(figures_pdf),
            manifest_json=published(manifest_json),
        )
    except Exception:
        if candidate.exists():
            shutil.rmtree(candidate)
        raise
