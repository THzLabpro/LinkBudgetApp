from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from .calculations import frequency_grid, resource_path


Polarization = Literal["horizontal", "vertical", "circular"]


@dataclass
class ScanAxis:
    start: float
    stop: float
    step: float

    def values(self) -> np.ndarray:
        return frequency_grid(self.start, self.stop, self.step)


@dataclass
class OptimizationWeatherScenario:
    scenario_id: str
    scenario_name: str
    temperature_c: float
    relative_humidity_pct: float
    pressure_hpa: float = 1013.25
    rain_rate_mm_per_h: float = 0.0
    fog_liquid_water_g_per_m3: float = 0.0


def default_optimization_scenarios() -> list[OptimizationWeatherScenario]:
    return [
        OptimizationWeatherScenario("cold_dry", "低温干燥", -20.0, 20.0),
        OptimizationWeatherScenario("standard_clear", "标准晴空", 15.0, 50.0),
        OptimizationWeatherScenario("hot_humid", "高温高湿", 35.0, 90.0),
        OptimizationWeatherScenario("light_rain", "小雨", 20.0, 90.0, rain_rate_mm_per_h=2.0),
        OptimizationWeatherScenario("medium_rain", "中雨", 20.0, 95.0, rain_rate_mm_per_h=10.0),
        OptimizationWeatherScenario("heavy_rain", "大雨", 20.0, 100.0, rain_rate_mm_per_h=25.0),
        OptimizationWeatherScenario("medium_fog", "中等雾", 10.0, 100.0, fog_liquid_water_g_per_m3=0.05),
        OptimizationWeatherScenario("dense_fog", "浓雾", 5.0, 100.0, fog_liquid_water_g_per_m3=0.50),
    ]


@dataclass
class OptimizationPlotConfig:
    representative_scenario_ids: list[str] = field(
        default_factory=lambda: ["standard_clear", "heavy_rain", "dense_fog"]
    )
    representative_diameter_m: float = 0.30
    representative_pointing_error_deg: float = 0.05
    component_distance_km: float = 5.0
    coverage_distances_km: list[float] = field(default_factory=lambda: [1.0, 5.0, 10.0])
    mark_absorption_peaks: bool = True
    mark_fog_boundary_ghz: bool = True
    png_dpi: int = 180


@dataclass
class OptimizationConfig:
    schema_version: int = 1
    frequency_ghz: ScanAxis = field(default_factory=lambda: ScanAxis(100.0, 350.0, 0.1))
    distance_km: ScanAxis = field(default_factory=lambda: ScanAxis(0.1, 10.0, 0.1))
    diameter_m: ScanAxis = field(default_factory=lambda: ScanAxis(0.10, 0.50, 0.01))
    aperture_efficiency_pct: float = 40.0
    surface_rms_m: float | None = None
    apply_surface_rms: bool = False
    pointing_errors_deg: list[float] = field(default_factory=lambda: [0.05, 0.10])
    valley_threshold_db: float = 1.0
    top_n: int = 3
    polarization: Polarization = "horizontal"
    path_elevation_deg: float = 0.0
    weather_scenarios: list[OptimizationWeatherScenario] = field(default_factory=default_optimization_scenarios)
    plots: OptimizationPlotConfig = field(default_factory=OptimizationPlotConfig)

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"不支持的优化配置版本：{self.schema_version}")
        _validate_axis(self.frequency_ghz, "频率")
        _validate_axis(self.distance_km, "距离")
        _validate_axis(self.diameter_m, "天线口径")
        if self.frequency_ghz.start < 100 or self.frequency_ghz.stop > 350:
            raise ValueError("默认水平网格频率范围必须位于 100-350 GHz。")
        if self.distance_km.start < 0.1 or self.distance_km.stop > 10.0:
            raise ValueError("默认水平网格距离范围必须位于 0.1-10 km。")
        if self.diameter_m.start < 0.10 or self.diameter_m.stop > 0.50:
            raise ValueError("默认水平网格两端相同口径范围必须位于 0.10-0.50 m。")
        if self.aperture_efficiency_pct <= 0 or self.aperture_efficiency_pct > 100:
            raise ValueError("孔径效率必须位于 0-100% 之间。")
        if self.apply_surface_rms and self.surface_rms_m is None:
            raise ValueError("启用面形误差扣减时须填写面形 RMS。")
        if self.surface_rms_m is not None and self.surface_rms_m < 0:
            raise ValueError("面形误差 RMS 不能小于 0。")
        if not self.pointing_errors_deg or any(value < 0 for value in self.pointing_errors_deg):
            raise ValueError("残余指向误差列表不能为空，且不能包含负值。")
        if self.valley_threshold_db <= 0:
            raise ValueError("谷区阈值必须大于 0 dB。")
        if self.top_n <= 0:
            raise ValueError("top_n 必须为正整数。")
        if self.polarization not in {"horizontal", "vertical", "circular"}:
            raise ValueError("极化方式必须为 horizontal、vertical 或 circular。")
        if not -90 <= self.path_elevation_deg <= 90:
            raise ValueError("路径仰角必须位于 -90° 到 90° 之间。")
        if not self.weather_scenarios:
            raise ValueError("至少需要一个气象场景。")
        ids = [item.scenario_id for item in self.weather_scenarios]
        names = [item.scenario_name for item in self.weather_scenarios]
        if len(ids) != len(set(ids)) or len(names) != len(set(names)):
            raise ValueError("气象场景的 ID 和名称必须唯一。")
        for item in self.weather_scenarios:
            if not item.scenario_id.strip() or not item.scenario_name.strip():
                raise ValueError("气象场景的 ID 和名称不能为空。")
            if not 0 <= item.relative_humidity_pct <= 100:
                raise ValueError(f"{item.scenario_name} 的相对湿度必须位于 0-100%。")
            if item.pressure_hpa <= 0:
                raise ValueError(f"{item.scenario_name} 的总气压必须大于 0 hPa。")
            if item.rain_rate_mm_per_h < 0 or item.fog_liquid_water_g_per_m3 < 0:
                raise ValueError(f"{item.scenario_name} 的雨强和雾液态水含量不能为负。")
        scenario_ids = set(ids)
        missing = set(self.plots.representative_scenario_ids) - scenario_ids
        if missing:
            raise ValueError(f"代表性绘图场景不存在：{', '.join(sorted(missing))}")
        if self.plots.png_dpi < 72:
            raise ValueError("PNG 分辨率不得低于 72 dpi。")


def _validate_axis(axis: ScanAxis, label: str) -> None:
    if axis.start <= 0 or axis.stop <= 0 or axis.step <= 0:
        raise ValueError(f"{label}起点、终点和步进必须大于 0。")
    if axis.start > axis.stop:
        raise ValueError(f"{label}起点不能大于终点。")


def polarization_tilt_deg(polarization: Polarization) -> float:
    return {"horizontal": 0.0, "vertical": 90.0, "circular": 45.0}[polarization]


def optimization_config_to_dict(config: OptimizationConfig) -> dict:
    return asdict(config)


def optimization_config_from_dict(data: dict) -> OptimizationConfig:
    payload = dict(data)
    payload["frequency_ghz"] = ScanAxis(**payload.get("frequency_ghz", asdict(ScanAxis(100.0, 350.0, 0.1))))
    payload["distance_km"] = ScanAxis(**payload.get("distance_km", asdict(ScanAxis(0.1, 10.0, 0.1))))
    payload["diameter_m"] = ScanAxis(**payload.get("diameter_m", asdict(ScanAxis(0.10, 0.50, 0.01))))
    payload["weather_scenarios"] = [
        OptimizationWeatherScenario(**item)
        for item in payload.get("weather_scenarios", [asdict(item) for item in default_optimization_scenarios()])
    ]
    payload["plots"] = OptimizationPlotConfig(**payload.get("plots", {}))
    config = OptimizationConfig(**payload)
    config.validate()
    return config


def load_optimization_config(path: Path | None = None) -> OptimizationConfig:
    target = path or resource_path("optimization_default.json")
    data = json.loads(target.read_text(encoding="utf-8"))
    return optimization_config_from_dict(data)
