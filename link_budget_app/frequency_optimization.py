from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from . import __version__
from .calculations import antenna_gain, fspl_db, resource_path, surface_rms_loss_db
from .propagation_p676.atmosphere import ExponentialAtmosphere
from .propagation_p676.background import gas_attenuation_profile, path_segments
from .propagation_p676.hydrometeors import p838_specific_attenuation
from .propagation_p676.link_path import _fog_coefficient, gas_model, humidity_density
from .models import AntennaConfig
from .optimization_config import OptimizationConfig, optimization_config_to_dict, polarization_tilt_deg
from .pointing import residual_pointing_loss
from .valley_detection import Valley, detect_valleys


ProgressCallback = Callable[[int, int, str], None]
CancelCallback = Callable[[], bool]

ABSORPTION_MARKERS_GHZ = (
    (118.750334, "O2 118.75 GHz"),
    (183.310087, "H2O 183.31 GHz"),
    (325.152888, "H2O 325.15 GHz"),
)


class OptimizationCancelled(RuntimeError):
    pass


@dataclass
class TypicalSurface:
    scenario_id: str
    scenario_name: str
    diameter_m: float
    pointing_error_deg: float
    frequency_ghz: np.ndarray
    distance_km: np.ndarray
    equivalent_loss_db: np.ndarray
    fspl_db: np.ndarray
    gas_loss_db: np.ndarray
    rain_loss_db: np.ndarray
    fog_loss_db: np.ndarray
    gain_per_end_dbi: np.ndarray
    pointing_loss_per_end_db: np.ndarray
    hpbw_deg: np.ndarray
    theta_to_hpbw_ratio: np.ndarray


@dataclass
class OptimizationResult:
    config: OptimizationConfig
    frequency_ghz: np.ndarray
    distance_km: np.ndarray
    diameter_m: np.ndarray
    scenario_ids: list[str]
    scenario_names: list[str]
    pointing_errors_deg: np.ndarray
    best_frequency_ghz: np.ndarray
    minimum_equivalent_loss_db: np.ndarray
    boundary_optimum_mask: np.ndarray
    coverage_count: np.ndarray
    valley_rows: list[dict]
    slice_status_rows: list[dict]
    coverage_region_rows: list[dict]
    coverage_summary_rows: list[dict]
    typical_surfaces: dict[str, TypicalSurface]
    metadata: dict
    warnings: list[str] = field(default_factory=list)


@dataclass
class _PrecomputedComponents:
    fspl: np.ndarray
    gas_gamma: np.ndarray
    rain_gamma: np.ndarray
    fog_gamma: np.ndarray
    gain_per_end: np.ndarray
    pointing_per_end: np.ndarray
    hpbw: np.ndarray
    pointing_ratio: np.ndarray
    severe_mask: np.ndarray
    model_limit_mask: np.ndarray


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(project_root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = completed.stdout.strip()
    return value or None


def _notify(progress: ProgressCallback | None, current: int, total: int, message: str) -> None:
    if progress is not None:
        progress(current, total, message)


def _check_cancel(should_cancel: CancelCallback | None) -> None:
    if should_cancel is not None and should_cancel():
        raise OptimizationCancelled("频率联合扫描已取消。")


def _nearest_index(values: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(values - float(target))))


def _precompute(config: OptimizationConfig, frequency: np.ndarray, distance: np.ndarray, diameter: np.ndarray) -> _PrecomputedComponents:
    fspl = np.column_stack([fspl_db(frequency, float(value)) for value in distance])

    scenario_count = len(config.weather_scenarios)
    gas_gamma = np.empty((scenario_count, len(frequency)), dtype=float)
    rain_gamma = np.empty_like(gas_gamma)
    fog_gamma = np.empty_like(gas_gamma)
    tau_deg = polarization_tilt_deg(config.polarization)
    for scenario_index, scenario in enumerate(config.weather_scenarios):
        pressure, temp_c = scenario.pressure_hpa, scenario.temperature_c
        temp = temp_c + 273.15
        density = humidity_density(temp_c, scenario.relative_humidity_pct, pressure)
        air = ExponentialAtmosphere(0., temp, pressure, density, 6.5, 2.)
        segment = path_segments(air, [0.], [1.])
        gas_gamma[scenario_index] = [gas_attenuation_profile(gas_model(), f, segment)[0] for f in frequency]
        rain_gamma[scenario_index] = ([p838_specific_attenuation(f, scenario.rain_rate_mm_per_h,
                                      config.path_elevation_deg, tau_deg)[0] for f in frequency]
                                      if scenario.rain_rate_mm_per_h else 0.)
        fog_gamma[scenario_index] = ([_fog_coefficient(f, temp) * scenario.fog_liquid_water_g_per_m3
                                     for f in frequency] if scenario.fog_liquid_water_g_per_m3 else 0.)

    gain_per_end = np.empty((len(diameter), len(frequency)), dtype=float)
    for diameter_index, diameter_value in enumerate(diameter):
        antenna = AntennaConfig(
            kind="cassegrain",
            diameter_m=float(diameter_value),
            aperture_efficiency_pct=float(config.aperture_efficiency_pct),
        )
        gain_per_end[diameter_index] = antenna_gain(frequency, antenna)
        if config.apply_surface_rms:
            gain_per_end[diameter_index] -= surface_rms_loss_db(frequency, config.surface_rms_m)

    error_count = len(config.pointing_errors_deg)
    pointing_per_end = np.empty((error_count, len(diameter), len(frequency)), dtype=float)
    hpbw = np.empty_like(pointing_per_end)
    pointing_ratio = np.empty_like(pointing_per_end)
    severe_mask = np.empty_like(pointing_per_end, dtype=bool)
    model_limit_mask = np.empty_like(pointing_per_end, dtype=bool)
    for error_index, error_value in enumerate(config.pointing_errors_deg):
        for diameter_index, diameter_value in enumerate(diameter):
            result = residual_pointing_loss(
                frequency,
                float(diameter_value),
                float(error_value),
                config.aperture_efficiency_pct,
            )
            pointing_per_end[error_index, diameter_index] = result.loss_per_end_db
            hpbw[error_index, diameter_index] = result.hpbw_deg
            pointing_ratio[error_index, diameter_index] = result.pointing_ratio
            severe_mask[error_index, diameter_index] = result.severe_mask
            model_limit_mask[error_index, diameter_index] = result.model_limit_mask

    return _PrecomputedComponents(
        fspl=fspl,
        gas_gamma=gas_gamma,
        rain_gamma=rain_gamma,
        fog_gamma=fog_gamma,
        gain_per_end=gain_per_end,
        pointing_per_end=pointing_per_end,
        hpbw=hpbw,
        pointing_ratio=pointing_ratio,
        severe_mask=severe_mask,
        model_limit_mask=model_limit_mask,
    )


def _equivalent_surface(
    components: _PrecomputedComponents,
    scenario_index: int,
    error_index: int,
    diameter_index: int,
    distance: np.ndarray,
) -> np.ndarray:
    atmosphere_gamma = (
        components.gas_gamma[scenario_index]
        + components.rain_gamma[scenario_index]
        + components.fog_gamma[scenario_index]
    )
    return (
        components.fspl
        + atmosphere_gamma[:, np.newaxis] * distance[np.newaxis, :]
        + 2.0 * components.pointing_per_end[error_index, diameter_index, :, np.newaxis]
        - 2.0 * components.gain_per_end[diameter_index, :, np.newaxis]
    )


def _valley_row(
    valley: Valley,
    rank: int,
    config: OptimizationConfig,
    components: _PrecomputedComponents,
    scenario_index: int,
    error_index: int,
    diameter_index: int,
    distance_index: int,
    distance_value: float,
    diameter_value: float,
    equivalent_loss_value: float,
) -> dict:
    scenario = config.weather_scenarios[scenario_index]
    frequency_index = valley.minimum_index
    gas = float(components.gas_gamma[scenario_index, frequency_index] * distance_value)
    rain = float(components.rain_gamma[scenario_index, frequency_index] * distance_value)
    fog = float(components.fog_gamma[scenario_index, frequency_index] * distance_value)
    fspl = float(components.fspl[frequency_index, distance_index])
    gain = float(components.gain_per_end[diameter_index, frequency_index])
    pointing = float(components.pointing_per_end[error_index, diameter_index, frequency_index])
    reconstructed = fspl + gas + rain + fog + 2.0 * pointing - 2.0 * gain
    fog_applied = scenario.fog_liquid_water_g_per_m3 > 0
    return {
        "scenario_id": scenario.scenario_id,
        "scenario_name": scenario.scenario_name,
        "distance_km": float(distance_value),
        "diameter_m": float(diameter_value),
        "pointing_error_deg": float(config.pointing_errors_deg[error_index]),
        "valley_rank": int(rank),
        "f_min_ghz": float(valley.f_min_ghz),
        "L_min_db": float(valley.minimum_loss_db),
        "f_left_1db_ghz": float(valley.f_left_ghz),
        "f_right_1db_ghz": float(valley.f_right_ghz),
        "width_1db_ghz": float(valley.width_ghz),
        "edge_clipped": bool(valley.edge_clipped),
        "no_interior_valley": bool(valley.no_interior_valley),
        "fspl_db": fspl,
        "gas_loss_db": gas,
        "rain_loss_db": rain,
        "fog_loss_db": fog,
        "atmospheric_loss_db": gas + rain + fog,
        "tx_gain_dbi": gain,
        "rx_gain_dbi": gain,
        "tx_pointing_loss_db": pointing,
        "rx_pointing_loss_db": pointing,
        "hpbw_deg": float(components.hpbw[error_index, diameter_index, frequency_index]),
        "theta_to_hpbw_ratio": float(components.pointing_ratio[error_index, diameter_index, frequency_index]),
        "severe_pointing_mismatch": bool(components.severe_mask[error_index, diameter_index, frequency_index]),
        "pointing_model_limit_exceeded": bool(
            components.model_limit_mask[error_index, diameter_index, frequency_index]
        ),
        "fog_model_applied": fog_applied,
        "fog_model_in_range": bool(not fog_applied or valley.f_min_ghz <= 200.0 + 1e-12),
        "fog_interval_fully_in_range": bool(not fog_applied or valley.f_right_ghz <= 200.0 + 1e-12),
        "fog_engineering_extrapolation": bool(fog_applied and valley.f_right_ghz > 200.0 + 1e-12),
        "equivalent_loss_reconstruction_error_db": float(equivalent_loss_value - reconstructed),
        "shift_from_standard_clear_ghz": None,
        "shift_from_scenario_median_ghz": None,
    }


def _add_valley_shifts(rows: list[dict]) -> None:
    grouped: dict[tuple[float, float, float, int], list[dict]] = {}
    for row in rows:
        key = (
            row["distance_km"],
            row["diameter_m"],
            row["pointing_error_deg"],
            row["valley_rank"],
        )
        grouped.setdefault(key, []).append(row)
    for members in grouped.values():
        median = float(np.median([item["f_min_ghz"] for item in members]))
        standard = next(
            (item["f_min_ghz"] for item in members if item["scenario_id"] == "standard_clear"),
            None,
        )
        for item in members:
            item["shift_from_scenario_median_ghz"] = float(item["f_min_ghz"] - median)
            item["shift_from_standard_clear_ghz"] = (
                None if standard is None else float(item["f_min_ghz"] - standard)
            )


def _merge_coverage_segments(intervals: list[dict]) -> list[dict]:
    if not intervals:
        return []
    edges = sorted({float(item["left"]) for item in intervals} | {float(item["right"]) for item in intervals})
    raw: list[dict] = []
    for left, right in zip(edges[:-1], edges[1:]):
        if right <= left:
            continue
        midpoint = (left + right) / 2.0
        scenario_ids = tuple(
            sorted(
                {
                    str(item["scenario_id"])
                    for item in intervals
                    if float(item["left"]) <= midpoint <= float(item["right"])
                }
            )
        )
        if not scenario_ids:
            continue
        if raw and raw[-1]["scenario_ids"] == scenario_ids and abs(raw[-1]["right"] - left) <= 1e-9:
            raw[-1]["right"] = right
        else:
            raw.append({"left": left, "right": right, "scenario_ids": scenario_ids})
    return raw


def _coverage_tables(
    interval_store: dict[tuple[int, int, int], list[dict]],
    config: OptimizationConfig,
    distance: np.ndarray,
    diameter: np.ndarray,
) -> tuple[list[dict], list[dict]]:
    scenario_name_by_id = {item.scenario_id: item.scenario_name for item in config.weather_scenarios}
    scenario_count = len(config.weather_scenarios)
    region_rows: list[dict] = []
    summary_rows: list[dict] = []
    for (error_index, distance_index, diameter_index), intervals in sorted(interval_store.items()):
        segments = _merge_coverage_segments(intervals)
        maximum = max((len(item["scenario_ids"]) for item in segments), default=0)
        union_width = float(sum(item["right"] - item["left"] for item in segments))
        common_width = float(
            sum(item["right"] - item["left"] for item in segments if len(item["scenario_ids"]) == scenario_count)
        )
        maximum_width = float(
            sum(item["right"] - item["left"] for item in segments if len(item["scenario_ids"]) == maximum)
        )
        summary_rows.append(
            {
                "distance_km": float(distance[distance_index]),
                "diameter_m": float(diameter[diameter_index]),
                "pointing_error_deg": float(config.pointing_errors_deg[error_index]),
                "scenario_count": int(scenario_count),
                "maximum_coverage_count": int(maximum),
                "union_width_ghz": union_width,
                "all_scenario_common_width_ghz": common_width,
                "maximum_coverage_width_ghz": maximum_width,
                "has_all_scenario_common_region": bool(common_width > 0),
            }
        )
        for item in segments:
            ids = list(item["scenario_ids"])
            count = len(ids)
            region_rows.append(
                {
                    "distance_km": float(distance[distance_index]),
                    "diameter_m": float(diameter[diameter_index]),
                    "pointing_error_deg": float(config.pointing_errors_deg[error_index]),
                    "f_left_ghz": float(item["left"]),
                    "f_right_ghz": float(item["right"]),
                    "width_ghz": float(item["right"] - item["left"]),
                    "coverage_count": int(count),
                    "scenario_ids": "|".join(ids),
                    "scenario_names": "|".join(scenario_name_by_id[value] for value in ids),
                    "is_all_scenarios": bool(count == scenario_count),
                    "is_maximum_coverage": bool(count == maximum),
                    "is_single_scenario": bool(count == 1),
                }
            )
    return region_rows, summary_rows


def _metadata(
    config: OptimizationConfig,
    frequency: np.ndarray,
    distance: np.ndarray,
    diameter: np.ndarray,
    spec_path: Path | None,
) -> dict:
    project_root = Path(__file__).resolve().parent.parent
    oxygen_path = resource_path("p676") / "p676_13_oxygen_lines.csv"
    water_path = resource_path("p676") / "p676_13_water_vapour_lines.csv"
    config_payload = json.dumps(
        optimization_config_to_dict(config), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "program_version": __version__,
        "program_git_commit": _git_commit(project_root),
        "config_sha256": hashlib.sha256(config_payload).hexdigest(),
        "source_tables": {
            "oxygen": {"file": oxygen_path.name, "sha256": _sha256(oxygen_path), "rows": 44},
            "water_vapor": {"file": water_path.name, "sha256": _sha256(water_path), "rows": 35},
        },
        "implementation_spec": (
            {"file": spec_path.name, "sha256": _sha256(spec_path)}
            if spec_path is not None and spec_path.is_file()
            else None
        ),
        "models": {
            "free_space": "ITU-R P.525-5 (11/2024), reused fspl_db",
            "gas": "ITU-R P.676-13 (08/2022), line-by-line model from propagation_p676",
            "rain": "ITU-R P.838-3 (03/2005), gamma_R=k*R^alpha from propagation_p676",
            "fog": "ITU-R P.840-9 (08/2023) Annex 1 liquid-water model; 200-350 GHz marked engineering extrapolation",
            "antenna_gain": "G=10log10[eta_ap(pi*D/lambda)^2], reused antenna_gain/aperture_gain_dbi",
            "pointing": "per end L_point=12(theta_err/HPBW)^2; HPBW reused from antenna_hpbw_deg",
            "equivalent_loss": "L_eq=FSPL+L_gas+L_rain+L_fog+L_point_tx+L_point_rx-G_tx-G_rx",
        },
        "pressure_semantics": "weather pressure_hpa is total pressure; the P.676 model uses dry pressure and water-vapour partial pressure",
        "fog_applicability": {
            "validated_range_ghz": [0.0, 200.0],
            "engineering_extrapolation_range_ghz": [200.0, float(frequency[-1])]
            if frequency[-1] > 200.0
            else None,
        },
        "grid": {
            "frequency_points": int(len(frequency)),
            "distance_points": int(len(distance)),
            "diameter_points": int(len(diameter)),
            "weather_scenarios": int(len(config.weather_scenarios)),
            "pointing_error_cases": int(len(config.pointing_errors_deg)),
            "scalar_slice_points": int(
                len(frequency)
                * len(distance)
                * len(diameter)
                * len(config.weather_scenarios)
                * len(config.pointing_errors_deg)
            ),
        },
        "excluded_from_equivalent_loss_view": [
            "FDD frequency pairing",
            "local-oscillator plan",
            "signal bandwidth",
            "PA/LNA/mixer/duplexer performance",
            "receiver sensitivity and absolute link margin",
            "annual availability",
            "antenna mass optimization",
        ],
    }


def run_frequency_optimization(
    config: OptimizationConfig,
    *,
    spec_path: Path | None = None,
    progress: ProgressCallback | None = None,
    should_cancel: CancelCallback | None = None,
) -> OptimizationResult:
    """Run the frequency, distance, aperture and weather scan.

    The function keeps only optimum maps, valley summaries and selected typical
    surfaces. It intentionally does not retain a five-dimensional loss cube.
    """
    config.validate()
    frequency = config.frequency_ghz.values()
    distance = config.distance_km.values()
    diameter = config.diameter_m.values()
    pointing_errors = np.asarray(config.pointing_errors_deg, dtype=float)
    scenario_count = len(config.weather_scenarios)
    error_count = len(pointing_errors)
    total_slices = scenario_count * error_count * len(diameter)

    _notify(progress, 0, total_slices, "预计算传播、天线与指向分量")
    _check_cancel(should_cancel)
    components = _precompute(config, frequency, distance, diameter)

    best_frequency = np.empty((scenario_count, error_count, len(distance), len(diameter)), dtype=float)
    minimum_loss = np.empty_like(best_frequency)
    boundary_mask = np.empty_like(best_frequency, dtype=bool)
    coverage_count = np.zeros((error_count, len(distance), len(diameter), len(frequency)), dtype=np.uint8)
    valley_rows: list[dict] = []
    slice_status_rows: list[dict] = []
    interval_store: dict[tuple[int, int, int], list[dict]] = {
        (error_index, distance_index, diameter_index): []
        for error_index in range(error_count)
        for distance_index in range(len(distance))
        for diameter_index in range(len(diameter))
    }
    typical_surfaces: dict[str, TypicalSurface] = {}
    representative_ids = set(config.plots.representative_scenario_ids)
    representative_diameter_index = _nearest_index(diameter, config.plots.representative_diameter_m)
    representative_error_index = _nearest_index(pointing_errors, config.plots.representative_pointing_error_deg)

    completed_slices = 0
    for scenario_index, scenario in enumerate(config.weather_scenarios):
        for error_index, error_value in enumerate(pointing_errors):
            for diameter_index, diameter_value in enumerate(diameter):
                _check_cancel(should_cancel)
                surface = _equivalent_surface(
                    components,
                    scenario_index,
                    error_index,
                    diameter_index,
                    distance,
                )
                optimum_indices = np.argmin(surface, axis=0)
                best_frequency[scenario_index, error_index, :, diameter_index] = frequency[optimum_indices]
                minimum_loss[scenario_index, error_index, :, diameter_index] = surface[
                    optimum_indices, np.arange(len(distance))
                ]
                boundary_mask[scenario_index, error_index, :, diameter_index] = (
                    (optimum_indices == 0) | (optimum_indices == len(frequency) - 1)
                )

                if (
                    scenario.scenario_id in representative_ids
                    and error_index == representative_error_index
                    and diameter_index == representative_diameter_index
                ):
                    typical_surfaces[scenario.scenario_id] = TypicalSurface(
                        scenario_id=scenario.scenario_id,
                        scenario_name=scenario.scenario_name,
                        diameter_m=float(diameter_value),
                        pointing_error_deg=float(error_value),
                        frequency_ghz=frequency.copy(),
                        distance_km=distance.copy(),
                        equivalent_loss_db=surface.copy(),
                        fspl_db=components.fspl.copy(),
                        gas_loss_db=components.gas_gamma[scenario_index, :, np.newaxis] * distance[np.newaxis, :],
                        rain_loss_db=components.rain_gamma[scenario_index, :, np.newaxis] * distance[np.newaxis, :],
                        fog_loss_db=components.fog_gamma[scenario_index, :, np.newaxis] * distance[np.newaxis, :],
                        gain_per_end_dbi=components.gain_per_end[diameter_index].copy(),
                        pointing_loss_per_end_db=components.pointing_per_end[
                            error_index, diameter_index
                        ].copy(),
                        hpbw_deg=components.hpbw[error_index, diameter_index].copy(),
                        theta_to_hpbw_ratio=components.pointing_ratio[
                            error_index, diameter_index
                        ].copy(),
                    )

                for distance_index, distance_value in enumerate(distance):
                    curve = surface[:, distance_index]
                    all_valleys = detect_valleys(
                        frequency,
                        curve,
                        delta_db=config.valley_threshold_db,
                        top_n=None,
                    )
                    selected = all_valleys[: config.top_n]
                    for rank, valley in enumerate(selected, start=1):
                        row = _valley_row(
                            valley,
                            rank,
                            config,
                            components,
                            scenario_index,
                            error_index,
                            diameter_index,
                            distance_index,
                            float(distance_value),
                            float(diameter_value),
                            float(curve[valley.minimum_index]),
                        )
                        valley_rows.append(row)
                        interval_store[(error_index, distance_index, diameter_index)].append(
                            {
                                "scenario_id": scenario.scenario_id,
                                "left": valley.f_left_ghz,
                                "right": valley.f_right_ghz,
                            }
                        )
                        left_grid = int(np.searchsorted(frequency, valley.f_left_ghz, side="left"))
                        right_grid = int(np.searchsorted(frequency, valley.f_right_ghz, side="right"))
                        coverage_count[
                            error_index, distance_index, diameter_index, left_grid:right_grid
                        ] += 1
                    global_minimum = int(optimum_indices[distance_index])
                    slice_status_rows.append(
                        {
                            "scenario_id": scenario.scenario_id,
                            "scenario_name": scenario.scenario_name,
                            "distance_km": float(distance_value),
                            "diameter_m": float(diameter_value),
                            "pointing_error_deg": float(error_value),
                            "detected_valley_count": int(len(all_valleys)),
                            "exported_valley_count": int(len(selected)),
                            "best_frequency_ghz": float(frequency[global_minimum]),
                            "minimum_equivalent_loss_db": float(curve[global_minimum]),
                            "boundary_optimum": bool(global_minimum in {0, len(frequency) - 1}),
                            "no_interior_valley": bool(all(item.no_interior_valley for item in all_valleys)),
                        }
                    )

                completed_slices += 1
                _notify(
                    progress,
                    completed_slices,
                    total_slices,
                    f"{scenario.scenario_name} / 指向 {error_value:.3f}° / 口径 {diameter_value:.3f} m",
                )

    _check_cancel(should_cancel)
    _notify(progress, total_slices, total_slices, "计算跨气象场景谷区覆盖")
    _add_valley_shifts(valley_rows)
    coverage_region_rows, coverage_summary_rows = _coverage_tables(
        interval_store,
        config,
        distance,
        diameter,
    )

    warnings: list[str] = []
    fog_scenarios = [
        item.scenario_name for item in config.weather_scenarios if item.fog_liquid_water_g_per_m3 > 0
    ]
    if fog_scenarios and frequency[-1] > 200.0:
        warnings.append(
            "P.840-9 云雾模型的正式适用范围止于 200 GHz；"
            f"场景 {', '.join(fog_scenarios)} 在 200-{frequency[-1]:g} GHz 的结果为工程外推。"
        )
    if config.apply_surface_rms:
        warnings.append(f"两端天线按 Ruze 公式计入面形 RMS {config.surface_rms_m:g} m。")
    severe_count = int(np.count_nonzero(components.severe_mask))
    model_limit_count = int(np.count_nonzero(components.model_limit_mask))
    if severe_count:
        warnings.append(f"共有 {severe_count} 个频率-口径-指向组合满足 theta_err/HPBW>0.5，已标记严重指向失配。")
    if model_limit_count:
        warnings.append(f"共有 {model_limit_count} 个频率-口径-指向组合满足 theta_err/HPBW>1，近轴指向模型可能不可靠。")
    boundary_count = int(np.count_nonzero(boundary_mask))
    if boundary_count:
        warnings.append(
            f"共有 {boundary_count}/{boundary_mask.size} 个切片的全局最佳频率位于扫描边界，已作为边界候选标记。"
        )

    metadata = _metadata(config, frequency, distance, diameter, spec_path)
    metadata["warning_count"] = len(warnings)
    metadata["result_counts"] = {
        "valley_rows": len(valley_rows),
        "slice_status_rows": len(slice_status_rows),
        "coverage_region_rows": len(coverage_region_rows),
        "coverage_summary_rows": len(coverage_summary_rows),
        "typical_surfaces": len(typical_surfaces),
        "boundary_optimum_slices": boundary_count,
    }

    return OptimizationResult(
        config=config,
        frequency_ghz=frequency,
        distance_km=distance,
        diameter_m=diameter,
        scenario_ids=[item.scenario_id for item in config.weather_scenarios],
        scenario_names=[item.scenario_name for item in config.weather_scenarios],
        pointing_errors_deg=pointing_errors,
        best_frequency_ghz=best_frequency,
        minimum_equivalent_loss_db=minimum_loss,
        boundary_optimum_mask=boundary_mask,
        coverage_count=coverage_count,
        valley_rows=valley_rows,
        slice_status_rows=slice_status_rows,
        coverage_region_rows=coverage_region_rows,
        coverage_summary_rows=coverage_summary_rows,
        typical_surfaces=typical_surfaces,
        metadata=metadata,
        warnings=warnings,
    )
