from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .models import AntennaConfig

C = 299_792_458.0


def resource_path(name: str) -> Path:
    aliases = {
        "氧气.xlsx": "oxygen.xlsx",
        "水汽.xlsx": "water_vapor.xlsx",
    }
    names = [name]
    if name in aliases:
        names.insert(0, aliases[name])
    candidates = []
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        base = Path(sys._MEIPASS)
        for candidate_name in names:
            candidates += [base / candidate_name, base / "data" / candidate_name]
    here = Path(__file__).resolve()
    for candidate_name in names:
        candidates += [
            here.parent / candidate_name,
            here.parent / "data" / candidate_name,
            here.parent.parent / candidate_name,
            Path.cwd() / candidate_name,
        ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(name)


def read_absorption_lines(filename: str) -> np.ndarray:
    raw = pd.read_excel(resource_path(filename), header=None).iloc[:, :7]
    values = raw.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return values[np.all(np.isfinite(values), axis=1), :]


def frequency_grid(start_ghz: float, stop_ghz: float, step_ghz: float) -> np.ndarray:
    if start_ghz <= 0 or stop_ghz <= 0 or step_ghz <= 0:
        raise ValueError("频率和步进必须大于 0。")
    if start_ghz > stop_ghz:
        raise ValueError("起始频率不能大于终止频率。")
    count = int(math.floor((stop_ghz - start_ghz) / step_ghz + 1e-9)) + 1
    values = start_ghz + np.arange(count, dtype=float) * step_ghz
    if values[-1] < stop_ghz - 1e-9:
        values = np.append(values, stop_ghz)
    return np.round(values, 9)


def fspl_db(freq_ghz: np.ndarray, distance_km: float) -> np.ndarray:
    wavelength_m = C / (freq_ghz * 1e9)
    return 20 * np.log10(4 * np.pi * distance_km * 1000 / wavelength_m)


def aperture_gain_dbi(freq_ghz: np.ndarray | float, diameter_m: float, efficiency_pct: float) -> np.ndarray | float:
    wavelength_m = C / (np.asarray(freq_ghz) * 1e9)
    gain_linear = max(efficiency_pct, 1e-9) / 100 * (np.pi * diameter_m / wavelength_m) ** 2
    return 10 * np.log10(gain_linear)


def rectangular_aperture_gain_dbi(freq_ghz: np.ndarray | float, width_m: float, height_m: float, efficiency_pct: float) -> np.ndarray | float:
    wavelength_m = C / (np.asarray(freq_ghz) * 1e9)
    aperture_area_m2 = max(width_m, 1e-12) * max(height_m, 1e-12)
    gain_linear = max(efficiency_pct, 1e-9) / 100 * 4 * np.pi * aperture_area_m2 / wavelength_m**2
    return 10 * np.log10(gain_linear)


def aperture_diameter_for_gain_m(freq_ghz: np.ndarray | float, target_gain_dbi: float, efficiency_pct: float) -> np.ndarray | float:
    wavelength_m = C / (np.asarray(freq_ghz) * 1e9)
    gain_linear = 10 ** (target_gain_dbi / 10)
    return wavelength_m / np.pi * np.sqrt(gain_linear / (max(efficiency_pct, 1e-9) / 100))


def phased_array_gain_dbi(antenna: AntennaConfig) -> float:
    n = max(int(round(antenna.element_count)), 1)
    eff = max(antenna.array_efficiency_pct, 1e-9) / 100
    return antenna.element_gain_dbi + 10 * math.log10(n) + 10 * math.log10(eff) - antenna.scan_loss_db


def phased_array_elements_for_gain(target_gain_dbi: float, antenna: AntennaConfig) -> int:
    eff = max(antenna.array_efficiency_pct, 1e-9) / 100
    required = 10 ** ((target_gain_dbi - antenna.element_gain_dbi + antenna.scan_loss_db - 10 * math.log10(eff)) / 10)
    return max(int(math.ceil(required)), 1)


def antenna_gain(freq_ghz: np.ndarray, antenna: AntennaConfig) -> np.ndarray:
    if antenna.kind == "cassegrain":
        return aperture_gain_dbi(freq_ghz, antenna.diameter_m, antenna.aperture_efficiency_pct)
    if antenna.kind == "horn":
        return rectangular_aperture_gain_dbi(freq_ghz, antenna.horn_width_m, antenna.horn_height_m, antenna.aperture_efficiency_pct)
    if antenna.kind == "phased_array":
        return np.full_like(freq_ghz, phased_array_gain_dbi(antenna), dtype=float)
    return np.full_like(freq_ghz, antenna.fixed_gain_dbi, dtype=float)



def antenna_hpbw_pair_deg(freq_ghz: np.ndarray | float, antenna: AntennaConfig) -> tuple[np.ndarray, np.ndarray]:
    freq = np.atleast_1d(np.asarray(freq_ghz, dtype=float))
    wavelength_m = C / (freq * 1e9)
    if antenna.kind == "cassegrain" and antenna.diameter_m > 0:
        hpbw = 70 * wavelength_m / antenna.diameter_m
        return np.asarray(hpbw, dtype=float), np.asarray(hpbw, dtype=float)
    if antenna.kind == "horn" and antenna.horn_width_m > 0 and antenna.horn_height_m > 0:
        h_plane = 67 * wavelength_m / antenna.horn_width_m
        e_plane = 56 * wavelength_m / antenna.horn_height_m
        return np.asarray(e_plane, dtype=float), np.asarray(h_plane, dtype=float)
    if antenna.kind == "phased_array" and antenna.element_count > 0 and antenna.element_spacing_lambda > 0:
        side_elements = math.sqrt(max(int(round(antenna.element_count)), 1))
        aperture_lambda = max(side_elements * antenna.element_spacing_lambda, 1e-9)
        hpbw = np.full_like(freq, 50.8 / aperture_lambda, dtype=float)
        return hpbw, hpbw
    if antenna.kind == "other":
        diameter = aperture_diameter_for_gain_m(freq, antenna.fixed_gain_dbi, antenna.aperture_efficiency_pct)
        hpbw = 70 * wavelength_m / np.asarray(diameter)
        return np.asarray(hpbw, dtype=float), np.asarray(hpbw, dtype=float)
    nan = np.full_like(freq, np.nan, dtype=float)
    return nan, nan


def antenna_hpbw_deg(freq_ghz: np.ndarray, antenna: AntennaConfig) -> np.ndarray:
    e_plane, h_plane = antenna_hpbw_pair_deg(freq_ghz, antenna)
    return np.maximum(e_plane, h_plane)


def surface_rms_loss_db(frequency_ghz, rms_m):
    """Ruze surface-efficiency loss for one antenna."""
    return 10 / np.log(10) * (4*np.pi*rms_m*frequency_ghz*1e9/C)**2


def gas_loss_db(freq_ghz, distance_km, pressure_hpa, temp_c, rh_pct):
    from .propagation_p676.atmosphere import ExponentialAtmosphere
    from .propagation_p676.background import gas_attenuation_profile, path_segments
    from .propagation_p676.link_path import gas_model, humidity_density
    density = humidity_density(temp_c, rh_pct, pressure_hpa)
    atmosphere = ExponentialAtmosphere(0., temp_c+273.15, pressure_hpa, density, 6.5, 2.)
    segment = path_segments(atmosphere, [0.], [distance_km])
    return np.array([gas_attenuation_profile(gas_model(), f, segment)[0] for f in freq_ghz])


def rain_specific_attenuation(freq_ghz, rain_rate_mm_per_h, elevation_deg, tau_deg):
    from .propagation_p676.hydrometeors import p838_specific_attenuation
    return p838_specific_attenuation(freq_ghz, rain_rate_mm_per_h, elevation_deg, tau_deg)[0]


def rain_loss_db(freq_ghz, distance_km, rain_rate_mm_per_h, elevation_deg, tau_deg):
    return np.array([distance_km * rain_specific_attenuation(f, rain_rate_mm_per_h, elevation_deg, tau_deg)
                     for f in freq_ghz])


def fog_loss_db(freq_ghz, distance_km, liquid_water_g_per_m3, temp_c):
    from .propagation_p676.link_path import _fog_coefficient
    if liquid_water_g_per_m3 == 0:
        return np.zeros_like(freq_ghz, dtype=float)
    return np.array([distance_km * liquid_water_g_per_m3 * _fog_coefficient(f, temp_c+273.15) for f in freq_ghz])
