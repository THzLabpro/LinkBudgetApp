# Copied: 2026-11-23; original SHA256: 84e20f2d57962b1398b2e72179294a59d5821a75b3c977b2e1e68a9626daa4c1
"""ITU-R P.838-3 rain and P.840-9 cloud/fog attenuation relations."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, log10, sin

import numpy as np


P838_FREQUENCY_RANGE_GHZ = (1.0, 1000.0)
P840_FREQUENCY_RANGE_GHZ = (1.0, 200.0)


@dataclass(frozen=True)
class RainCoefficients:
    frequency_ghz: float
    k_h: float
    alpha_h: float
    k_v: float
    alpha_v: float
    k: float
    alpha: float
    elevation_deg: float
    polarization_tilt_deg: float
    source: str


@dataclass(frozen=True)
class RainAttenuation:
    status: str
    rain_rate_mm_h: float
    specific_attenuation_db_per_km: float
    path_length_m: float
    attenuation_db: float
    coefficients: RainCoefficients
    applicability: str


@dataclass(frozen=True)
class CloudSpecificCoefficient:
    frequency_ghz: float
    temperature_k: float
    epsilon_real: float
    epsilon_imag: float
    k_l_db_km_per_g_m3: float
    source: str


@dataclass(frozen=True)
class CloudAttenuation:
    status: str
    mode: str
    attenuation_db: float
    frequency_ghz: float
    temperature_k: float | None
    liquid_water_density_g_m3: float | None
    path_length_m: float | None
    integrated_liquid_water_kg_m2: float | None
    elevation_deg: float | None
    temperature_role: str
    source: str
    applicability: str


_KH = {
    "a": (-5.33980, -0.35351, -0.23789, -0.94158),
    "b": (-0.10008, 1.26970, 0.86036, 0.64552),
    "c": (1.13098, 0.45400, 0.15354, 0.16817),
    "m": -0.18961,
    "constant": 0.71147,
}
_KV = {
    "a": (-3.80595, -3.44965, -0.39902, 0.50167),
    "b": (0.56934, -0.22911, 0.73042, 1.07319),
    "c": (0.81061, 0.51059, 0.11899, 0.27195),
    "m": -0.16398,
    "constant": 0.63297,
}
_ALPHA_H = {
    "a": (-0.14318, 0.29591, 0.32177, -5.37610, 16.1721),
    "b": (1.82442, 0.77564, 0.63773, -0.96230, -3.29980),
    "c": (-0.55187, 0.19822, 0.13164, 1.47828, 3.43990),
    "m": 0.67849,
    "constant": -1.95537,
}
_ALPHA_V = {
    "a": (-0.07771, 0.56727, -0.20238, -48.2991, 48.5833),
    "b": (2.33840, 0.95545, 1.14520, 0.791669, 0.791459),
    "c": (-0.76284, 0.54039, 0.26809, 0.116226, 0.116479),
    "m": -0.053739,
    "constant": 0.83433,
}


def _p838_curve(frequency_ghz: float, constants: dict[str, tuple[float, ...] | float]) -> float:
    log_frequency = log10(frequency_ghz)
    gaussian_sum = sum(
        coefficient
        * exp(-((log_frequency - center) / width) ** 2)
        for coefficient, center, width in zip(
            constants["a"], constants["b"], constants["c"], strict=True
        )
    )
    return gaussian_sum + float(constants["m"]) * log_frequency + float(constants["constant"])


def p838_coefficients(
    frequency_ghz: float,
    elevation_deg: float,
    polarization_tilt_deg: float,
) -> RainCoefficients:
    """P.838-3 equations (2)-(5); use tilt 45 deg for circular polarization."""
    frequency = float(frequency_ghz)
    elevation = float(elevation_deg)
    tilt = float(polarization_tilt_deg)
    if not P838_FREQUENCY_RANGE_GHZ[0] <= frequency <= P838_FREQUENCY_RANGE_GHZ[1]:
        raise ValueError("P.838-3 frequency must be within 1 to 1000 GHz")
    if not 0.0 <= elevation <= 90.0 or not 0.0 <= tilt <= 180.0:
        raise ValueError("P.838 elevation and polarization tilt are outside range")
    k_h = 10.0 ** _p838_curve(frequency, _KH)
    k_v = 10.0 ** _p838_curve(frequency, _KV)
    alpha_h = _p838_curve(frequency, _ALPHA_H)
    alpha_v = _p838_curve(frequency, _ALPHA_V)
    polarization_factor = np.cos(np.radians(elevation)) ** 2 * np.cos(
        2.0 * np.radians(tilt)
    )
    k = (k_h + k_v + (k_h - k_v) * polarization_factor) / 2.0
    alpha = (
        k_h * alpha_h
        + k_v * alpha_v
        + (k_h * alpha_h - k_v * alpha_v) * polarization_factor
    ) / (2.0 * k)
    return RainCoefficients(
        frequency,
        float(k_h),
        float(alpha_h),
        float(k_v),
        float(alpha_v),
        float(k),
        float(alpha),
        elevation,
        tilt,
        "ITU-R P.838-3 equations (1)-(5), Tables 1-4",
    )


def p838_specific_attenuation(
    frequency_ghz: float,
    rain_rate_mm_h: float,
    elevation_deg: float,
    polarization_tilt_deg: float,
) -> tuple[float, RainCoefficients]:
    coefficients = p838_coefficients(
        frequency_ghz, elevation_deg, polarization_tilt_deg
    )
    rain_rate = float(rain_rate_mm_h)
    if rain_rate < 0 or not np.isfinite(rain_rate):
        raise ValueError("rain rate must be finite and non-negative")
    return (
        float(coefficients.k * rain_rate**coefficients.alpha),
        coefficients,
    )


def p838_uniform_path_attenuation(
    *,
    frequency_ghz: float,
    rain_rate_mm_h: float,
    elevation_deg: float,
    polarization_tilt_deg: float,
    path_length_m: float,
) -> RainAttenuation:
    specific, coefficients = p838_specific_attenuation(
        frequency_ghz, rain_rate_mm_h, elevation_deg, polarization_tilt_deg
    )
    path_length = float(path_length_m)
    if path_length < 0 or not np.isfinite(path_length):
        raise ValueError("path_length_m must be finite and non-negative")
    return RainAttenuation(
        "evaluated",
        float(rain_rate_mm_h),
        specific,
        path_length,
        specific * path_length / 1000.0,
        coefficients,
        (
            "uniform rain rate over the declared path only; a field result requires "
            "path-resolved rain input instead of multiplying a local value"
        ),
    )


def p840_specific_coefficient(
    frequency_ghz: float,
    liquid_water_temperature_k: float,
    *,
    engineering_extrapolation: bool = False,
) -> CloudSpecificCoefficient:
    """P.840-9 Annex 1 equations (2)-(10), with temperature in kelvin."""
    frequency = float(frequency_ghz)
    temperature = float(liquid_water_temperature_k)
    if not P840_FREQUENCY_RANGE_GHZ[0] <= frequency <= (1000 if engineering_extrapolation else P840_FREQUENCY_RANGE_GHZ[1]):
        raise ValueError("P.840-9 Rayleigh cloud/fog formula is limited to 1 to 200 GHz")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(
            "liquid-water temperature must be finite, positive, and supplied in kelvin; "
            "P.840-9 states no explicit numerical temperature range, so the caller must "
            "separately establish a physically valid liquid-water state"
        )
    theta = 300.0 / temperature - 1.0
    epsilon_0 = 77.66 + 103.3 * theta
    epsilon_1 = 0.0671 * epsilon_0
    epsilon_2 = 3.52
    f_primary = 20.20 - 146.0 * theta + 316.0 * theta**2
    f_secondary = 39.8 * f_primary
    epsilon_real = (
        (epsilon_0 - epsilon_1) / (1.0 + (frequency / f_primary) ** 2)
        + (epsilon_1 - epsilon_2) / (1.0 + (frequency / f_secondary) ** 2)
        + epsilon_2
    )
    epsilon_imag = (
        frequency
        * (epsilon_0 - epsilon_1)
        / (f_primary * (1.0 + (frequency / f_primary) ** 2))
        + frequency
        * (epsilon_1 - epsilon_2)
        / (f_secondary * (1.0 + (frequency / f_secondary) ** 2))
    )
    eta = (2.0 + epsilon_real) / epsilon_imag
    coefficient = 0.819 * frequency / (epsilon_imag * (1.0 + eta**2))
    return CloudSpecificCoefficient(
        frequency,
        temperature,
        float(epsilon_real),
        float(epsilon_imag),
        float(coefficient),
        "ITU-R P.840-9 Annex 1 equations (2)-(10)",
    )


def p840_uniform_cloud_attenuation(
    *,
    frequency_ghz: float,
    liquid_water_temperature_k: float,
    liquid_water_density_g_m3: float,
    path_length_m: float,
) -> CloudAttenuation:
    coefficient = p840_specific_coefficient(
        frequency_ghz, liquid_water_temperature_k
    )
    density = float(liquid_water_density_g_m3)
    path_length = float(path_length_m)
    if density < 0 or not np.isfinite(density):
        raise ValueError("liquid-water density must be finite and non-negative g/m3")
    if path_length < 0 or not np.isfinite(path_length):
        raise ValueError("path_length_m must be finite and non-negative")
    attenuation = coefficient.k_l_db_km_per_g_m3 * density * path_length / 1000.0
    return CloudAttenuation(
        "evaluated",
        "uniform_local_density",
        float(attenuation),
        float(frequency_ghz),
        float(liquid_water_temperature_k),
        density,
        path_length,
        None,
        None,
        "declared local liquid-water temperature",
        "ITU-R P.840-9 Annex 1 equation (1)",
        "small-droplet Rayleigh cloud/fog model; uniform local density over declared path",
    )


def p840_mass_absorption_coefficient(frequency_ghz: float) -> float:
    """P.840-9 Annex 1 equation (12), in dB/(kg/m2) or dB/mm."""
    frequency = float(frequency_ghz)
    base = p840_specific_coefficient(frequency, 273.75).k_l_db_km_per_g_m3
    a1, a2, a3 = 0.1522, 11.51, -10.4912
    f1, f2 = -23.9589, 219.2096
    sigma1, sigma2 = 3.2991e3, 2.7595e6
    adjustment = (
        a1 * exp(-((frequency - f1) ** 2) / sigma1)
        + a2 * exp(-((frequency - f2) ** 2) / sigma2)
        + a3
    )
    return float(base * adjustment)


def p840_integrated_cloud_attenuation(
    *,
    frequency_ghz: float,
    integrated_liquid_water_kg_m2: float,
    elevation_deg: float,
) -> CloudAttenuation:
    liquid_water = float(integrated_liquid_water_kg_m2)
    elevation = float(elevation_deg)
    if liquid_water < 0 or not np.isfinite(liquid_water):
        raise ValueError("integrated liquid water must be finite and non-negative kg/m2")
    if not 5.0 <= elevation <= 90.0:
        raise ValueError("P.840-9 integrated slant formula applies only from 5 to 90 degrees")
    coefficient = p840_mass_absorption_coefficient(frequency_ghz)
    attenuation = coefficient * liquid_water / sin(np.radians(elevation))
    return CloudAttenuation(
        "evaluated",
        "integrated_column",
        float(attenuation),
        float(frequency_ghz),
        273.75,
        None,
        None,
        liquid_water,
        elevation,
        "273.75 K is the equation (12) model reference, not a site temperature",
        "ITU-R P.840-9 Annex 1 equations (11)-(12)",
        "integrated liquid water from surface to top of atmosphere; elevation limited to 5 to 90 degrees",
    )


__all__ = [
    "CloudAttenuation",
    "CloudSpecificCoefficient",
    "P838_FREQUENCY_RANGE_GHZ",
    "P840_FREQUENCY_RANGE_GHZ",
    "RainAttenuation",
    "RainCoefficients",
    "p838_coefficients",
    "p838_specific_attenuation",
    "p838_uniform_path_attenuation",
    "p840_integrated_cloud_attenuation",
    "p840_mass_absorption_coefficient",
    "p840_specific_coefficient",
    "p840_uniform_cloud_attenuation",
]
