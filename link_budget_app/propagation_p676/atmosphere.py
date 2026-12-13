# Copied: 2026-11-23; original SHA256: cee3e12f41f8fd573e180a605fbe141da77a0474bfa9ff3115323e7e272de655
"""One-dimensional atmosphere and ITU-R P.453/P.834 relations."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp


G0 = 9.80665
R_DRY = 287.05


def p453_refractivity(total_pressure_hpa: float, water_pressure_hpa: float, temperature_k: float) -> float:
    if temperature_k <= 0 or total_pressure_hpa <= 0:
        raise ValueError("temperature and pressure must be positive")
    if not 0 <= water_pressure_hpa < total_pressure_hpa:
        raise ValueError("water vapour pressure must be within total pressure")
    return (
        77.6 * total_pressure_hpa / temperature_k
        - 5.6 * water_pressure_hpa / temperature_k
        + 3.75e5 * water_pressure_hpa / temperature_k**2
    )


@dataclass(frozen=True)
class ExponentialAtmosphere:
    reference_altitude_m: float
    temperature_k: float
    total_pressure_hpa: float
    water_vapour_density_g_m3: float
    temperature_lapse_k_per_km: float
    water_scale_height_km: float

    def state(self, altitude_m: float) -> dict[str, float]:
        delta_m = altitude_m - self.reference_altitude_m
        lapse_k_m = self.temperature_lapse_k_per_km / 1000.0
        temperature = self.temperature_k - lapse_k_m * delta_m
        if temperature <= 150:
            raise ValueError("temperature profile left the supported physical range")
        if abs(lapse_k_m) < 1e-12:
            pressure = self.total_pressure_hpa * exp(-G0 * delta_m / (R_DRY * self.temperature_k))
        else:
            pressure = self.total_pressure_hpa * (
                temperature / self.temperature_k
            ) ** (G0 / (R_DRY * lapse_k_m))
        rho = self.water_vapour_density_g_m3 * exp(
            -delta_m / (1000.0 * self.water_scale_height_km)
        )
        water_pressure = rho * temperature / 216.7
        refractivity = p453_refractivity(pressure, water_pressure, temperature)
        return {
            "temperature_k": temperature,
            "total_pressure_hpa": pressure,
            "water_vapour_density_g_m3": rho,
            "water_pressure_hpa": water_pressure,
            "dry_pressure_hpa": pressure - water_pressure,
            "refractivity_n_units": refractivity,
            "refractive_index": 1.0 + refractivity * 1e-6,
        }

    def refractive_index(self, altitude_m: float) -> float:
        return self.state(altitude_m)["refractive_index"]
