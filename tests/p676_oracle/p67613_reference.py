# Copied: 2026-11-23; original SHA256: 68232746d8fdde916140ac8bd64b99415c0bfd8019333d1b474d8a905102a118
"""Independent high-precision transcription of P.676-13 Annex 1.

This oracle uses only the official extracted Tables 1 and 2 plus mpmath. It
does not import or call linkcalc.p676 and is intentionally structured
differently from the vectorized production implementation.
"""

from __future__ import annotations

import csv
from pathlib import Path

import mpmath as mp


def _table(path: Path) -> list[dict[str, mp.mpf]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        return [
            {key: mp.mpf(value) for key, value in row.items()}
            for row in csv.DictReader(file)
        ]


def _complex_refractivity(
    frequency_ghz: mp.mpf,
    dry_pressure_hpa: mp.mpf,
    water_pressure_hpa: mp.mpf,
    temperature_k: mp.mpf,
    oxygen_lines: list[dict[str, mp.mpf]],
    water_lines: list[dict[str, mp.mpf]],
) -> tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
    f = frequency_ghz
    p = dry_pressure_hpa
    e = water_pressure_hpa
    theta = mp.mpf(300) / temperature_k
    oxygen_imag = mp.mpf(0)
    oxygen_real = mp.mpf(0)
    for line in oxygen_lines:
        fi = line["f0"]
        width0 = line["a3"] * mp.mpf("1e-4") * (
            p * theta ** (mp.mpf("0.8") - line["a4"])
            + mp.mpf("1.1") * e * theta
        )
        width = mp.sqrt(width0**2 + mp.mpf("2.25e-6"))
        delta = (
            (line["a5"] + line["a6"] * theta)
            * mp.mpf("1e-4")
            * (p + e)
            * theta ** mp.mpf("0.8")
        )
        strength = (
            line["a1"]
            * mp.mpf("1e-7")
            * p
            * theta**3
            * mp.exp(line["a2"] * (1 - theta))
        )
        imag_shape = f / fi * (
            (width - delta * (fi - f)) / ((fi - f) ** 2 + width**2)
            + (width - delta * (fi + f)) / ((fi + f) ** 2 + width**2)
        )
        real_shape = f / fi * (
            ((fi - f) + delta * width) / ((fi - f) ** 2 + width**2)
            - ((fi + f) + delta * width) / ((fi + f) ** 2 + width**2)
        )
        oxygen_imag += strength * imag_shape
        oxygen_real += strength * real_shape
    continuum_width = mp.mpf("5.6e-4") * (p + e) * theta ** mp.mpf("0.8")
    oxygen_imag += f * p * theta**2 * (
        mp.mpf("6.14e-5")
        / (continuum_width * (1 + (f / continuum_width) ** 2))
        + mp.mpf("1.4e-12")
        * p
        * theta ** mp.mpf("1.5")
        / (1 + mp.mpf("1.9e-5") * f ** mp.mpf("1.5"))
    )
    oxygen_real += (
        -mp.mpf("6.14e-5") * p * theta**2 * f**2
        / (f**2 + continuum_width**2)
    )

    water_imag = mp.mpf(0)
    water_real = mp.mpf(0)
    for line in water_lines:
        fi = line["f0"]
        width0 = line["b3"] * mp.mpf("1e-4") * (
            p * theta ** line["b4"]
            + line["b5"] * e * theta ** line["b6"]
        )
        width = mp.mpf("0.535") * width0 + mp.sqrt(
            mp.mpf("0.217") * width0**2
            + mp.mpf("2.1316e-12") * fi**2 / theta
        )
        strength = (
            line["b1"]
            * mp.mpf("0.1")
            * e
            * theta ** mp.mpf("3.5")
            * mp.exp(line["b2"] * (1 - theta))
        )
        water_imag += strength * f / fi * (
            width / ((fi - f) ** 2 + width**2)
            + width / ((fi + f) ** 2 + width**2)
        )
        water_real += strength * f / fi * (
            (fi - f) / ((fi - f) ** 2 + width**2)
            - (fi + f) / ((fi + f) ** 2 + width**2)
        )
    return oxygen_imag, water_imag, oxygen_real, water_real


def specific(
    reference_dir: str | Path,
    frequency_ghz: float,
    total_pressure_hpa: float,
    water_vapour_density_g_m3: float,
    temperature_k: float,
) -> dict[str, float]:
    mp.mp.dps = 60
    reference_dir = Path(reference_dir)
    oxygen_lines = _table(reference_dir / "p676_13_oxygen_lines.csv")
    water_lines = _table(reference_dir / "p676_13_water_vapour_lines.csv")
    f = mp.mpf(str(frequency_ghz))
    total_pressure = mp.mpf(str(total_pressure_hpa))
    density = mp.mpf(str(water_vapour_density_g_m3))
    temperature = mp.mpf(str(temperature_k))
    water_pressure = density * temperature / mp.mpf("216.7")
    dry_pressure = total_pressure - water_pressure

    def phase(frequency: mp.mpf) -> mp.mpf:
        _, _, oxygen_real, water_real = _complex_refractivity(
            frequency,
            dry_pressure,
            water_pressure,
            temperature,
            oxygen_lines,
            water_lines,
        )
        return -mp.mpf("1.2008") * frequency * (oxygen_real + water_real)

    oxygen_imag, water_imag, _, _ = _complex_refractivity(
        f,
        dry_pressure,
        water_pressure,
        temperature,
        oxygen_lines,
        water_lines,
    )
    phase_value = phase(f)
    derivative = mp.diff(phase, f)
    return {
        "oxygen_db_per_km": float(mp.mpf("0.1820") * f * oxygen_imag),
        "water_db_per_km": float(mp.mpf("0.1820") * f * water_imag),
        "phase_dispersion_deg_per_km": float(phase_value),
        "molecular_dispersion_group_delay_ps_per_km": float(
            -(mp.mpf(1000) / 360) * derivative
        ),
    }
