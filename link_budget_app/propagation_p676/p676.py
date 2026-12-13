# Copied: 2026-11-23; original SHA256: 0a93f3981ce2cb1678c4e9b1340e41e7e086f810bffa2d39e386b7d0cc193552
"""ITU-R P.676-13 line-by-line attenuation, dispersion, and brightness."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .atmosphere import ExponentialAtmosphere
from .raytrace import RayPath


@dataclass(frozen=True)
class SpecificGasEffects:
    oxygen_db_per_km: float
    water_db_per_km: float
    phase_dispersion_deg_per_km: float
    molecular_dispersion_group_delay_ps_per_km: float
    derivative_step_ghz: float
    derivative_order: int


@dataclass(frozen=True)
class RadiativeTransferResult:
    status: str
    receiver_endpoint: str
    boundary_brightness_k: float | None
    path_emission_k: float | None
    total_brightness_k: float | None
    boundary_detail: str
    detail: str = ""


@dataclass(frozen=True)
class PathGasEffects:
    status: str
    oxygen_loss_db: float | None
    water_loss_db: float | None
    total_loss_db: float | None
    phase_dispersion_deg: float | None
    molecular_dispersion_group_delay_ps: float | None
    brightness_at_start: RadiativeTransferResult
    brightness_at_end: RadiativeTransferResult
    detail: str = ""


@dataclass(frozen=True)
class BandDispersionEffects:
    status: str
    low_frequency_ghz: float | None
    high_frequency_ghz: float | None
    linear_phase_fit: str | None
    max_abs_phase_residual_deg: float | None
    rms_phase_residual_deg: float | None
    max_abs_phase_residual_frequency_ghz: float | None
    molecular_group_delay_min_ps: float | None
    molecular_group_delay_max_ps: float | None
    molecular_group_delay_peak_to_peak_ps: float | None
    point_count: int
    grid_step_mhz: float | None
    three_point_centre_residual_deg: float | None
    frequency_grid_ghz: np.ndarray
    phase_dispersion_deg: np.ndarray
    fitted_linear_phase_deg: np.ndarray
    phase_residual_deg: np.ndarray
    molecular_group_delay_ps: np.ndarray
    detail: str = ""


def _empty_brightness(receiver_endpoint: str, detail: str) -> RadiativeTransferResult:
    return RadiativeTransferResult(
        "not_evaluable", receiver_endpoint, None, None, None, "", detail
    )


class P676Model:
    def __init__(self, reference_dir: str | Path):
        reference_dir = Path(reference_dir)
        self.oxygen = np.genfromtxt(
            reference_dir / "p676_13_oxygen_lines.csv", delimiter=",", names=True
        )
        self.water = np.genfromtxt(
            reference_dir / "p676_13_water_vapour_lines.csv", delimiter=",", names=True
        )
        if self.oxygen.size != 44 or self.water.size != 35:
            raise ValueError("P.676-13 coefficient tables have unexpected sizes")

    def _complex_refractivity_profile(
        self,
        frequency_ghz: float,
        dry_pressure_hpa: np.ndarray,
        water_pressure_hpa: np.ndarray,
        temperature_k: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        f = float(frequency_ghz)
        p = np.asarray(dry_pressure_hpa, dtype=float).reshape(-1)
        e = np.asarray(water_pressure_hpa, dtype=float).reshape(-1)
        t = np.asarray(temperature_k, dtype=float).reshape(-1)
        if p.shape != e.shape or p.shape != t.shape:
            raise ValueError("P.676-13 pressure and temperature profiles must align")
        if not (
            1 <= f <= 1000
            and np.all(np.isfinite(p))
            and np.all(np.isfinite(e))
            and np.all(np.isfinite(t))
            and np.all(p > 0)
            and np.all(e >= 0)
            and np.all(t > 0)
        ):
            raise ValueError("P.676-13 input outside implemented physical range")

        theta = 300.0 / t
        p2 = p[:, None]
        e2 = e[:, None]
        theta2 = theta[:, None]

        ox = self.oxygen
        fi = ox["f0"][None, :]
        df0 = ox["a3"][None, :] * 1e-4 * (
            p2 * theta2 ** (0.8 - ox["a4"][None, :]) + 1.1 * e2 * theta2
        )
        df = np.sqrt(df0**2 + 2.25e-6)
        delta = (
            (ox["a5"][None, :] + ox["a6"][None, :] * theta2)
            * 1e-4
            * (p2 + e2)
            * theta2**0.8
        )
        strength = (
            ox["a1"][None, :]
            * 1e-7
            * p2
            * theta2**3
            * np.exp(ox["a2"][None, :] * (1 - theta2))
        )
        fimag = f / fi * (
            (df - delta * (fi - f)) / ((fi - f) ** 2 + df**2)
            + (df - delta * (fi + f)) / ((fi + f) ** 2 + df**2)
        )
        freal = f / fi * (
            ((fi - f) + delta * df) / ((fi - f) ** 2 + df**2)
            - ((fi + f) + delta * df) / ((fi + f) ** 2 + df**2)
        )
        d = 5.6e-4 * (p + e) * theta**0.8
        dry_imag = f * p * theta**2 * (
            6.14e-5 / (d * (1 + (f / d) ** 2))
            + 1.4e-12 * p * theta**1.5 / (1 + 1.9e-5 * f**1.5)
        )
        dry_real = -6.14e-5 * p * theta**2 * f**2 / (f**2 + d**2)
        oxygen_imag = np.sum(strength * fimag, axis=1) + dry_imag
        oxygen_real = np.sum(strength * freal, axis=1) + dry_real

        wa = self.water
        fi = wa["f0"][None, :]
        df0 = wa["b3"][None, :] * 1e-4 * (
            p2 * theta2 ** wa["b4"][None, :]
            + wa["b5"][None, :] * e2 * theta2 ** wa["b6"][None, :]
        )
        df = 0.535 * df0 + np.sqrt(
            0.217 * df0**2 + 2.1316e-12 * fi**2 / theta2
        )
        strength = (
            wa["b1"][None, :]
            * 1e-1
            * e2
            * theta2**3.5
            * np.exp(wa["b2"][None, :] * (1 - theta2))
        )
        fimag = f / fi * (
            df / ((fi - f) ** 2 + df**2) + df / ((fi + f) ** 2 + df**2)
        )
        freal = f / fi * (
            (fi - f) / ((fi - f) ** 2 + df**2)
            - (fi + f) / ((fi + f) ** 2 + df**2)
        )
        water_imag = np.sum(strength * fimag, axis=1)
        water_real = np.sum(strength * freal, axis=1)
        return oxygen_imag, water_imag, oxygen_real, water_real

    def _phase_profile(
        self,
        frequency_ghz: float,
        dry_pressure_hpa: np.ndarray,
        water_pressure_hpa: np.ndarray,
        temperature_k: np.ndarray,
    ) -> np.ndarray:
        _, _, real_oxygen, real_water = self._complex_refractivity_profile(
            frequency_ghz, dry_pressure_hpa, water_pressure_hpa, temperature_k
        )
        return -1.2008 * frequency_ghz * (real_oxygen + real_water)

    def _specific_profile(
        self,
        frequency_ghz: float,
        dry_pressure_hpa: np.ndarray,
        water_pressure_hpa: np.ndarray,
        temperature_k: np.ndarray,
        *,
        derivative_step_ghz: float | None = None,
        derivative_order: Literal[2, 4] = 4,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        f = float(frequency_ghz)
        step = float(derivative_step_ghz or max(1e-4, f * 1e-6))
        if step <= 0 or derivative_order not in {2, 4}:
            raise ValueError("positive derivative step and second/fourth order are required")
        reach = 2 * step if derivative_order == 4 else step
        if f - reach < 1 or f + reach > 1000:
            raise ValueError("group-delay derivative stencil leaves implemented frequency range")
        imag_oxygen, imag_water, real_oxygen, real_water = (
            self._complex_refractivity_profile(
                f, dry_pressure_hpa, water_pressure_hpa, temperature_k
            )
        )
        oxygen = 0.1820 * f * imag_oxygen
        water = 0.1820 * f * imag_water
        phase = -1.2008 * f * (real_oxygen + real_water)
        if derivative_order == 2:
            derivative = (
                self._phase_profile(
                    f + step, dry_pressure_hpa, water_pressure_hpa, temperature_k
                )
                - self._phase_profile(
                    f - step, dry_pressure_hpa, water_pressure_hpa, temperature_k
                )
            ) / (2 * step)
        else:
            derivative = (
                self._phase_profile(
                    f - 2 * step,
                    dry_pressure_hpa,
                    water_pressure_hpa,
                    temperature_k,
                )
                - 8
                * self._phase_profile(
                    f - step, dry_pressure_hpa, water_pressure_hpa, temperature_k
                )
                + 8
                * self._phase_profile(
                    f + step, dry_pressure_hpa, water_pressure_hpa, temperature_k
                )
                - self._phase_profile(
                    f + 2 * step,
                    dry_pressure_hpa,
                    water_pressure_hpa,
                    temperature_k,
                )
            ) / (12 * step)
        molecular_group_delay = -(1000.0 / 360.0) * derivative
        return oxygen, water, phase, molecular_group_delay, step

    def specific(
        self,
        frequency_ghz: float,
        total_pressure_hpa: float,
        water_vapour_density_g_m3: float,
        temperature_k: float,
        *,
        derivative_step_ghz: float | None = None,
        derivative_order: Literal[2, 4] = 4,
    ) -> SpecificGasEffects:
        e = water_vapour_density_g_m3 * temperature_k / 216.7
        p = total_pressure_hpa - e
        oxygen, water, phase, delay, step = self._specific_profile(
            frequency_ghz,
            np.asarray([p]),
            np.asarray([e]),
            np.asarray([temperature_k]),
            derivative_step_ghz=derivative_step_ghz,
            derivative_order=derivative_order,
        )
        return SpecificGasEffects(
            float(oxygen[0]),
            float(water[0]),
            float(phase[0]),
            float(delay[0]),
            step,
            derivative_order,
        )

    @staticmethod
    def planck_brightness_temperature(
        frequency_ghz: float, physical_temperature_k: float
    ) -> float:
        if frequency_ghz <= 0 or physical_temperature_k <= 0:
            raise ValueError("frequency and physical temperature must be positive")
        x = 0.048 * frequency_ghz / physical_temperature_k
        return float(0.048 * frequency_ghz / np.expm1(x))

    def finite_path_brightness(
        self,
        frequency_ghz: float,
        segment_loss_db: np.ndarray,
        segment_physical_temperature_k: np.ndarray,
        *,
        boundary_brightness_k: float,
        propagation: Literal["start_to_end", "end_to_start"],
    ) -> float:
        """Transport an explicit boundary brightness through finite path layers."""
        losses = np.asarray(segment_loss_db, dtype=float).reshape(-1)
        temperatures = np.asarray(
            segment_physical_temperature_k, dtype=float
        ).reshape(-1)
        if losses.shape != temperatures.shape or losses.size == 0:
            raise ValueError("aligned nonempty radiative-transfer segments are required")
        if (
            not np.isfinite(boundary_brightness_k)
            or boundary_brightness_k < 0
            or np.any(~np.isfinite(losses))
            or np.any(losses < 0)
            or np.any(~np.isfinite(temperatures))
            or np.any(temperatures <= 0)
        ):
            raise ValueError("radiative-transfer inputs must be finite and physical")
        if propagation == "start_to_end":
            order = range(losses.size)
        elif propagation == "end_to_start":
            order = range(losses.size - 1, -1, -1)
        else:
            raise ValueError("propagation must be start_to_end or end_to_start")
        brightness = float(boundary_brightness_k)
        for index in order:
            transmission = 10 ** (-losses[index] / 10.0)
            source = self.planck_brightness_temperature(
                frequency_ghz, temperatures[index]
            )
            brightness = brightness * transmission + source * (1 - transmission)
        return float(brightness)

    def _brightness_result(
        self,
        frequency_ghz: float,
        total_segment_loss_db: np.ndarray,
        physical_temperature_k: np.ndarray,
        *,
        receiver_endpoint: Literal["start", "end"],
        boundary_brightness_k: float | None,
        boundary_detail: str,
    ) -> RadiativeTransferResult:
        propagation = (
            "end_to_start" if receiver_endpoint == "start" else "start_to_end"
        )
        path_emission = self.finite_path_brightness(
            frequency_ghz,
            total_segment_loss_db,
            physical_temperature_k,
            boundary_brightness_k=0.0,
            propagation=propagation,
        )
        if boundary_brightness_k is None:
            return RadiativeTransferResult(
                "not_evaluable",
                receiver_endpoint,
                None,
                path_emission,
                None,
                boundary_detail,
                "directional scene boundary brightness is missing",
            )
        total = self.finite_path_brightness(
            frequency_ghz,
            total_segment_loss_db,
            physical_temperature_k,
            boundary_brightness_k=boundary_brightness_k,
            propagation=propagation,
        )
        return RadiativeTransferResult(
            "evaluated",
            receiver_endpoint,
            float(boundary_brightness_k),
            path_emission,
            total,
            boundary_detail,
        )

    @staticmethod
    def _path_segments(
        ray: RayPath, atmosphere: ExponentialAtmosphere
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ds_km = np.diff(ray.distance_m) / 1000.0
        midpoint_altitude = 0.5 * (ray.altitude_m[:-1] + ray.altitude_m[1:])
        states = [atmosphere.state(float(altitude)) for altitude in midpoint_altitude]
        dry_pressure = np.asarray([state["dry_pressure_hpa"] for state in states])
        water_pressure = np.asarray([state["water_pressure_hpa"] for state in states])
        temperature = np.asarray([state["temperature_k"] for state in states])
        return ds_km, dry_pressure, water_pressure, temperature

    def integrate_path(
        self,
        frequency_ghz: float,
        ray: RayPath,
        atmosphere: ExponentialAtmosphere,
        *,
        boundary_at_start_brightness_k: float | None = None,
        boundary_at_start_detail: str = "not supplied",
        boundary_at_end_brightness_k: float | None = None,
        boundary_at_end_detail: str = "not supplied",
        derivative_step_ghz: float | None = None,
        derivative_order: Literal[2, 4] = 4,
    ) -> PathGasEffects:
        if ray.status != "single_ray" or ray.distance_m.size < 2:
            detail = "single valid ray required"
            return PathGasEffects(
                "not_evaluable",
                None,
                None,
                None,
                None,
                None,
                _empty_brightness("start", detail),
                _empty_brightness("end", detail),
                detail,
            )
        ds_km, dry_pressure, water_pressure, temperature = self._path_segments(
            ray, atmosphere
        )
        oxygen, water, phase, delay, _ = self._specific_profile(
            frequency_ghz,
            dry_pressure,
            water_pressure,
            temperature,
            derivative_step_ghz=derivative_step_ghz,
            derivative_order=derivative_order,
        )
        total_segment_loss = (oxygen + water) * ds_km
        oxygen_loss = float(np.sum(oxygen * ds_km))
        water_loss = float(np.sum(water * ds_km))
        at_start = self._brightness_result(
            frequency_ghz,
            total_segment_loss,
            temperature,
            receiver_endpoint="start",
            boundary_brightness_k=boundary_at_end_brightness_k,
            boundary_detail=boundary_at_end_detail,
        )
        at_end = self._brightness_result(
            frequency_ghz,
            total_segment_loss,
            temperature,
            receiver_endpoint="end",
            boundary_brightness_k=boundary_at_start_brightness_k,
            boundary_detail=boundary_at_start_detail,
        )
        return PathGasEffects(
            "evaluated",
            oxygen_loss,
            water_loss,
            oxygen_loss + water_loss,
            float(np.sum(phase * ds_km)),
            float(np.sum(delay * ds_km)),
            at_start,
            at_end,
        )

    def integrate_band_dispersion(
        self,
        centre_frequency_ghz: float,
        bandwidth_ghz: float,
        ray: RayPath,
        atmosphere: ExponentialAtmosphere,
        *,
        max_grid_step_mhz: float = 1.0,
        derivative_step_ghz: float | None = None,
        derivative_order: Literal[2, 4] = 4,
    ) -> BandDispersionEffects:
        empty = np.array([], dtype=float)
        if bandwidth_ghz <= 0 or max_grid_step_mhz <= 0:
            raise ValueError("bandwidth and maximum grid step must be positive")
        low_frequency = centre_frequency_ghz - bandwidth_ghz / 2.0
        high_frequency = centre_frequency_ghz + bandwidth_ghz / 2.0
        if low_frequency < 1.0 or high_frequency > 1000.0:
            raise ValueError("occupied band is outside the P.676-13 implemented range")
        if ray.status != "single_ray" or ray.distance_m.size < 2:
            return BandDispersionEffects(
                "not_evaluable",
                low_frequency,
                high_frequency,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                0,
                None,
                None,
                empty,
                empty,
                empty,
                empty,
                empty,
                "single valid ray required",
            )
        intervals = int(np.ceil(bandwidth_ghz * 1000.0 / max_grid_step_mhz))
        intervals = max(2, intervals)
        if intervals % 2:
            intervals += 1
        frequencies = np.linspace(low_frequency, high_frequency, intervals + 1)
        ds_km, dry_pressure, water_pressure, temperature = self._path_segments(
            ray, atmosphere
        )
        phases = np.empty(frequencies.size)
        delays = np.empty(frequencies.size)
        for index, frequency in enumerate(frequencies):
            _, _, phase, delay, _ = self._specific_profile(
                float(frequency),
                dry_pressure,
                water_pressure,
                temperature,
                derivative_step_ghz=derivative_step_ghz,
                derivative_order=derivative_order,
            )
            phases[index] = float(np.sum(phase * ds_km))
            delays[index] = float(np.sum(delay * ds_km))
        centred_frequency = frequencies - centre_frequency_ghz
        design = np.column_stack((centred_frequency, np.ones(frequencies.size)))
        slope, intercept = np.linalg.lstsq(design, phases, rcond=None)[0]
        fitted = slope * centred_frequency + intercept
        residual = phases - fitted
        max_index = int(np.argmax(np.abs(residual)))
        centre_index = intervals // 2
        grid_step_mhz = float(np.max(np.diff(frequencies)) * 1000.0)
        return BandDispersionEffects(
            "evaluated",
            low_frequency,
            high_frequency,
            "least_squares_unwrapped_phase_vs_frequency",
            float(np.max(np.abs(residual))),
            float(np.sqrt(np.mean(residual**2))),
            float(frequencies[max_index]),
            float(np.min(delays)),
            float(np.max(delays)),
            float(np.ptp(delays)),
            int(frequencies.size),
            grid_step_mhz,
            float(phases[centre_index] - 0.5 * (phases[0] + phases[-1])),
            frequencies,
            phases,
            fitted,
            residual,
            delays,
        )
