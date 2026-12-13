# Copied: 2026-11-23; original SHA256: 96dbffb76cfc9ef53f45b9199d93955abf8d92988199535673d5aab1f647f13a
"""Single-root boundary-value ray solver for a spherical, layered atmosphere."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, degrees, radians, sin, sqrt
from typing import Callable

import numpy as np
from scipy.integrate import cumulative_trapezoid, quad
from scipy.optimize import brentq


@dataclass(frozen=True)
class RayPath:
    status: str
    apparent_elevation_deg: float | None
    path_length_m: float | None
    central_angle_rad: float
    bending_deg: float | None
    distance_m: np.ndarray
    altitude_m: np.ndarray
    theta_rad: np.ndarray
    integration_error: float | None
    detail: str = ""


def solve_layered_ray(
    central_angle_rad: float,
    ground_altitude_m: float,
    air_altitude_m: float,
    refractive_index: Callable[[float], float],
    *,
    earth_radius_m: float = 6_371_000.0,
    rtol: float = 1e-10,
    samples: int = 1201,
) -> RayPath:
    if not (air_altitude_m > ground_altitude_m):
        raise ValueError("solver requires an ascending monotonic path")
    if not (0 < central_angle_rad < 0.2):
        raise ValueError("central angle is outside terrestrial range")
    r1 = earth_radius_m + ground_altitude_m
    r2 = earth_radius_m + air_altitude_m
    n1 = refractive_index(ground_altitude_m)
    radial_span = r2 - r1

    def integrals(alpha_rad: float) -> tuple[float, float, float]:
        invariant = n1 * r1 * cos(alpha_rad)

        def denominator(radius: float) -> float:
            n = refractive_index(radius - earth_radius_m)
            nr = n * radius
            value = (nr - invariant) * (nr + invariant)
            if value <= 0:
                raise ValueError("ray encountered a turning point or ducting condition")
            return sqrt(value)

        def radius_at(fraction: float) -> float:
            return r1 + radial_span * fraction**2

        def radial_jacobian(fraction: float) -> float:
            return 2.0 * radial_span * fraction

        theta, theta_error = quad(
            lambda fraction: radial_jacobian(fraction)
            * invariant
            / (radius_at(fraction) * denominator(radius_at(fraction))),
            0.0,
            1.0,
            epsabs=1e-12,
            epsrel=rtol,
            limit=400,
        )
        length, length_error = quad(
            lambda fraction: radial_jacobian(fraction)
            * refractive_index(radius_at(fraction) - earth_radius_m)
            * radius_at(fraction)
            / denominator(radius_at(fraction)),
            0.0,
            1.0,
            epsabs=1e-5,
            epsrel=rtol,
            limit=400,
        )
        return theta, length, max(theta_error, length_error / earth_radius_m)

    def residual(alpha: float) -> float:
        return integrals(alpha)[0] - central_angle_rad

    # This solver supports strictly ascending monotonic rays. Launch angles
    # below 0.01 degree are outside this baseline solver's numerical range.
    lower = radians(0.01)
    upper = radians(89.0)
    try:
        low_value = residual(lower)
        high_value = residual(upper)
    except ValueError as exc:
        return RayPath(
            "no_solution", None, None, central_angle_rad, None,
            np.array([]), np.array([]), np.array([]), None, str(exc),
        )
    if low_value < 0 or high_value > 0:
        return RayPath(
            "no_solution", None, None, central_angle_rad, None,
            np.array([]), np.array([]), np.array([]), None,
            "no monotonic ascending root in the search interval",
        )
    alpha = brentq(residual, lower, upper, xtol=1e-14, rtol=rtol, maxiter=200)
    theta_total, path_length, error = integrals(alpha)
    invariant = n1 * r1 * cos(alpha)
    radii = np.linspace(r1, r2, samples)
    n_values = np.array([refractive_index(radius - earth_radius_m) for radius in radii])
    nr = n_values * radii
    roots = np.sqrt((nr - invariant) * (nr + invariant))
    dtheta_dr = invariant / (radii * roots)
    ds_dr = n_values * radii / roots
    theta = np.concatenate(([0.0], cumulative_trapezoid(dtheta_dr, radii)))
    distance = np.concatenate(([0.0], cumulative_trapezoid(ds_dr, radii)))
    theta *= central_angle_rad / theta[-1]
    distance *= path_length / distance[-1]
    end_elevation = np.arccos(invariant / (n_values[-1] * radii[-1]))
    bending = degrees(end_elevation - alpha)
    return RayPath(
        "single_ray",
        degrees(alpha),
        path_length,
        theta_total,
        bending,
        distance,
        radii - earth_radius_m,
        theta,
        error,
    )
