"""Receiver look-direction transfer through a spherical atmosphere."""
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from math import cos, exp, radians, sqrt

import numpy as np
from scipy.optimize import brentq

ATMOSPHERE_TOP_M = 100_000.0
EARTH_RADIUS_M = 6_371_000.0
COSMIC_TEMPERATURE_K = 2.73


@dataclass(frozen=True)
class ExtendedAtmosphere:
    """Continue the user profile isothermally above its tropospheric range."""
    base: object

    @cached_property
    def transition_m(self):
        a = self.base
        if a.temperature_lapse_k_per_km <= 0:
            return max(11_000.0, a.reference_altitude_m)
        cool_limit = a.reference_altitude_m + 1000 * (a.temperature_k - 180) / a.temperature_lapse_k_per_km
        return max(a.reference_altitude_m, min(11_000.0, cool_limit))

    @cached_property
    def upper(self):
        a = self.base
        at_transition = a.state(self.transition_m)
        return replace(a, reference_altitude_m=self.transition_m,
                       temperature_k=at_transition['temperature_k'],
                       total_pressure_hpa=at_transition['total_pressure_hpa'],
                       water_vapour_density_g_m3=at_transition['water_vapour_density_g_m3'],
                       temperature_lapse_k_per_km=0.0)

    def state(self, altitude_m):
        if altitude_m <= self.transition_m:
            return self.base.state(altitude_m)
        return self.upper.state(altitude_m)

    def refractive_index(self, altitude_m):
        return self.state(altitude_m)['refractive_index']


def full_profile(base):
    """Only legacy exponential inputs need an artificial upper continuation."""
    from .atmosphere import ExponentialAtmosphere
    return ExtendedAtmosphere(base) if isinstance(base, ExponentialAtmosphere) else base


@dataclass(frozen=True)
class RadiativePath:
    boundary: str
    length_km: np.ndarray
    dry_pressure_hpa: np.ndarray
    water_pressure_hpa: np.ndarray
    temperature_k: np.ndarray
    altitude_m: np.ndarray


def path_segments(atmosphere, altitudes_m, lengths_km, boundary=''):
    states = [atmosphere.state(float(height)) for height in altitudes_m]
    return RadiativePath(boundary, np.asarray(lengths_km),
                         *(np.array([state[key] for state in states]) for key in
                           ('dry_pressure_hpa', 'water_pressure_hpa', 'temperature_k')),
                         np.asarray(altitudes_m))


def receiver_look_elevation(ray, atmosphere, at_start):
    angle = ray.apparent_elevation_deg
    if at_start:
        return angle
    if ray.bending_deg is not None:
        return -angle - ray.bending_deg
    return -angle


def _radial_leg(nr, invariant, start, end):
    if start == end:
        return np.empty(0), np.empty(0)
    lo, hi = sorted((start, end))
    # Square-root coordinate resolves the integrable singularity at a tangent ray.
    u_edges = np.linspace(0, sqrt(hi - lo), max(96, int((hi - lo) / 160)) + 1)
    u = (u_edges[1:] + u_edges[:-1]) / 2
    alt = lo + u**2
    optical_radius = np.array([nr(float(h)) for h in alt])
    difference = optical_radius - invariant
    # Recover the small radial change when the optical radii round to equality.
    rounded = (difference <= 0) & (u**2 < 0.001)
    if np.any(rounded):
        nr_low = nr(lo)
        offset = nr_low - invariant
        if abs(offset) <= 4 * np.spacing(nr_low):
            gradient = (nr(lo + 0.01) - nr_low) / 0.01
            difference[rounded] = u[rounded]**2 * gradient
    square = difference * (optical_radius + invariant)
    if np.any(square <= 0):
        raise ValueError('视线经过折射转折点或波导，当前背景模型无法求解。')
    lengths = 2 * u * np.diff(u_edges) * optical_radius / np.sqrt(square) / 1000
    return (alt, lengths) if end > start else (alt[::-1], lengths[::-1])


@lru_cache(maxsize=192)
def background_path(base, receiver_height_m, look_elevation_deg, ground_height_m=0.0, layer_edges=()):
    """Trace outwards from the receiver. The result is independent of frequency."""
    if not ground_height_m <= receiver_height_m <= ATMOSPHERE_TOP_M:
        raise ValueError('接收海拔须在地面和大气顶之间。')
    atmosphere = full_profile(base)

    def nr(h):
        return (EARTH_RADIUS_M + h) * atmosphere.refractive_index(h)

    tangent = receiver_height_m
    invariant = nr(receiver_height_m) * cos(radians(look_elevation_deg))
    if look_elevation_deg < 0 and invariant <= nr(ground_height_m):
        legs = [(receiver_height_m, ground_height_m)]
        boundary = 'ground'
    else:
        if look_elevation_deg < 0:
            tangent = brentq(lambda h: nr(h) - invariant, ground_height_m, receiver_height_m, xtol=1e-9)
        legs = [(receiver_height_m, tangent), (tangent, ATMOSPHERE_TOP_M)]
        boundary = 'sky'
    segments = []
    for a, b in legs:
        edges = sorted({h for h in layer_edges if min(a, b) < h < max(a, b)}, reverse=a > b)
        bounds = (a, *edges, b)
        segments.extend(_radial_leg(nr, invariant, start, end) for start, end in zip(bounds, bounds[1:]))
    heights = np.concatenate([part[0] for part in segments])
    lengths = np.concatenate([part[1] for part in segments])
    return path_segments(atmosphere, heights, lengths, boundary)


def gas_attenuation_profile(model, frequency_ghz, path):
    oxygen, water, *_ = model._complex_refractivity_profile(
        frequency_ghz, path.dry_pressure_hpa, path.water_pressure_hpa, path.temperature_k)
    return 0.1820 * frequency_ghz * (oxygen + water) * path.length_km


def background_brightness(model, frequency_ghz, path, ground_brightness_k=None, weather_loss_db=0.):
    boundary = (ground_brightness_k if path.boundary == 'ground' else
                model.planck_brightness_temperature(frequency_ghz, COSMIC_TEMPERATURE_K))
    if boundary is None:
        return None
    if not len(path.length_km):
        return boundary
    losses = gas_attenuation_profile(model, frequency_ghz, path) + weather_loss_db
    # Radiance emitted by each segment is attenuated by the layers closer to the receiver.
    tau = np.log(10.0) * np.maximum(losses, 0) / 10
    before = np.concatenate(([0.0], np.cumsum(tau[:-1])))
    hv_over_k = 0.048 * frequency_ghz
    sources = hv_over_k / np.expm1(hv_over_k / path.temperature_k)
    return float(boundary * exp(-float(tau.sum())) + np.sum(sources * -np.expm1(-tau) * np.exp(-before)))
