"""Frequency-independent ray geometry and frequency-dependent atmospheric losses."""
from dataclasses import dataclass
from functools import lru_cache
from math import acos, asin, cos, degrees, isfinite, radians, sin, sqrt

import numpy as np
from scipy.optimize import brentq

from ..calculations import resource_path
from .background import (EARTH_RADIUS_M, full_profile, background_brightness,
                         background_path, gas_attenuation_profile, path_segments,
                         receiver_look_elevation)
from .hydrometeors import p838_specific_attenuation, p840_specific_coefficient
from .p676 import P676Model
from .raytrace import solve_layered_ray
from .rf import C, fspl_db

_GAUSS_POINTS, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(96)


def central_angle_sphere(
    lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float
) -> float:
    lat1, lat2 = radians(lat1_deg), radians(lat2_deg)
    dlat = lat2 - lat1
    dlon = radians(lon2_deg - lon1_deg)
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * asin(min(1.0, sqrt(a)))


@lru_cache(maxsize=1)
def gas_model():
    return P676Model(resource_path('p676'))


def humidity_density(temp_c, relative_humidity_pct, pressure_hpa):
    saturation = 6.1121 * np.exp((18.678 - temp_c / 234.5) * temp_c / (temp_c + 257.14))
    enhancement = 1 + 1e-4 * (7.2 + pressure_hpa * (0.032 + 5.9e-6 * temp_c**2))
    return 216.7 * relative_humidity_pct / 100 * enhancement * saturation / (temp_c + 273.15)


@dataclass(frozen=True)
class Geometry:
    distance_m: float
    surface_distance_m: float
    look_deg: tuple[float, float]
    altitudes_m: np.ndarray
    lengths_km: np.ndarray
    minimum_altitude_m: float


class ObstructedPath(ValueError):
    def __init__(self):
        super().__init__('不通视（地球遮挡）')


def _alternate_ray(atmosphere, lo, hi, angle, minimum_altitude):
    """Integrate both legs of a turning ray above the clearance surface."""
    def nr(height):
        return (EARTH_RADIUS_M + height) * atmosphere.refractive_index(height)

    def leg(invariant, a, b):
        if a == b:
            return 0., np.empty(0), np.empty(0)
        low, high = sorted((a, b))
        half_span = sqrt(high - low) / 2
        u = half_span * (_GAUSS_POINTS + 1)
        delta_h = u**2
        altitudes = low + delta_h
        optical_radius = np.array([nr(float(h)) for h in altitudes])
        nr_low = nr(low)
        difference = optical_radius - invariant
        # The optical-radius subtraction loses digits very close to a tangent.
        near = delta_h < 0.001
        if np.any(near):
            gradient = (nr(low + 0.01) - nr_low) / 0.01
            difference[near] = (nr_low - invariant) + delta_h[near] * gradient
        denominator_squared = difference * (optical_radius + invariant)
        if np.any(denominator_squared <= 0):
            raise ValueError('当前分层模型存在折射转折或波导，无法求出单条射线。')
        measure = half_span * _GAUSS_WEIGHTS * 2 * u / np.sqrt(denominator_squared)
        arc = float(np.sum(measure * invariant / (EARTH_RADIUS_M + altitudes)))
        lengths = measure * optical_radius / 1000
        if a > b:
            altitudes, lengths = altitudes[::-1], lengths[::-1]
        return arc, altitudes, lengths

    n_lo, n_hi = nr(lo), nr(hi)
    at_tangent = leg(n_lo, lo, hi)[0]
    if angle <= at_tangent:
        invariant = brentq(lambda p: leg(p, lo, hi)[0] - angle, 0., n_lo) if angle else 0.
        tangent = lo
        low_elevation_sign = 1
        legs = [(lo, hi)]
    else:
        def error(height):
            invariant = nr(height)
            return leg(invariant, height, lo)[0] + leg(invariant, height, hi)[0] - angle

        horizon_error = error(minimum_altitude)
        if horizon_error < -1e-12:
            raise ObstructedPath()
        tangent = (brentq(error, minimum_altitude, lo, xtol=1e-8)
                   if horizon_error >= 0 else minimum_altitude)
        invariant = nr(tangent)
        low_elevation_sign = -1
        legs = [(lo, tangent), (tangent, hi)]
    segments = [leg(invariant, a, b) for a, b in legs]
    return (np.concatenate([part[1] for part in segments]), np.concatenate([part[2] for part in segments]),
            low_elevation_sign * degrees(acos(min(1, invariant / n_lo))),
            -degrees(acos(min(1, invariant / n_hi))), tangent)


def arc_for_slant(slant_m, a_m, b_m):
    delta = abs(a_m - b_m)
    if slant_m < delta or slant_m <= 0:
        raise ValueError('斜距须大于零且不小于两端高度差。')
    chord_term = (slant_m - delta) * (slant_m + delta)
    return 2 * EARTH_RADIUS_M * asin(sqrt(chord_term / (4 * (EARTH_RADIUS_M+a_m) * (EARTH_RADIUS_M+b_m))))


@lru_cache(maxsize=384)
def geometry(atmosphere, a_m, b_m, surface_m, *,
             ground_height_m=0., clearance_m=0.):
    if not 0 <= surface_m / EARTH_RADIUS_M < 0.2 or (surface_m == 0 and a_m == b_m):
        raise ValueError('两端距离超出球面射线模型范围。')
    if not isfinite(clearance_m) or clearance_m < 0:
        raise ValueError('地表余隙须为非负数。')
    lo, hi = sorted((a_m, b_m))
    minimum_altitude = ground_height_m + clearance_m
    if lo < minimum_altitude:
        raise ObstructedPath()
    angle = surface_m / EARTH_RADIUS_M
    continued = full_profile(atmosphere)
    # Preserve the validated monotonic solver and its integration grid.
    ray = solve_layered_ray(angle, lo, hi, continued.refractive_index) if angle > 0 and hi > lo else None
    if ray is not None and ray.path_length_m is not None:
        lengths = np.diff(ray.distance_m) / 1000
        altitudes = (ray.altitude_m[:-1] + ray.altitude_m[1:]) / 2
        look_lo, look_hi = (receiver_look_elevation(ray, continued, k) for k in (True, False))
        distance = ray.path_length_m
        tangent = lo
    else:
        altitudes, lengths, look_lo, look_hi, tangent = _alternate_ray(continued, lo, hi, angle, minimum_altitude)
        distance = float(lengths.sum() * 1000)
    if a_m > b_m:
        look_lo, look_hi = look_hi, look_lo
        altitudes, lengths = altitudes[::-1], lengths[::-1]
    return Geometry(distance, surface_m, (look_lo, look_hi), altitudes, lengths, tangent)


@dataclass(frozen=True)
class WeatherLayer:
    intensity: float = 0.0
    bottom_m: float = 0.0
    top_m: float = 5000.0


def _layer_length(g, layer):
    if layer.intensity == 0:
        return 0.0
    if layer.intensity < 0 or layer.top_m <= layer.bottom_m:
        raise ValueError('天气层强度须非负，层顶须高于层底。')
    inside = (g.altitudes_m >= layer.bottom_m) & (g.altitudes_m <= layer.top_m)
    return float(g.lengths_km[inside].sum())


@lru_cache(maxsize=32768)
def _fog_coefficient(frequency, temperature):
    return p840_specific_coefficient(frequency, temperature, engineering_extrapolation=True).k_l_db_km_per_g_m3


class Propagation:
    def __init__(self, atmosphere, ray, heights, ground_height_m, rain, fog, polarization_deg):
        self.geometry = ray
        self.heights = heights
        self.ground_height_m = ground_height_m
        self.atmosphere = atmosphere
        self.polarization_deg = polarization_deg
        self.rain = rain
        self.fog = fog
        air = full_profile(atmosphere)
        self.layered = path_segments(air, ray.altitudes_m, ray.lengths_km)
        self.rain_km = _layer_length(ray, rain)
        self.fog_km = _layer_length(ray, fog)
        self.fog_temperature = None
        if self.fog_km:
            midpoint = (max(fog.bottom_m, float(np.min(ray.altitudes_m))) +
                        min(fog.top_m, float(np.max(ray.altitudes_m)))) / 2
            self.fog_temperature = air.state(midpoint)['temperature_k']

    def losses(self, frequency):
        model = gas_model()
        ray = self.geometry
        gas = float(gas_attenuation_profile(model, frequency, self.layered).sum())
        rain = 0.
        if self.rain_km:
            gamma, _ = p838_specific_attenuation(frequency, self.rain.intensity,
                                                 max(abs(x) for x in ray.look_deg), self.polarization_deg)
            rain = self.rain_km * gamma
        fog = self.fog_km*self.fog.intensity*_fog_coefficient(frequency, self.fog_temperature) if self.fog_km else 0.
        free = fspl_db(frequency*1e9, ray.distance_m)
        return {'distance_m': ray.distance_m, 'surface_distance_m': ray.surface_distance_m, 'fspl_db': free, 'gas_loss_db': gas,
                'rain_loss_db': rain, 'fog_loss_db': fog, 'total_path_loss_db': free+gas+rain+fog,
                'hydrometeor_extrapolation': bool(frequency > 200 and (self.rain_km or self.fog_km))}

    def looks_at_ground(self, receiver):
        look = self.geometry.look_deg[receiver]
        if look >= 0:
            return False
        atmosphere = full_profile(self.atmosphere)
        height = self.heights[receiver]
        ground = self.ground_height_m
        invariant = (EARTH_RADIUS_M + height) * atmosphere.refractive_index(height) * cos(radians(look))
        return invariant <= (EARTH_RADIUS_M + ground) * atmosphere.refractive_index(ground)

    def brightness(self, frequency, receiver, ground_brightness_k):
        ray = self.geometry
        look = ray.look_deg[receiver]
        edges = tuple(h for layer in (self.rain, self.fog) if layer.intensity
                      for h in (layer.bottom_m, layer.top_m))
        path = background_path(self.atmosphere, self.heights[receiver], look, self.ground_height_m, edges)
        weather_loss = np.zeros_like(path.length_km)
        if self.rain.intensity:
            inside = (path.altitude_m >= self.rain.bottom_m) & (path.altitude_m <= self.rain.top_m)
            gamma, _ = p838_specific_attenuation(frequency, self.rain.intensity, abs(look), self.polarization_deg)
            weather_loss[inside] += gamma * path.length_km[inside]
        if self.fog.intensity:
            inside = (path.altitude_m >= self.fog.bottom_m) & (path.altitude_m <= self.fog.top_m)
            coefficient = np.array([_fog_coefficient(frequency, temp) for temp in path.temperature_k[inside]])
            weather_loss[inside] += coefficient * self.fog.intensity * path.length_km[inside]
        temperature = background_brightness(gas_model(), frequency, path, ground_brightness_k, weather_loss)
        return temperature, path.boundary


def minimum_clearance_height_m(frequency, surface_m, k_factor=4/3):
    return surface_m**2/(8*k_factor*EARTH_RADIUS_M) + 0.6*sqrt(C/(frequency*1e9)*surface_m/4)
