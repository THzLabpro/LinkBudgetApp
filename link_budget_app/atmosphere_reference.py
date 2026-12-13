"""Station meteorology from ITU-R P.835-7 (08/2024), Annexes 1 and 2.

Heights supplied by the user are geometric metres above mean sea level. This
module returns meteorological reference values for comparison with site data.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import exp, isfinite, sqrt
from typing import Callable, NamedTuple


class ReferenceReading(NamedTuple):
    temperature_k: float
    total_pressure_hpa: float
    water_density_g_m3: float


REFERENCE_NAMES = {'global': '全球参考大气', 'summer': '夏季', 'winter': '冬季'}


def reference_source(mode, latitude):
    if mode == 'global':
        return 'ITU-R P.835-7 附件 1'
    source = 'ITU-R P.835-7 附件 2'
    if latitude is not None and latitude < 0:
        source += '（南半球按绝对纬度和当地季节近似）'
    return source


# Annex 1, (2) and (3): base geopotential height, temperature, pressure and lapse rate.
_GLOBAL_LAYERS = (
    (0., 288.15, 1013.25, -6.5), (11., 216.65, 226.3226, 0.),
    (20., 216.65, 54.74980, 1.), (32., 228.65, 8.680422, 2.8),
    (47., 270.65, 1.109106, 0.), (51., 270.65, 0.6694167, -2.8),
    (71., 214.65, 0.03956649, -2.),
)


def _global(z):
    if z < 86.:
        h = 6356.766 * z / (6356.766 + z)
        base, t0, p0, lapse = next(layer for layer in reversed(_GLOBAL_LAYERS) if h >= layer[0])
        temperature = t0 + lapse * (h - base)
        if lapse == 0.:
            pressure = p0 * exp(-34.1632 * (h - base) / t0)
        else:
            pressure = p0 * (t0 / temperature) ** (34.1632 / lapse)
    else:
        temperature = 186.8673 if z <= 91. else 263.1905 - 76.3232 * sqrt(1 - ((z - 91.) / 19.9429)**2)
        pressure = exp(95.571899 + z * (-4.011801 + z * (0.06424731 + z * (-0.0004789660 + z * 0.000001340543))))
    water = max(7.5 * exp(-z / 2), 2e-6 * pressure * 216.7 / temperature)
    return ReferenceReading(temperature, pressure, water)


def _low_temperature(z):
    if z < 17: return 300.4222 - 6.3533*z + 0.005886*z*z
    if z < 47: return 194 + 2.533*(z-17)
    if z < 52: return 270.
    if z < 80: return 270 - 3.0714*(z-52)
    return 184.


def _mid_summer_temperature(z):
    if z < 13: return 294.9838 - 5.2159*z - 0.07109*z*z
    if z < 17: return 215.15
    if z < 47: return 215.15 * exp(0.008128*(z-17))
    if z < 53: return 275.
    if z < 80: return 275 + 111.57755*(1 - exp(0.0237*(z-53)))
    return 175.


def _mid_winter_temperature(z):
    if z < 10: return 272.7241 - 3.6217*z - 0.1759*z*z
    if z < 33: return 218.
    if z < 47: return 218 + 3.3571*(z-33)
    if z < 53: return 265.
    if z < 80: return 265 - 2.0370*(z-53)
    return 210.


def _high_summer_temperature(z):
    if z < 10: return 286.8374 - 4.7805*z - 0.1402*z*z
    if z < 23: return 225.
    if z < 48: return 225 * exp(0.008317*(z-23))
    if z < 53: return 277.
    if z < 79: return 277 - 4.0769*(z-53)
    return 171.


def _high_winter_temperature(z):
    if z < 8.5: return 257.4345 + z*(2.3474 + z*(-1.5479 + 0.08473*z))
    if z < 30: return 217.5
    if z < 50: return 217.5 + 2.125*(z-30)
    if z < 54: return 260.
    return 260 - 1.667*(z-54)


class _SeasonalProfile(NamedTuple):
    temperature: Callable[[float], float]
    # P0, linear and quadratic coefficients below 10 km, decay at 10 and 72 km.
    pressure: tuple
    # Cutoff altitude, sea-level density, then coefficients of the exponent.
    water: tuple


_LOW = _SeasonalProfile(_low_temperature, (1012.0306, -109.0338, 3.6316, .147, .165),
                        (15., 19.6542, -.2313, -.1122, .01351, -.0005923))
_MID = {
    'summer': _SeasonalProfile(_mid_summer_temperature, (1012.8186, -111.5569, 3.8646, .147, .165),
                               (15., 14.3542, -.4174, -.02290, .001007)),
    'winter': _SeasonalProfile(_mid_winter_temperature, (1018.8627, -124.2954, 4.8307, .147, .155),
                               (10., 3.4742, -.2697, -.03604, .0004489)),
}
_HIGH = {
    'summer': _SeasonalProfile(_high_summer_temperature, (1008.0278, -113.2494, 3.9408, .140, .165),
                               (15., 8.988, -.3614, -.005402, -.001955)),
    'winter': _SeasonalProfile(_high_winter_temperature, (1010.8828, -122.2411, 4.554, .147, .150),
                               (10., 1.2319, .07481, -.0981, .00281)),
}


def _seasonal(profile, z):
    p0, linear, quadratic, lower_decay, upper_decay = profile.pressure
    lower_z = min(10., z)
    pressure = p0 + lower_z * (linear + lower_z * quadratic)
    if z > 10.:
        pressure *= exp(-lower_decay * (min(z, 72.) - 10.))
    if z > 72.:
        pressure *= exp(-upper_decay * (z - 72.))
    cutoff, surface, *coefficients = profile.water
    water = 0.
    if z <= cutoff:
        exponent = sum(coefficient * z**power for power, coefficient in enumerate(coefficients, 1))
        water = surface * exp(exponent)
    return ReferenceReading(profile.temperature(z), pressure, water)


def reference_reading(mode: str, altitude_m: float, latitude: float | None = None) -> ReferenceReading:
    if not isinstance(altitude_m, (float, int)) or not isfinite(altitude_m) or not 0 <= altitude_m <= 100_000:
        raise ValueError('参考海拔须在 0–100 000 m 范围内。')
    z = altitude_m / 1000.
    if mode == 'global':
        return _global(z)
    if mode not in _MID:
        raise ValueError('请选择参考大气。')
    if not isinstance(latitude, (float, int)) or not isfinite(latitude) or abs(latitude) > 90:
        raise ValueError('请填写 −90° 至 90° 之间的站点纬度。')
    lat = abs(latitude)
    if lat <= 15: return _seasonal(_LOW, z)
    if lat == 45: return _seasonal(_MID[mode], z)
    if lat >= 60: return _seasonal(_HIGH[mode], z)
    if lat < 45:
        left, right, fraction = _LOW, _MID[mode], (lat-15)/30
    else:
        left, right, fraction = _MID[mode], _HIGH[mode], (lat-45)/15
    a, b = _seasonal(left, z), _seasonal(right, z)
    return ReferenceReading(*(x + fraction*(y-x) for x, y in zip(a, b)))


@lru_cache(maxsize=256)
def reference_freezing_level(mode, ground_height_m, latitude=None):
    """First 0 °C boundary of liquid precipitation contiguous with the surface."""
    from scipy.optimize import brentq

    def difference(height):
        return reference_reading(mode, height, latitude).temperature_k - 273.15

    low = ground_height_m
    if difference(low) <= 0:
        return None
    while low < 100_000.:
        high = min(low + 500., 100_000.)
        if difference(high) <= 0:
            return brentq(difference, low, high)
        low = high
    return None



@dataclass(frozen=True)
class ReferenceAtmosphere:
    """P.835 vertical profile with optional corrections at one observed station."""
    mode: str
    latitude: float | None = None
    temperature_offset_k: float = 0.
    pressure_ratio: float = 1.
    water_ratio: float = 1.

    def state(self, altitude_m):
        from .propagation_p676.atmosphere import p453_refractivity
        reading = reference_reading(self.mode, altitude_m, self.latitude)
        temperature = reading.temperature_k + self.temperature_offset_k
        pressure = reading.total_pressure_hpa * self.pressure_ratio
        density = reading.water_density_g_m3 * self.water_ratio
        water = density * temperature / 216.7
        if temperature <= 0 or pressure <= 0 or not 0 <= water < pressure:
            raise ValueError('站点订正后的气温、气压或水汽超出物理范围。')
        n_units = p453_refractivity(pressure, water, temperature)
        return dict(temperature_k=temperature, total_pressure_hpa=pressure,
                    water_vapour_density_g_m3=density, water_pressure_hpa=water,
                    dry_pressure_hpa=pressure-water, refractivity_n_units=n_units,
                    refractive_index=1. + n_units * 1.e-6)

    def refractive_index(self, altitude_m):
        return self.state(altitude_m)['refractive_index']
