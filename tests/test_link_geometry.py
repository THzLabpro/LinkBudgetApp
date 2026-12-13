from dataclasses import replace
from math import hypot, sin

import pytest

from link_budget_app.link import calculate, put
from link_budget_app.link_cases import sample_case
from link_budget_app.propagation_p676.atmosphere import ExponentialAtmosphere
from link_budget_app.propagation_p676.link_path import Propagation, WeatherLayer, geometry


AIR = ExponentialAtmosphere(0, 288.15, 1013.25, 7.5, 6.5, 2)


def effective_earth_chord(a_m, b_m, surface_m):
    radius = 4 / 3 * 6_371_000
    angle = surface_m / radius
    start = radius + a_m
    dx = b_m - a_m - 2 * (radius + b_m) * sin(angle / 2) ** 2
    dy = (radius + b_m) * sin(angle)
    chord = hypot(dx, dy)
    fraction = min(1, max(0, -start * dx / chord**2))
    return chord, hypot(start + fraction * dx, fraction * dy) - radius


@pytest.mark.parametrize('a,b,d', [
    (2, 32, 30), (1000, 1030, 30), (1000, 1030, 100),
    (6000, 6030, 300), (6000, 8000, 300), (3500, 6000, 150),
])
def test_turning_ray_matches_independent_geometry(a, b, d):
    chord, minimum_altitude = effective_earth_chord(a, b, d * 1000)
    ray = geometry(AIR, a, b, d * 1000)
    assert ray.distance_m == pytest.approx(chord, rel=0.001)
    # The 4/3 model holds the refractivity gradient fixed with altitude.
    assert ray.minimum_altitude_m == pytest.approx(minimum_altitude, abs=0.4 + d**2 / 360)


def test_obstruction_removes_margin_with_reason():
    assert effective_earth_chord(1000, 1030, 300_000)[1] < 0
    base = sample_case()
    ends = tuple(replace(end, values=put(end.values, 'height_msl', h, 'm'))
                 for end, h in zip(base.ends, (1000, 1030)))
    environment = replace(base.environment, inputs=put(base.environment.inputs, 'distance_km', 300, 'km'))
    result = calculate(replace(base, ends=ends, environment=environment, frequencies_ghz=(110.,)))
    assert result.rows[0]['reason'] == '不通视（地球遮挡）'
    assert result.rows[0]['budgets'][0]['link_margin_db'] is None
    assert result.best is None


def test_user_clearance_controls_visibility():
    with pytest.raises(ValueError, match='地球遮挡'):
        geometry(AIR, 1000, 1030, 150_000, clearance_m=900)


@pytest.mark.parametrize('height,distances', [
    (2, (5, 7, 10)), (40, (5, 15, 30, 45)), (1000, (5, 30, 100, 250)),
    (6000, (5, 30, 100, 300)), (18000, (5, 30, 100, 300)),
])
def test_equal_height_path_is_monotonic_and_continuous(height, distances):
    lengths = []
    for d in distances:
        losses = []
        for offset in (0, 0.9999, 1.0001, 0.0001):
            ray = geometry(AIR, height, height + offset, d * 1000)
            propagation = Propagation(AIR, ray, (height, height + offset), 0., WeatherLayer(), WeatherLayer(), 0.)
            losses.append(propagation.losses(183.31)['total_path_loss_db'])
            if offset == 0:
                lengths.append(ray.distance_m)
        assert abs(losses[1] - losses[2]) < 0.01
        assert abs(losses[0] - losses[3]) < 0.01
    assert all(a < b for a, b in zip(lengths, lengths[1:]))


def test_high_equal_height_path_includes_dip_loss():
    ray = geometry(AIR, 18000, 18000, 300_000)
    actual = Propagation(AIR, ray, (18000, 18000), 0., WeatherLayer(), WeatherLayer(), 0.)
    assert 26 < actual.losses(183.31)['gas_loss_db'] < 30
