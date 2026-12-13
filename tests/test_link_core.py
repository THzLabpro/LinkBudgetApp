from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import pytest
import numpy as np

from link_budget_app.link import calculate, evaluate, _replace_device, put, Requirement, WeatherLayer
from link_budget_app.link_cases import sample_case, case_from_dict, case_dict
from _synthetic_fixtures import incomplete_airground_case
from link_budget_app.link_scan import scan_case, ScanSpec
from link_budget_app.airground import trace
from link_budget_app.propagation_p676.background import background_path, background_brightness, gas_attenuation_profile
from link_budget_app.propagation_p676.link_path import gas_model, geometry, Propagation
from link_budget_app.propagation_p676.atmosphere import ExponentialAtmosphere
from link_budget_app.device_profiles import eh_8010fx_profile


def test_power_and_eirp_inverse():
    base = sample_case()
    for key in ('power','eirp','diameter_m'):
        case = replace(base, objective='device', device_field=key, target_margin_db=5.)
        result = calculate(case)
        row = result.best
        forward = evaluate(_replace_device(case, row['solution']), row['frequency_ghz'])
        assert forward['weaker_margin_db'] == pytest.approx(5., abs=1e-6)


def test_distance_and_receiver_reference():
    case = sample_case()
    first = evaluate(case, 110.)['budgets'][0]
    rx = case.ends[1]
    from link_budget_app.airground import FrequencyDependentInput
    more_loss = FrequencyDependentInput('dB', single=trace(5.,'dB'))
    second = evaluate(replace(case, ends=(case.ends[0], replace(rx, rf={**rx.rf, 'rx_feed_loss':more_loss}))), 110.)['budgets'][0]
    assert second['received_power_dbm'] == first['received_power_dbm']
    assert second['received_power_at_receiver_input_dbm'] == pytest.approx(first['received_power_at_receiver_input_dbm']-3.25)
    row = calculate(replace(case, objective='distance', frequencies_ghz=(110.,), distance_limit_km=200., target_margin_db=45.)).best
    assert row['weaker_margin_db'] == pytest.approx(45, abs=1e-6)


def test_rate_table_and_missing():
    base = sample_case()
    profiles = tuple(eh_8010fx_profile().profiles)
    req = Requirement(put(base.directions[0].values, 'rate_mbps', 1000., 'Mbps'))
    ends = tuple(replace(end, receive_mode='threshold', rate_profiles=profiles) for end in base.ends)
    case = replace(base, ends=ends, directions=(req,), frequencies_ghz=(73.,83.), objective='rate', target_margin_db=-50.)
    row = calculate(case).best
    assert row is not None
    assert row['budgets'][0]['receiver_threshold_dbm'] is not None
    assert row['budgets'][0]['noise_power_dbm'] is None
    assert calculate(incomplete_airground_case()).best is None


def test_geometry_transition_and_brightness():
    air = ExponentialAtmosphere(0, 288.15, 1013.25, 7.5, 6.5, 2.)
    def path(a,b,d):
        return Propagation(air, geometry(air,a,b,d), (a,b), 0., WeatherLayer(), WeatherLayer(),0.)
    for distance in (5_000., 30_000.):
        for f in (110.,183.31,300.):
            left = path(40.,40.9999,distance).losses(f)['total_path_loss_db']
            right = path(40.,41.0001,distance).losses(f)['total_path_loss_db']
            assert abs(left-right) < .01
    extended = path(6001., 18000.,50.)
    f = 110.
    p = background_path(air, 6001., extended.geometry.look_deg[0])
    cosmic = gas_model().planck_brightness_temperature(f,2.73)
    finite = gas_model().finite_path_brightness(f, gas_attenuation_profile(gas_model(), f, extended.layered), extended.layered.temperature_k,
                                                  boundary_brightness_k=cosmic, propagation='end_to_start')
    brightness = background_brightness(gas_model(), f, p)
    assert p.boundary == 'sky'
    assert cosmic < finite <= brightness < 15
    assert background_path(air, 6001., -88.).boundary == 'ground'


def test_json_and_scan():
    case = sample_case()
    assert case == case_from_dict(json.loads(json.dumps(case_dict(case))))
    with pytest.raises(ValueError, match='旧版方案'):
        case_from_dict({'schema_version':1})
    scan = scan_case(case, ScanSpec(distance_km=(3.,5.), diameter_a_m=(.2,.3), sync_diameter=True))
    assert scan.points == 12
    assert len(scan.rows) == len(scan.valleys) == 4
