from dataclasses import replace

import pytest
from PySide6.QtWidgets import QApplication

from link_budget_app.device_profiles import eh_8010fx_profile
from link_budget_app.link import Requirement, calculate, evaluate, put, value
from link_budget_app.link_cases import sample_case
from link_budget_app.link_gui import MainWindow
from link_budget_app.propagation_p676.atmosphere import ExponentialAtmosphere
from link_budget_app.propagation_p676.link_path import Propagation, WeatherLayer, geometry, gas_model


def test_c3_weather_layers_emit_at_physical_temperature():
    air = ExponentialAtmosphere(0., 288.15, 1013.25, 7.5, 0., 2.)
    ray = geometry(air, 2000., 5000., 2000.)
    def bright(rain=0., fog=0.):
        path = Propagation(air, ray, (2000., 5000.), 0.,
                           WeatherLayer(rain, 2000., 7000.), WeatherLayer(fog, 2000., 7000.), 0.)
        return path.brightness(110., 0, 270.)[0]
    dry = bright()
    assert bright(rain=5.) > dry + 30
    assert bright(fog=1.) > dry + 5
    assert bright(rain=100.) == pytest.approx(gas_model().planck_brightness_temperature(110., 288.15), abs=1.)


def rate_case():
    base = sample_case()
    values = base.directions[0].values
    for key, number, unit in [('bits_per_symbol', 2., ''), ('phy_efficiency', .8, ''), ('bandwidth_factor', 1.2, '')]:
        values = put(values, key, number, unit)
    options = tuple(Requirement(put(values, 'rate_mbps', r, 'Mbps')) for r in (100., 400.))
    return replace(base, objective='rate', directions=(Requirement(values, options),), frequencies_ghz=(110.,))


def test_c4_gui_rebuilds_existing_rate_options_from_current_fields(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    win = MainWindow(rate_case())
    try:
        win.editors['requirements']['direction0']['extra_loss'].edit.setText('7')
        win.editors['requirements']['direction0']['required_snr'].edit.setText('20')
        case = win.collect()
        assert [(value(r.values, 'extra_loss'), value(r.values, 'required_snr'))
                for r in case.directions[0].rate_options] == [(7, 20), (7, 20)]
        assert win._unsaved
    finally:
        win._unsaved = False  # Discard this test's edits before closing the offscreen window.
        win.close()
        app.processEvents()


def test_c5_rate_search_derives_bandwidth_from_rate():
    base = rate_case()
    result = calculate(replace(base, target_margin_db=45.)).best
    assert result['solution'] == 100.
    assert result['budgets'][0]['bandwidth_hz'] == 75e6


def test_c5_empty_rate_options_raise():
    base = rate_case()
    with pytest.raises(ValueError, match='速率档'):
        calculate(replace(base, directions=(replace(base.directions[0], rate_options=()),)))


def test_c5_equal_bandwidth_and_snr_warns():
    base = rate_case()
    current = base.directions[0]
    repeated = (current.rate_options[0], current.rate_options[0])
    result = calculate(replace(base, directions=(replace(current, rate_options=repeated),)))
    assert '余量与速率无关' in result.rows[0]['warnings']


def threshold_case():
    base = sample_case()
    profiles = tuple(eh_8010fx_profile().profiles)
    ends = tuple(replace(end, receive_mode='threshold', rate_profiles=profiles) for end in base.ends)
    values = put(base.directions[0].values, 'rate_mbps', 10000., 'Mbps')
    return replace(base, ends=ends, directions=(Requirement(values), Requirement(values)), frequencies_ghz=(73.,))


def test_c6_threshold_profile_controls_modulation_and_bandwidth():
    row = evaluate(threshold_case(), 73.)['budgets'][0]
    assert (row['modulation'], row['bandwidth_hz'], row['required_snr_db']) == ('QAM128', 1758e6, None)


def test_c7_inverse_preserves_receiver_profile_for_other_direction():
    case = replace(threshold_case(), objective='device', target_margin_db=-30.)
    row = calculate(case).best
    assert row is not None
    assert row['budgets'][1]['receiver_threshold_dbm'] == -50.
    assert row['budgets'][0]['link_margin_db'] == pytest.approx(-30.)


@pytest.mark.parametrize('field', ['rain_intensity', 'ground_height_m'])
def test_c8_blanks_are_reported_as_missing(field):
    base = sample_case()
    env = (replace(base.environment, rain=replace(base.environment.rain, intensity=None))
           if field == 'rain_intensity' else replace(base.environment, ground_height_m=None))
    result = calculate(replace(base, environment=env))
    assert result.best is None
    assert ('environment', field, '') in result.rows[0]['missing']
