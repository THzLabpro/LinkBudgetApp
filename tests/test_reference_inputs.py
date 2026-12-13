"""Weather, provenance and lossless case editing. No RF performance oracle required."""
from dataclasses import replace
import json
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog
from openpyxl import Workbook, load_workbook

from link_budget_app.airground import trace
from link_budget_app.link import calculate, path_for
from link_budget_app.link_cases import blank_case, case_dict, load_case, sample_case, save_case
from link_budget_app.link_export import export_excel
from link_budget_app.link_gui import MainWindow, TraceEdit
from link_budget_app.link_scan import ScanSpec


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, monkeypatch, tmp_path):
    monkeypatch.setenv('LINK_BUDGET_CONFIG_DIR', str(tmp_path / 'settings'))
    win = MainWindow(sample_case())
    yield win
    win._unsaved = False
    win.close()
    win.deleteLater()
    app.processEvents()


def test_unedited_controls_round_trip_without_rounding_or_filling_null(window, tmp_path):
    original = sample_case()
    first = replace(original.ends[0], rf={})
    req = original.directions[0]
    req = replace(req, values={**req.values, 'coverage_enabled': trace(None, '', '原始记录', 'historical')})
    env = original.environment
    inputs = {**env.inputs, 'temperature_lapse': trace(4.123456789123, 'K/km', '拟合记录', 'derived'),
              'water_scale_height': trace(None, 'km', '待补原始记录', 'vendor_pending')}
    case = replace(original, ends=(first, original.ends[1]), directions=(req,),
                   environment=replace(env, inputs=inputs, ground_height_m=None),
                   frequencies_ghz=(72.123456789123,), target_margin_db=0.123456789123)
    spec = ScanSpec(distance_km=(1.123456789123, 2.0), diameter_a_m=(0.2, 0.3),
                    height_b_m=(1., 5.), sync_diameter=True)
    window.set_case(case, spec, fresh=True)
    dest = tmp_path / '另存.json'
    save_case(dest, window.collect(), window.collect_scan())
    assert load_case(dest, with_scan=True) == (case, spec)


def test_v4_preserves_values_evidence_and_missing_fields(tmp_path):
    case = sample_case()
    raw = case_dict(case)
    raw['schema_version'] = 4
    def strip_new_fields(data):
        if isinstance(data, list):
            for item in data:
                strip_new_fields(item)
        elif isinstance(data, dict):
            for key in ('manual_override', 'reference_comparison', 'setting_evidence', 'weather_name',
                        'atmosphere_model', 'upper_extension', 'rain_top_method', 'automatic_defaults'):
                data.pop(key, None)
            for item in data.values():
                strip_new_fields(item)
    raw = json.loads(json.dumps(raw))
    strip_new_fields(raw)
    old = tmp_path / 'v4.json'
    old.write_text(json.dumps(raw), encoding='utf-8')
    reopened = load_case(old)
    assert reopened == case
    dest = tmp_path / 'v5.json'
    save_case(dest, reopened)
    assert json.loads(dest.read_text(encoding='utf-8'))['schema_version'] == 5
    assert load_case(dest) == reopened
    assert reopened.environment.inputs['temperature'].manual_override is None


def test_display_precision_and_explicit_same_text_override(app):
    field = TraceEdit(trace(273.123456789, 'K', '气象参考', 'typical', manual_override=False))
    assert field.edit.text() == '273.1' and field.get().value == 273.123456789
    assert '自动' in field.edit.toolTip() and '气象参考' in field.edit.toolTip()
    field.edit.selectAll()
    QTest.keyClicks(field.edit, '273.1')
    assert field.get().value == 273.1 and field.get().manual_override is True
    assert '手改' in field.edit.toolTip()


def test_weather_does_not_replace_station_observations(window):
    env = window.case.environment
    keys = ('temperature', 'total_pressure', 'water_vapour_density')
    before = {k: env.inputs[k] for k in keys}
    window.apply_weather('中雨')
    updated = window.collect().environment
    assert {k: updated.inputs[k] for k in keys} == before
    assert updated.rain.intensity == 6.9


def test_reference_global_and_seasonal_station_values():
    from link_budget_app.atmosphere_reference import reference_reading
    sea = reference_reading('global', 0.)
    assert tuple(sea) == pytest.approx((288.15, 1013.25, 7.5))
    site = reference_reading('winter', 3500., 35.0)
    assert tuple(round(v, p) for v, p in zip(site, (2, 2, 3))) == (264.68, 653.64, 1.795)
    assert reference_reading('winter', 3500., -35.0) == site


@pytest.mark.parametrize('season', ['winter', 'summer'])
def test_reference_latitude_interpolation(season):
    from link_budget_app.atmosphere_reference import reference_reading
    def at(lat):
        return reference_reading(season, 0., lat)
    assert at(0) == at(15) and at(60) == at(90)
    for a, b in ((15, 45), (45, 60)):
        assert at((a+b)/2) == pytest.approx(tuple((x+y)/2 for x, y in zip(at(a), at(b))))
    if season == 'winter':
        assert at(45) == pytest.approx((272.7241, 1018.8627, 3.4742))
        assert at(60) == pytest.approx((257.4345, 1010.8828, 1.2319))
    else:
        assert at(45) == pytest.approx((294.9838, 1012.8186, 14.3542))
        assert at(60) == pytest.approx((286.8374, 1008.0278, 8.988))


def test_modulation_templates_through_gui_json_and_excel(window, tmp_path, monkeypatch):
    # Two coding rates share one constellation. Selecting a row must preserve its identity.
    modern = tmp_path / '新调制模板.xlsx'
    book = Workbook()
    sheet = book.active
    sheet.append(['template_name', 'level', 'modulation', 'bits_per_symbol', 'required_snr_dB',
                  'p1db_backoff_dB', 'phy_efficiency', 'bandwidth_factor', 'notes'])
    sheet.append(['地面基带', '稳健', 'QPSK', 2, 8.5, 3, .66, 1.2, '编码率见实施表一'])
    sheet.append(['地面基带', '常规', 'QPSK', 2, 12, 4, .84, 1.1, '编码率见实施表二'])
    book.save(modern)
    book.close()
    old = tmp_path / '旧地面模板.csv'
    old.write_text('modulation,bits_per_symbol,required_snr_dB,p1db_backoff_dB\nBPSK,1,7,2\n', encoding='utf-8-sig')

    def choose(file, level):
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **k: (str(file), ''))
        def choose_level(_parent, _title, _label, levels, **kwargs):
            assert level in levels
            return level, True
        monkeypatch.setattr(QInputDialog, 'getItem', choose_level)
        window.import_link_template(0)
        return window.collect().directions[0].values

    req = window.case.directions[0]
    req = replace(req, values={k: v for k, v in req.values.items() if k not in ('required_snr', 'bandwidth_mhz')})
    window.set_case(replace(window.case, directions=(req,)), fresh=True)
    values = choose(modern, '稳健')
    assert (values['required_snr'].value, values['phy_efficiency'].value, values['bandwidth_factor'].value) == (8.5, .66, 1.2)
    assert '编码率见实施表一' in values['required_snr'].source
    snr_edit = window.editors['requirements']['direction0']['required_snr'].edit
    snr_edit.selectAll()
    QTest.keyClicks(snr_edit, '11.123456789')
    manual = window.collect().directions[0].values['required_snr']
    assert manual.manual_override and manual.value == 11.123456789
    values = choose(old, 'BPSK')
    assert values['required_snr'] == manual
    assert values['phy_efficiency'].value is None and values['bandwidth_factor'].value is None
    assert values['modulation_template'].value == old.stem and values['modulation_level'].value == 'BPSK'
    values = choose(modern, '常规')
    assert values['required_snr'] == manual and values['phy_efficiency'].value == .84
    assert values['bandwidth_factor'].value == 1.1 and values['modulation'].value == 'QPSK'
    case = window.collect()
    dest = tmp_path / '地面方案.json'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(dest), ''))
    assert window.save()
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **k: (str(dest), ''))
    window.load()
    assert window.collect() == load_case(dest) == case
    assert case.directions[0].values['modulation_level'].value == '常规'
    copied = window.current_link_template(0, '另存模板').modulation_profiles[0]
    assert (copied.level, copied.notes) == ('常规', '编码率见实施表二')
    result = calculate(case)
    window.finish((case, result, None, None))
    report = tmp_path / '地面结果.xlsx'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(report), ''))
    window.export()
    with report.open('rb') as stream:
        book = load_workbook(stream, read_only=True, data_only=True)
        rows = {r[1]: r for r in book['参数来源'].values if r[0] == 'A→B'}
        assert rows['所选调制模板'][3] == '地面基带' and rows['所选档位'][3] == '常规'
        assert rows['所需 SNR'][3:7] == (manual.value, 'dB', manual.source, '初始假设')
        assert rows['所需 SNR'][11] == '手改'
        assert rows['物理层效率'][6] == '典型值' and rows['物理层效率'][11] == '自动'
        assert '编码率见实施表二' in rows['物理层效率'][5]
        book.close()


def test_old_exponential_ground_case_retains_terrain_and_obstruction(window, tmp_path):
    original = replace(sample_case(), frequencies_ghz=(73.,))
    raw = case_dict(original)
    raw['schema_version'] = 4
    for key in ('atmosphere_model', 'upper_extension'):
        raw['case']['environment'].pop(key)
    old = tmp_path / '旧地面方案.json'
    old.write_text(json.dumps(raw), encoding='utf-8')
    window.set_case(load_case(old), fresh=True)
    current = window.collect()
    ray = path_for(current, set()).geometry
    assert current.environment.ground_height_m == 0
    assert [end.values['height_msl'].value for end in current.ends] == [2., 2.]
    assert ray.minimum_altitude_m == pytest.approx(1.649, abs=.001)
    assert calculate(current).best is not None
    edit = window.editors['environment']['ground_height_m'].edit
    edit.selectAll()
    QTest.keyClicks(edit, '2')
    dest = tmp_path / '地表升高.json'
    save_case(dest, window.collect())
    current = load_case(dest)
    assert [end.values['height_msl'].value for end in current.ends] == [2., 2.]
    result = calculate(current)
    assert result.best is None and result.rows[0]['reason'] == '不通视（地球遮挡）'
    assert result.rows[0]['budgets'][0]['link_margin_db'] is None


@pytest.mark.parametrize(('name', 'rain', 'fog'), [('晴', 0., 0.), ('小雨', 1.5, 0.),
                                                ('中雨', 6.9, 0.), ('大雨', 14.9, 0.), ('雾', 0., .05)])
def test_weather_buttons_and_exported_evidence(window, tmp_path, name, rain, fog):
    from link_budget_app.station_weather import FOG_SOURCE, RAIN_SOURCE, setting_input
    original = window.case.environment
    group = window.editors['environment']['weather'].group
    next(button for button in group.buttons() if button.text() == name).click()
    case = window.collect()
    env = case.environment
    for key in ('temperature', 'total_pressure', 'water_vapour_density'):
        assert env.inputs[key] == original.inputs[key]
    assert env.weather_name == name and env.rain.intensity == rain and env.fog.intensity == fog
    if fog:
        assert env.fog.top_m - env.fog.bottom_m == 300.
        assert setting_input(env, 'fog_intensity').source == FOG_SOURCE
        assert '工程假设' in setting_input(env, 'fog_top_m').source
    if rain:
        assert setting_input(env, 'rain_intensity').source == RAIN_SOURCE
        assert env.rain.top_m == pytest.approx(15000 / 6.5)
        assert '0 °C' in setting_input(env, 'rain_top_m').source
    path = save_and_export(case, tmp_path)
    with path.open('rb') as stream:
        book = load_workbook(stream, read_only=True)
        rows = {r[1]: r for r in book['参数来源'].values if r[0] == '距离与环境'}
        assert rows['雨强'][3] == rain and rows['雾液态水密度'][3] == fog
        assert rows['雨强'][5] == setting_input(env, 'rain_intensity').source
        book.close()


def save_and_export(case, directory):
    path = directory / '天气方案.json'
    save_case(path, case)
    reopened = load_case(path)
    assert reopened == case
    return export_excel(reopened, calculate(reopened), directory / '天气来源.xlsx')


def test_cold_surface_keeps_requested_rain_and_reports_no_liquid_water(window, tmp_path):
    from link_budget_app.station_weather import NO_LIQUID_RAIN
    original = sample_case()
    env = original.environment
    inputs = {**env.inputs, 'temperature': trace(268., 'K', '测试气象站', 'synthetic')}
    case = replace(original, environment=replace(env, inputs=inputs), frequencies_ghz=(73.,))
    window.set_case(case, fresh=True)
    window.apply_weather('中雨')
    case = window.collect()
    assert case.environment.rain.intensity == 6.9
    assert window.weather_notice.text() == NO_LIQUID_RAIN and not window.weather_notice.isHidden()
    result = calculate(case)
    assert result.best and result.rows[0]['budgets'][0]['rain_loss_db'] == 0.
    book = load_workbook(save_and_export(case, tmp_path), read_only=True)
    try:
        assert sum(row[1] == NO_LIQUID_RAIN for row in book['计算假设'].values) == 1
    finally:
        book.close()


def test_standard_freezing_level_and_comparison_workbook(window, tmp_path):
    from link_budget_app.atmosphere_reference import reference_freezing_level
    # Annex 1: at freezing, geopotential height is 15 / 6.5 km; convert to geometric metres.
    h = 15. / 6.5
    expected = 1000. * 6356.766 * h / (6356.766 - h)
    assert reference_freezing_level('global', 0.) == pytest.approx(expected, abs=.001)
    assert reference_freezing_level('winter', 3500., 35.0) is None
    original = sample_case()
    env = replace(original.environment, reference_comparison='global')
    window.set_case(replace(original, environment=env), fresh=True)
    assert '0 °C 层' in window.station_reading.text()
    book = load_workbook(save_and_export(window.collect(), tmp_path), read_only=True)
    try:
        headers, row = list(book['标准大气对照'].values)
        assert dict(zip(headers, row))['地表以上 0 °C 层海拔 (m)'] == pytest.approx(expected, abs=.001)
    finally:
        book.close()


def test_new_defaults_follow_antenna_and_station_inputs_without_changing_legacy(window, tmp_path):
    new = blank_case()
    assert new.environment.polarization_deg == 45.
    assert new.ends[0].antenna.aperture_efficiency_pct == 55.
    assert 'feed_temperature' not in new.ends[0].values  # unused single-direction transmitter
    assert new.ends[1].values['antenna_noise'].value == 10.
    legacy = sample_case()
    window.set_case(legacy, fresh=True)
    assert window.collect() == legacy
    case = replace(new, directions=(new.directions[0], new.directions[0]),
                   environment=replace(new.environment, inputs=legacy.environment.inputs, ground_height_m=0.))
    inputs = dict(case.environment.inputs)
    inputs.pop('ground_brightness')
    ends = tuple(replace(e, values={**e.values, 'height_msl': trace(h, 'm', '测试站址', 'synthetic')})
                 for e, h in zip(case.ends, (2., 100.)))
    window.set_case(replace(case, ends=ends, environment=replace(case.environment, inputs=inputs)), fresh=True)
    current = window.collect()
    assert current.ends[1].values['feed_temperature'].value == pytest.approx(287.5)
    assert current.environment.inputs['ground_brightness'].value == pytest.approx(.9 * 288.15)
    edit = window.editors['ends'][0]['values']['feed_temperature'].edit
    edit.selectAll()
    QTest.keyClicks(edit, '282.000321')
    for i in range(2):
        height = window.editors['ends'][i]['values']['height_msl'].edit
        height.selectAll()
        QTest.keyClicks(height, '500')
    selector = window.editors['ends'][0]['antenna']
    selector.setCurrentIndex(selector.findData('horn'))
    window.apply_controls()
    case = window.collect()
    assert case.ends[0].antenna.aperture_efficiency_pct == 50.
    assert case.ends[1].antenna.aperture_efficiency_pct == 55.
    assert case.ends[1].values['feed_temperature'].value == pytest.approx(284.9)
    assert case.ends[0].values['feed_temperature'] == trace(282.000321, 'K', '用户录入', 'initial', manual_override=True)
    selector = window.editors['ends'][0]['antenna']
    selector.setCurrentIndex(selector.findData('phased_array'))
    window.apply_controls()
    dest = tmp_path / '自动与手改.json'
    save_case(dest, window.collect())
    window.set_case(load_case(dest), fresh=True)
    assert window.collect().ends[0].values['array_efficiency_pct'].value == 70.
    assert window.collect().ends[0].values['feed_temperature'] == case.ends[0].values['feed_temperature']


def test_typical_values_count_uses_direction_receiver_and_manual_state(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from link_budget_app.device_profiles import builtin_device_profiles

    def make_typical(values, *keys):
        return {**values, **{key: replace(values[key], status='typical', manual_override=False) for key in keys}}
    base = sample_case()
    ends = tuple(replace(end, values=make_typical(end.values, 'feed_temperature', 'antenna_noise')) for end in base.ends)
    req = base.directions[0]
    values = make_typical(req.values, 'required_snr')
    # Present on disk, but explicit bandwidth makes these three fields inactive.
    values.update({key: trace(1., '', '测试模板', 'typical', manual_override=False)
                   for key in ('bandwidth_factor', 'bits_per_symbol', 'phy_efficiency')})
    req = replace(req, values=values)
    case = replace(base, ends=ends, directions=(req,), frequencies_ghz=(73., 74.))

    def details(case, label):
        result = calculate(case)
        assert result.best
        window.set_case(case, fresh=True)
        window.finish((case, result, None, None))
        rows = []
        monkeypatch.setattr(QMessageBox, 'information', lambda _w, _title, body: rows.extend(body.splitlines()))
        window.typical_button.click()
        assert window.typical_button.text() == f'用了 {len(rows)} 个典型值 ›'
        report = export_excel(case, result, tmp_path / f'{label}.xlsx')
        book = load_workbook(report, read_only=True)
        try:
            fields = list(book['参数来源'].values)
            included = [(r[0], r[1]) for r in fields[1:] if r[fields[0].index('计入典型值')] == '是']
            assert len(included) == len(set(included)) == len(rows)
            assert all(any(scope in line and field in line for line in rows) for scope, field in included)
            return set(included)
        finally:
            book.close()

    assert details(case, '单向') == {('B 端', '天线其他噪声'), ('B 端', '馈线物理温度'), ('A→B', '所需 SNR')}
    both = replace(case, directions=(req, req))
    assert len(details(both, '双向')) == 6
    rx = case.ends[1]
    manual = replace(rx.values['feed_temperature'], manual_override=True)
    altered = replace(rx, values={**rx.values, 'feed_temperature': manual})
    assert len(details(replace(case, ends=(ends[0], altered)), '手改')) == 2
    zero_feed = replace(rx.rf['rx_feed_loss'], single=replace(rx.rf['rx_feed_loss'].single, value=0.))
    assert len(details(replace(case, ends=(ends[0], replace(rx, rf={**rx.rf, 'rx_feed_loss': zero_feed}))), '零损耗')) == 2
    device = next(iter(builtin_device_profiles().values()))
    receiver = replace(rx, rate_profiles=tuple(device.profiles), receive_mode='threshold')
    case = replace(both, ends=(ends[0], receiver))
    assert details(case, '混合接收') == {('A 端', '天线其他噪声'), ('A 端', '馈线物理温度'), ('B→A', '所需 SNR')}


def test_polarization_buttons_and_custom_v4_value(window, tmp_path):
    window.set_case(blank_case(), fresh=True)
    control = window.editors['environment']['polarization_deg']
    assert control.currentData() == 45.
    for value, text in ((90., '垂直'), (0., '水平')):
        button = next(b for b in control.group.buttons() if b.text() == text)
        button.click()
        QApplication.processEvents()
        control = window.editors['environment']['polarization_deg']
        assert window.collect().environment.polarization_deg == value
        assert window.collect().environment.setting_evidence['polarization_deg']['manual_override'] is True
    old = sample_case()
    window.set_case(replace(old, environment=replace(old.environment, polarization_deg=-12.25)), fresh=True)
    path = tmp_path / '自定义极化角.json'
    save_case(path, window.collect())
    assert load_case(path).environment.polarization_deg == -12.25


def test_fog_thickness_and_measured_rain_intensity_survive_template_changes(window, tmp_path):
    from link_budget_app.station_weather import with_settings, setting_input
    base = sample_case()
    measured = trace(3.25, 'mm/h', '雨量计', 'field_measured')
    env = with_settings(base.environment, {'rain_intensity': measured})
    window.set_case(replace(base, environment=env), fresh=True)
    window.apply_weather('雾')
    edit = window.editors['environment']['fog_thickness_m'].edit
    edit.selectAll()
    QTest.keyClicks(edit, '412.123456')
    window.apply_weather('晴')
    window.apply_weather('雾')
    case = window.collect()
    assert setting_input(case.environment, 'rain_intensity') == measured
    assert case.environment.fog.top_m == pytest.approx(412.123456)
    path = tmp_path / '雾厚度.json'
    save_case(path, case)
    assert load_case(path).environment.inputs['fog_thickness_m'].manual_override is True


def test_station_and_high_altitude_reference_versus_legacy_extension():
    from link_budget_app.atmosphere_reference import reference_reading
    from link_budget_app.station_weather import stored_atmosphere
    # Annex 1 eqs. (2e), (4b) and (5) use geometric height in metres at this interface.
    high = reference_reading('global', 50_000.)
    assert high.temperature_k == 270.65
    standard = reference_reading('global', 100_000.)
    assert standard.temperature_k == pytest.approx(195.08134, abs=.001)
    assert standard.total_pressure_hpa == pytest.approx(.0003201, abs=.0000002)
    legacy = stored_atmosphere(sample_case().environment)
    assert high.temperature_k - legacy.state(50_000.)['temperature_k'] == pytest.approx(54.)


def test_template_export_import_and_legacy_saved_library(tmp_path):
    from link_budget_app.link_templates import (LinkTemplate, export_link_template, load_link_template,
                                                load_saved_link_templates, save_link_template)
    from link_budget_app.models import ModulationProfile
    library = tmp_path / '模板库.json'
    old = {'schema_version': 1, 'templates': [{'name': '旧室内模板', 'kind': 'snr_backoff',
           'modulation_profiles': [{'modulation': 'QPSK', 'bits_per_symbol': 2, 'required_snr_db': 11.,
                                    'p1db_backoff_db': 3., 'notes': '旧资料'}]}]}
    library.write_text(json.dumps(old, ensure_ascii=False), encoding='utf-8')
    old_profile = load_saved_link_templates(library)[0].modulation_profiles[0]
    assert (old_profile.level, old_profile.phy_efficiency, old_profile.bandwidth_factor) == ('', None, None)
    profiles = [ModulationProfile('QPSK', 2, snr, 3., '编码说明', eff, 1.1, label)
                for snr, eff, label in ((8., .5, '稳健'), (11., .75, '常规'))]
    template = LinkTemplate('室内模板', 'snr_backoff', profiles)
    save_link_template(template, library)
    modern, legacy = load_saved_link_templates(library)
    assert modern == template and legacy.modulation_profiles == [old_profile]
    assert load_link_template(export_link_template(tmp_path / '导出模板.xlsx', modern)) == template


@pytest.mark.parametrize(('column', 'invalid'), [('bits_per_symbol', '2.5'), ('required_snr_dB', 'nan'),
                                                 ('p1db_backoff_dB', 'inf'), ('phy_efficiency', '1.01')])
def test_bad_template_row_rejected_before_it_reaches_case(tmp_path, column, invalid):
    from link_budget_app.link_templates import load_link_template
    fields = dict(modulation='QPSK', bits_per_symbol='2', required_snr_dB='8', p1db_backoff_dB='3', phy_efficiency='.8')
    fields[column] = invalid
    path = tmp_path / '待检查.csv'
    path.write_text(','.join(fields) + '\n' + ','.join(fields.values()), encoding='utf-8')
    with pytest.raises(ValueError, match='模板第 2 行'):
        load_link_template(path)


def test_template_updates_auto_rate_slots_preserving_unknown_and_measured_inputs(window):
    from link_budget_app.link import Requirement
    from link_budget_app.models import ModulationProfile
    base = sample_case()
    req = base.directions[0]
    saved = trace(12.375, 'dB', '原方案人工录入', 'initial')
    old_auto = trace(10., 'dB', '调制模板', 'initial')  # v4 recorded this origin but no edit flag.
    measured = trace(9.25, 'dB', '台架记录', 'field_measured')
    slots = tuple(Requirement({**req.values, 'rate_mbps': trace(rate, 'Mbps', '测试', 'synthetic'),
                               'required_snr': snr}) for rate, snr in ((40., old_auto), (80., measured)))
    req = replace(req, values={**req.values, 'required_snr': saved}, rate_options=slots)
    window.set_case(replace(base, objective='rate', directions=(req,)), fresh=True)
    window.apply_modulation(0, ModulationProfile('QPSK', 2, 8., 3., '测试编码', .75, 1.1, '编码档'), '室内基带')
    updated = window.collect().directions[0]
    assert updated.values['required_snr'] == saved
    assert updated.rate_options[0].values['required_snr'].value == 8.
    assert updated.rate_options[0].values['phy_efficiency'].value == .75
    assert updated.rate_options[1].values['required_snr'] == measured
    assert [slot.values['rate_mbps'].value for slot in updated.rate_options] == [40., 80.]


def test_blank_winter_station_from_platform_buttons(window, tmp_path):
    from PySide6.QtWidgets import QFormLayout, QLabel
    from link_budget_app.atmosphere_reference import reference_reading
    from link_budget_app.station_weather import STATION_KEYS, setting_input

    window.set_case(blank_case(), fresh=True)
    assert ('environment', 'ground_height_m') not in window._missing
    assert window.editors['ends'][0]['platform'].group.button(0).property('requiredMissing') is True
    for index, platform, height in ((0, 'ground', '3500'), (1, 'air', '6000')):
        platform_buttons = window.editors['ends'][index]['platform']
        platform_buttons.group.button(platform_buttons.findData(platform)).click()
        QApplication.processEvents()
        window.fields[f'end{index}', 'height_msl'][1].edit.setText(height)
    selector = window.editors['environment']['reference_comparison']
    selector.group.button(selector.findData('winter')).click()
    QApplication.processEvents()
    panel = window.editors['environment']
    form = window.pages[1].widget().findChild(QFormLayout)
    assert panel['ground_height_m'].edit.text() == '3500'
    assert panel['ground_height_m'].edit.property('automatic') is True
    assert not form.isRowVisible(panel['reference_altitude'])
    titles = {label.text().split(' · ')[0].split('  ')[0]: form.getWidgetPosition(label)[0]
              for label in window.pages[1].widget().findChildren(QLabel) if label.objectName() == 'sectionTitle'}
    assert titles['要你填'] < form.getWidgetPosition(panel['site_latitude'])[0] < titles['自动给出']
    assert form.isRowVisible(panel['site_latitude']) and ('environment', 'site_latitude') in window._missing
    assert window.collect().environment.inputs['temperature'].value is None
    panel['site_latitude'].edit.setText('35.0')
    window.refresh_inputs()
    expected = reference_reading('winter', 3500., 35.0)
    env = window.collect().environment
    assert [env.inputs[k].value for k in STATION_KEYS] == pytest.approx(expected)
    assert env.inputs['ground_brightness'].value == pytest.approx(.9 * expected.temperature_k)
    assert ('environment', 'site_latitude') not in window._missing
    assert all(panel[k].edit.text() for k in (*STATION_KEYS, 'ground_brightness'))
    panel['ground_height_m'].edit.setText('3480')
    window.fields['end0', 'height_msl'][1].edit.setText('3550')
    path = save_case(tmp_path / '站点覆盖.json', window.collect())
    window.set_case(load_case(path), fresh=True)
    env = window.collect().environment
    assert env.ground_height_m == 3480 and setting_input(env, 'ground_height_m').manual_override
    assert env.inputs['temperature'].value == pytest.approx(reference_reading('winter', 3480., 35.0).temperature_k)


def test_season_uses_same_lower_ground_end_for_height_and_latitude(window, tmp_path):
    from PySide6.QtWidgets import QFormLayout
    from link_budget_app.atmosphere_reference import reference_reading
    from link_budget_app.link import required_inputs
    from link_budget_app.station_weather import comparison_at_site, prepare_case_inputs

    base = blank_case()
    ends = tuple(replace(end, platform='ground', values={**end.values, 'height_msl': trace(h, 'm'),
                         'latitude': trace(lat, '°')}) for end, h, lat in zip(base.ends, (3510., 3500.), (55., 35.0)))
    env = replace(base.environment, reference_comparison='winter', use_coordinates=True)
    for pair in (ends, tuple(reversed(ends))):
        case = prepare_case_inputs(replace(base, ends=pair, environment=env))
        assert comparison_at_site(case)[:3] == (3500., 35.0, reference_reading('winter', 3500., 35.0))
    window.set_case(case, fresh=True)
    form = window.pages[1].widget().findChild(QFormLayout)
    panel = window.editors['environment']
    assert not form.isRowVisible(panel['site_latitude'])
    window.fields['end1', 'height_msl'][1].edit.setText('3420')
    window.refresh_inputs()
    assert panel['ground_height_m'].edit.text() == '3420'
    assert comparison_at_site(window.collect())[:2] == (3420., 55.)
    window.fields['end1', 'latitude'][1].edit.clear()
    window.refresh_inputs()
    missing = {(s, k) for s, k, _ in required_inputs(window.collect())}
    assert ('end1', 'latitude') in missing and ('environment', 'site_latitude') not in missing
    assert not form.isRowVisible(panel['site_latitude'])
    air = tuple(replace(end, platform='air') for end in case.ends)
    case = prepare_case_inputs(replace(case, ends=air))
    assert case.environment.ground_height_m is None
    window.set_case(case, fresh=True)
    assert {('environment', 'ground_height_m'), ('environment', 'site_latitude')} <= set(window._missing)


@pytest.mark.parametrize('source,status', [('现场温度计', 'field_measured'), ('ERA5 站点样本', 'historical')])
def test_observed_station_may_use_a_separate_reference_height(window, source, status):
    from PySide6.QtWidgets import QFormLayout
    from link_budget_app.atmosphere_reference import reference_reading
    from link_budget_app.station_weather import comparison_at_site, stored_atmosphere

    case = blank_case()
    end = replace(case.ends[0], platform='ground', values={'height_msl': trace(3500., 'm')})
    inputs = {**case.environment.inputs, 'temperature': trace(266., 'K', source, status),
              'reference_altitude': trace(3500., 'm', source, status, manual_override=False)}
    window.set_case(replace(case, ends=(end, case.ends[1]), environment=replace(case.environment, inputs=inputs)), fresh=True)
    panel = window.editors['environment']
    form = window.pages[1].widget().findChild(QFormLayout)
    assert form.isRowVisible(panel['reference_altitude'])
    observed = window.collect()
    assert observed.environment.ground_height_m == 3500.
    assert comparison_at_site(observed)[0] == 3500.
    assert stored_atmosphere(observed.environment).state(3500.)['temperature_k'] == pytest.approx(266.)
    window.restore_standard()
    standard = window.collect()
    assert comparison_at_site(standard)[0] == 3500.
    assert standard.environment.inputs['temperature'].value == pytest.approx(reference_reading('global', 3500.).temperature_k)
    panel = window.editors['environment']
    form = window.pages[1].widget().findChild(QFormLayout)
    assert not form.isRowVisible(panel['reference_altitude'])
    panel['temperature'].edit.setText('265')
    window.refresh_inputs()
    assert form.isRowVisible(panel['reference_altitude'])


def test_direct_modulation_buttons_preserve_manual_values_and_custom_entry(window, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QLineEdit, QPushButton
    from link_budget_app.models import default_modulation_profiles

    window.set_case(blank_case(), fresh=True)
    def buttons():
        control = window.editors['requirements']['direction0']['modulation']
        assert not control.findChildren(QLineEdit)
        return {b.text(): b for b in control.findChildren(QPushButton)}
    choices = buttons()
    assert {p.modulation for p in default_modulation_profiles()} <= choices.keys()
    assert not any(b.isChecked() for b in choices.values())
    choices['16QAM'].click()
    QApplication.processEvents()
    values = window.collect().directions[0].values
    assert buttons()['16QAM'].isChecked() and values['bits_per_symbol'].value == 4
    assert values['required_snr'].value == 18 and values['modulation_level'].value == '16QAM'
    window.fields['direction0', 'required_snr'][1].edit.setText('15.75')
    buttons()['QPSK'].click()
    QApplication.processEvents()
    assert window.collect().directions[0].values['required_snr'].value == 15.75
    monkeypatch.setattr(QInputDialog, 'getText', lambda *a, **k: ('实验编码', True))
    buttons()['自定义…'].click()
    QApplication.processEvents()
    dest = save_case(tmp_path / '自定义编码.json', window.collect())
    window.set_case(load_case(dest), fresh=True)
    assert window.collect().directions[0].values['modulation'].value == '实验编码'
    assert buttons()['自定义…'].isChecked() and '实验编码' in buttons()['自定义…'].toolTip()


def test_budget_transmit_power_is_numeric_with_a_directional_tooltip(window, tmp_path):
    from link_budget_app.link_cases import synthetic_case
    case = synthetic_case()
    a, b = case.ends
    a = replace(a, antenna=replace(a.antenna, kind='phased_array', element_count=16), power_mode='per_element')
    case = replace(case, ends=(a, b), frequencies_ghz=(73.,))
    window.set_case(case, fresh=True)
    result = calculate(case)
    window.finish((case, result, None, None))
    table = window.budget
    row = next(i for i in range(table.rowCount()) if table.item(i, 0).text() == '发射功率 (dBm)')
    for column, budget in enumerate(result.rows[0]['budgets'], 1):
        cell = table.item(row, column)
        assert float(cell.text()) == budget['transmit_power_dbm']
        assert ('单阵元' in cell.toolTip()) == (column == 1)
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QToolTip
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.show()
    QApplication.processEvents()
    cell = table.item(row, 1)
    point = table.visualItemRect(cell).center()
    viewport = table.viewport()
    QApplication.sendEvent(viewport, QHelpEvent(QEvent.Type.ToolTip, point, viewport.mapToGlobal(point)))
    assert QToolTip.text() == cell.data(Qt.ItemDataRole.AccessibleDescriptionRole) == '单阵元发射功率 (dBm)'
    QToolTip.hideText()
    book = load_workbook(export_excel(case, result, tmp_path / '逐项.xlsx'), read_only=True, data_only=True)
    try:
        rows = iter(book['逐项预算'].values)
        col = next(rows).index('发射功率 (dBm)')
        assert [r[col] for r in rows] == [b['transmit_power_dbm'] for b in result.rows[0]['budgets']]
    finally:
        book.close()
