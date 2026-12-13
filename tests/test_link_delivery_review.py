from dataclasses import replace
import csv
from hashlib import sha256
import json
from pathlib import Path

import pytest
from openpyxl import load_workbook

from link_budget_app.airground import CurvePoint, FrequencyDependentInput, trace
from link_budget_app.cli import main
from link_budget_app.device_profiles import eh_8010fx_profile
from link_budget_app.link import Requirement, _distance, _profile, calculate, evaluate, put
from link_budget_app.link_cases import load_case, sample_case, save_case, synthetic_case, thz_220ghz_case
from _synthetic_fixtures import incomplete_airground_case
from link_budget_app.link_export import export_excel, export_scan_bundle, budget_value, BUDGET_FIELDS
from link_budget_app.link_scan import ScanSpec, scan_case
from link_budget_app.station_weather import prepare_case_inputs


@pytest.fixture
def base():
    return replace(sample_case(), frequencies_ghz=(110.,))


def test_golden_margin_and_alignment(base):
    budget = calculate(base).best['budgets'][0]
    assert [budget[k] for k in ('link_margin_db','transmit_eirp_dbm','fspl_db')] == pytest.approx(
        [46.0643933274, 73.7975, 147.2550], abs=5e-5)
    budgets = calculate(synthetic_case()).best['budgets']
    assert all(d['received_power_dbm']-d['received_power_at_receiver_input_dbm'] == pytest.approx(loss)
               for d, loss in zip(budgets, (1.75, 3.25)))
    incomplete = calculate(incomplete_airground_case()).rows[0]
    assert all(b['link_margin_db'] is None for b in incomplete['budgets'])
    assert incomplete['budgets'][1]['atmospheric_brightness_k'] > 0
    thz220 = calculate(thz_220ghz_case()).best
    assert thz220 is not None and thz220['weaker_margin_db'] > 0


def test_weaker_direction_and_unranked_when_one_side_missing(base):
    case = replace(base, directions=base.directions*2)
    row = calculate(case).best
    assert row['weaker_direction'] == 'B→A'
    assert row['weaker_margin_db'] == row['budgets'][1]['link_margin_db']
    a, b = case.ends
    result = calculate(replace(case, ends=(replace(a, rf={k:v for k,v in a.rf.items() if k!='rx_feed_loss'}), b)))
    assert result.best is None
    forward, reverse = result.rows[0]['budgets']
    assert forward['link_margin_db'] is not None and reverse['link_margin_db'] is None
    assert reverse['received_power_dbm'] is not None and reverse['received_power_at_receiver_input_dbm'] is None
    assert ('end0','rx_feed_loss','') in result.rows[0]['missing']


def test_device_end_b_and_integer_element_count(base):
    two = replace(base, directions=base.directions*2, objective='device', device_end=1)
    result = calculate(two).best
    assert result['budgets'][1]['transmit_power_dbm'] == pytest.approx(result['solution'])
    assert result['budgets'][1]['link_margin_db'] == pytest.approx(0., abs=1e-8)
    assert calculate(replace(two, target_margin_db=90.)).rows[0]['reason'] == '另一方向达不到目标余量'
    a,b = base.ends
    a = replace(a, antenna=replace(a.antenna, kind='phased_array', element_count=1, element_gain_dbi=4.))
    case = replace(base, ends=(a,b), objective='device', device_field='element_count', target_margin_db=8.)
    row = calculate(case).best
    count = row['solution']
    assert isinstance(count, int) and count > 1
    assert row['weaker_margin_db'] >= case.target_margin_db
    prior = replace(base, ends=(replace(a, antenna=replace(a.antenna, element_count=count-1)), b))
    assert calculate(prior).best['weaker_margin_db'] < case.target_margin_db
    assert calculate(replace(case, target_margin_db=200.)).rows[0]['reason'] == '搜索范围内未达到目标'


def test_directional_rate_search_and_profile_minimum(base):
    values = base.directions[0].values
    for key, number in [('bits_per_symbol',2),('phy_efficiency',.8),('bandwidth_factor',1.2)]:
        values = put(values,key,number,'')
    def direction(rates):
        return Requirement(values,tuple(Requirement(put(values,'rate_mbps',r,'Mbps')) for r in rates))
    case = replace(base, directions=(direction((100.,200.)),direction((300.,500.))), objective='rate')
    row = calculate(case).best
    assert [b['rate_mbps'] for b in row['budgets']] == [200.,500.]
    assert row['solution'] == 200.
    a,b = case.ends
    a = replace(a, rf={k:v for k,v in a.rf.items() if k!='power'})
    missing = calculate(replace(case, ends=(a,b)))
    assert missing.rows[0]['reason'] == '待填输入'
    profiles = tuple(eh_8010fx_profile().profiles)
    receiver = replace(b, rate_profiles=profiles)
    selection = _profile(receiver, 73., 6000., set(), 'end1')
    assert selection.capacity_mbps == min(p.capacity_mbps for p in profiles if p.supports_frequency(73.) and p.capacity_mbps >= 6000.)


def test_maximum_distance_limit_mode_and_nonmonotonic_search(base, monkeypatch):
    case = replace(base, objective='distance', distance_limit_km=.1)
    assert calculate(case).rows[0]['reason'] == '搜索上限仍满足目标余量'
    incomplete = incomplete_airground_case()
    case = replace(incomplete, objective='distance', distance_limit_km=.1)
    with pytest.raises(ValueError, match='上限须大于'):
        calculate(case)
    slant = replace(base, environment=replace(base.environment, use_coordinates=True, distance_mode='slant'),
                    objective='distance', distance_limit_km=20., target_margin_db=40.)
    row = calculate(slant).best
    assert row['solution'] == pytest.approx(row['budgets'][0]['distance_m']/1000., abs=1e-3)
    assert row['residual_db'] == pytest.approx(0., abs=5e-8)
    assert slant.environment.use_coordinates
    def trial(_, frequency, *, distance_km):
        return {'weaker_margin_db':-(distance_km-1)*(distance_km-4)*(distance_km-8)}
    monkeypatch.setattr('link_budget_app.link.evaluate', trial)
    far = _distance(replace(base, objective='distance', distance_limit_km=15.), 110.)
    assert far['solution'] == pytest.approx(8., abs=1e-7)


def test_scan_all_axes_limit_and_cancel(base):
    spec = ScanSpec(distance_km=(3.,5.), height_b_m=(2.,20.), pointing_a_deg=(0.,.1), pointing_b_deg=(0.,.2))
    scan = scan_case(base, spec)
    assert scan.points == 16 and len(scan.rows) == 16
    assert {row['height_b_m'] for row in scan.rows} == {2.,20.}
    assert {row['pointing_b_deg'] for row in scan.rows} == {0.,.2}
    assert scan.best['solution'] == min(row['solution'] for row in scan.rows)
    with pytest.raises(ValueError, match='25 万'):
        scan_case(base, ScanSpec(diameter_a_m=tuple(range(1,502)), diameter_b_m=tuple(range(1,502))))
    with pytest.raises(InterruptedError, match='取消'):
        scan_case(base, spec, cancel=lambda:True)
    with pytest.raises(ValueError, match='海拔') as error:
        scan_case(replace(base, ends=(replace(base.ends[0], values={}),base.ends[1])), spec)
    assert 'height_msl' not in str(error.value)


def test_workbook_provenance_and_scan(tmp_path, base):
    case = replace(base, objective='device')
    result = calculate(case)
    spec = ScanSpec()
    scan = scan_case(case,spec)
    filename = export_excel(case,result,tmp_path/'核对.xlsx',scan)
    with filename.open('rb') as stream:
        book = load_workbook(stream, read_only=True, data_only=True)
        budget = list(book['逐项预算'].values)
        from openpyxl.utils import get_column_letter
        columns = {header:i for i,header in enumerate(budget[0])}
        for key,label in BUDGET_FIELDS:
            assert budget[1][columns[label]] == pytest.approx(budget_value(result.best['budgets'][0], key))
        for header in ('频率 (GHz)', '速率 (Mbps)', '调制方式', '路径长度（斜距）(m)', '地表距离 (m)'):
            assert header in columns, get_column_letter(len(columns))
        sources = list(book['参数来源'].values)[1:]
        derived = [r for r in sources if r[1]=='A 端发射功率']
        assert len(derived) == 1 and derived[0][3] == pytest.approx(result.best['solution'])
        assert derived[0][5:7] == ('反推结果','推导')
        assert not any(r[:2] == ('B 端','发射功率') for r in sources)
        assert 'A 端发射功率 (dBm)' in list(book['频率汇总'].values)[0]
        assert any('扫描' in row[0] for row in list(book['计算假设'].values)[1:])
        assert '等效损耗 (dB)' in list(book['扫描摘要'].values)[0]
        assert list(book['低谷'].values)[0][0] == '距离 (km)'
        book.close()
    out = export_scan_bundle(case,result,scan,spec,tmp_path/'bundle')
    with (out/'valleys.csv').open(encoding='utf-8-sig') as file:
        assert next(csv.reader(file))[0] == '距离 (km)'
    manifest = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['points'] == scan.points
    assert all(item['sha256'] == sha256((out/item['path']).read_bytes()).hexdigest() for item in manifest['files'])


@pytest.mark.parametrize('raw', ['[]', '{', '{"schema_version":"4"}', '{"schema_version":4}'])
def test_bad_cli_json_is_chinese(raw, tmp_path, capsys):
    path = tmp_path/'bad.json'
    path.write_text(raw,encoding='utf-8')
    with pytest.raises(SystemExit) as error:
        main(['--case',str(path)])
    output = capsys.readouterr().err
    assert error.value.code == 2 and '方案' in output and 'Traceback' not in output


def test_cli_options_export_and_case_round_trip(tmp_path, base):
    a,b = base.ends
    b = replace(b, rate_profiles=tuple(eh_8010fx_profile().profiles), rate_profile_name='验收规格表',
                antenna_gain_points=((108.,22.),(111.,23.)), gain_curve_filename='增益.csv', gain_curve_sha256='a'*64)
    points = tuple(CurvePoint(f, 5., 'spec_table', '来源.pdf', 'b'*64, 1, '表1', 'typ', .5) for f in (109.,111.))
    b = replace(b, rf={**b.rf, 'nf':FrequencyDependentInput('dB', points=points, source='验收曲线', filename='曲线.csv', sha256='a'*64)})
    req = replace(base.directions[0], rate_options=(base.directions[0],))
    original = replace(base, ends=(a,b), directions=(req,))
    spec = ScanSpec(distance_km=[3.,5.], equivalent_loss=False)
    source = save_case(tmp_path/'输入.json',original,spec)
    assert load_case(source,with_scan=True) == (original,spec)
    out = tmp_path/'输出.json'
    workbook = tmp_path/'输出.xlsx'
    assert main(['--case',str(source),'--objective','device','--direction','single','--frequency','109:111:1',
                 '--target-margin','4','--unknown','power','--device-end','A','--distance-limit','50',
                 '--save-case',str(out),'--excel',str(workbook)]) == 0
    case, saved = load_case(out,with_scan=True)
    assert (case.objective,case.frequencies_ghz,case.device_field,case.target_margin_db,case.device_end,case.distance_limit_km) == ('device',(109.,110.,111.),'power',4.,0,50.)
    assert saved == spec and len(case.directions) == 1
    book = load_workbook(workbook, read_only=True)
    assert '扫描摘要' in book.sheetnames and len(list(book['扫描摘要'].values)) == 3
    book.close()
    synthetic = tmp_path/'合成.json'
    assert main(['--preset','synthetic','--save-case',str(synthetic)]) == 0
    assert load_case(synthetic) == synthetic_case()


def test_aircraft_ground_budget_and_workbook_round_trip(tmp_path):
    case = synthetic_case()
    station, aircraft = case.ends
    aircraft = replace(aircraft, platform='air', values={
        **aircraft.values, 'height_msl': replace(aircraft.values['height_msl'], value=1200., manual_override=True),
    })
    env = replace(case.environment, atmosphere_model='p835_7', upper_extension='p835_7',
                  reference_comparison='global', inputs={k: case.environment.inputs[k]
                  for k in ('distance_km', 'ground_brightness')})
    case = replace(case, ends=(station, aircraft), environment=env, frequencies_ghz=(73., 83.))
    result = calculate(case)
    assert result.best and all(len(row['budgets']) == 2 for row in result.rows)
    source = save_case(tmp_path / '地面站与飞机.json', case)
    reopened = load_case(source)
    assert reopened == prepare_case_inputs(case)
    assert reopened.ends == case.ends and calculate(reopened).rows == result.rows
    # The platform icon alone must not change propagation or radio performance.
    same_heights = replace(case, ends=(station, replace(aircraft, platform='ground')))
    assert calculate(same_heights).rows == result.rows
    book = load_workbook(export_excel(case, result, tmp_path / '双向预算.xlsx'), read_only=True, data_only=True)
    try:
        summary_header = next(book['频率汇总'].values)
        assert len(summary_header) == len(set(summary_header))
        header, *data = book['逐项预算'].values
        assert len(data) == 4
        for row, expected in zip(data, (d for point in result.rows for d in point['budgets'])):
            assert tuple(row[:2]) == (expected['frequency_ghz'], expected['direction'])
            cells = dict(zip(header, row))
            feed = 1.75 if expected['direction'] == 'A→B' else 3.25
            rx_input = cells['天线口面接收功率 (dBm)'] - feed
            assert cells['接收机输入功率 (dBm)'] == pytest.approx(rx_input, abs=1e-10)
            margin = rx_input - cells['噪声功率 (dBm)'] - cells['所需信噪比 SNR (dB)']
            assert cells['余量 (dB)'] == pytest.approx(margin, abs=1e-10)
            assert expected['link_margin_db'] == pytest.approx(margin, abs=1e-10)
    finally:
        book.close()


def test_excel_only_does_not_add_a_scan(tmp_path):
    case = replace(synthetic_case(), frequencies_ghz=(73., 83.))
    saved = save_case(tmp_path / '普通双向.json', case)
    expected = export_excel(case, calculate(case), tmp_path / '窗口预算.xlsx')
    actual = tmp_path / '命令行预算.xlsx'
    assert main(['--case', str(saved), '--excel', str(actual)]) == 0

    def contents(path):
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            return {sheet.title: list(sheet.values) for sheet in book}
        finally:
            book.close()

    assert contents(actual) == contents(expected)
    bundle = tmp_path / '显式结果包'
    assert main(['--case', str(saved), '--bundle', str(bundle)]) == 0
    assert json.loads((bundle / 'manifest.json').read_text(encoding='utf-8'))['points'] == 2
