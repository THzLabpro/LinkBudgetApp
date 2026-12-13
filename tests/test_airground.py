import csv
from dataclasses import replace
import hashlib

import pytest
from openpyxl import load_workbook, Workbook

from link_budget_app.airground import load_rf_curve, FrequencyDependentInput, trace
from link_budget_app.link import calculate, evaluate, Requirement, WeatherLayer
from link_budget_app.link_cases import case_from_dict, case_dict, sample_case
from _synthetic_fixtures import incomplete_airground_case
from link_budget_app.link_export import export_excel


def input_curve(path, freqs=(109,111)):
    rows=[('frequency_GHz','value_dBm','point_source','pdf_filename','pdf_sha256','page','figure_or_table','value_type','reading_error_db')]
    rows+= [(f,20+(f-109), 'plot_digitized','test.pdf', '1234'*16, 2,'图2','typ' if f==109 else 'max', .1) for f in freqs]
    if path.suffix=='.xlsx':
        book=Workbook()
        for row in rows:
            book.active.append(row)
        book.save(path)
    else:
        with path.open('w',newline='',encoding='utf-8') as file:
            csv.writer(file).writerows(rows)


@pytest.mark.parametrize('extension',('xlsx','csv'))
def test_curve_metadata_and_outside(extension,tmp_path):
    path=tmp_path/f'power.{extension}'
    input_curve(path)
    curve=load_rf_curve(path,'power')
    assert curve.at(110)==(21.,False)
    assert curve.at(112)==(None,True)
    assert curve.sha256==hashlib.sha256(path.read_bytes()).hexdigest()
    base=sample_case()
    left=replace(base.ends[0],rf={**base.ends[0].rf,'power':curve})
    case=replace(base,ends=(left,base.ends[1]),frequencies_ghz=(109.,110.,111.,112.))
    assert case_from_dict(case_dict(case))==case
    result=calculate(case)
    assert result.best and result.rows[-1]['solution'] is None
    assert ('end0','power','超出曲线范围') in result.rows[-1]['missing']
    output=export_excel(case,result,tmp_path/'report.xlsx')
    book=load_workbook(output,read_only=True)
    try:
        assert any(curve.sha256 in r for r in book['参数来源'].values)
        assert ('max' in list(book['曲线点来源'].values)[-1])
    finally:
        book.close()


def test_bad_curves(tmp_path):
    path=tmp_path/'bad.csv'
    input_curve(path,(110,110))
    with pytest.raises(ValueError,match='同一频率'):
        load_rf_curve(path,'power')
    path.write_text('frequency_GHz,value_dBm\n110,5',encoding='utf-8')
    with pytest.raises(ValueError,match='曲线列缺失'):
        load_rf_curve(path,'power')


def test_bidirectional_advisories_and_nonveto():
    base=sample_case()
    req=base.directions[0]
    up=Requirement({**req.values,'coverage_enabled':trace(1,'-'),'guide_enabled':trace(1,'-')})
    down=Requirement({**req.values,'coverage_enabled':trace(1,'-')})
    case=replace(base,directions=(up,down))
    best=calculate(case).best
    assert best and all(d['overall_status']=='partially_evaluated' for d in best['budgets'])
    new=Requirement({**up.values,'guide_threshold':trace(100.,'dBm')})
    change=calculate(replace(case,directions=(new,down))).best
    assert change['budgets'][0]['guide_detectable'] is False
    assert change['solution']==best['solution']
    assert change['frequency_ghz']==best['frequency_ghz']


def test_incomplete_case_no_invented_margin():
    result=calculate(incomplete_airground_case())
    assert result.best is None
    assert result.rows[0]['budgets'][1]['atmospheric_brightness_k']>0
    assert result.rows[0]['budgets'][0]['link_margin_db'] is None


def test_hydrometeor_layer_overlap_and_extrapolation():
    base=sample_case()
    absent=replace(base,environment=replace(base.environment,rain=WeatherLayer(5,5,1000), fog=WeatherLayer(.1,5,1000)))
    present=replace(base,environment=replace(base.environment,rain=WeatherLayer(5,0,1000), fog=WeatherLayer(.1,0,1000)))
    clear=evaluate(absent,230.)['budgets'][0]
    wet=evaluate(present,230.)['budgets'][0]
    assert clear['rain_loss_db']==clear['fog_loss_db']==0
    assert wet['rain_loss_db']>0 and wet['fog_loss_db']>0
    assert wet['hydrometeor_extrapolation']


def test_single_element_reference_and_p1db():
    base=sample_case()
    end=base.ends[0]
    antenna=replace(end.antenna,kind='phased_array',element_count=256)
    power=FrequencyDependentInput('dBm',single=trace(10.,'dBm'))
    end=replace(end,antenna=antenna,power_mode='per_element',use_p1db=True,
                rf={**end.rf,'power':power},values={**end.values,'backoff':trace(3.,'dB')})
    delta=evaluate(replace(base,ends=(end,base.ends[1])),110.)['budgets'][0]
    assert delta['transmit_power_dbm']==7.
    assert delta['power_mode']=='per_element'
