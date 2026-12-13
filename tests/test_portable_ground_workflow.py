"""Portable manual-backed devices and fixed-site UI/CLI regression cases."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import pytest
from openpyxl import load_workbook
from PySide6.QtWidgets import QApplication, QInputDialog

from link_budget_app.airground import FrequencyDependentInput, UserCurvePoint, load_rf_curve, trace
from link_budget_app.cli import main as cli
from link_budget_app.device_library import copy_to_end, load_device
from link_budget_app.device_profiles import E_BANDS
from link_budget_app.library_store import initialize_library
from link_budget_app.link import _gain, calculate, put
from link_budget_app.link_cases import case_dict, eband_case, load_case, sample_case, save_case, synthetic_case
from link_budget_app.link_export import export_excel
from link_budget_app.link_gui import MainWindow
from link_budget_app.link_scan import ScanSpec, scan_case
from link_budget_app.scan_axes import LEGACY_PATHS, ScanAxis, available_axes, validate_scan

DEVICE = Path(__file__).resolve().parents[1]/'link_budget_app'/'data'/'devices'/'EH-8010FX.json'

def device_json(path, kind, fields, **extra):
    raw = dict(schema_version=1, type=kind, name=path.stem, manual={'filename':'test.pdf','page':2},
               bands_ghz=[[71,76],[81,86]], fields=fields, **extra)
    path.write_text(json.dumps(raw,ensure_ascii=False),encoding='utf-8')
    return load_device(path)

@pytest.fixture
def window(tmp_path,monkeypatch):
    monkeypatch.setenv('LINK_BUDGET_CONFIG_DIR',str(tmp_path))
    app = QApplication.instance() or QApplication([])
    win = MainWindow(synthetic_case())
    yield win
    win._unsaved = False
    win.close()
    win.deleteLater()
    app.processEvents()

def test_radio_band_gap_and_mixed_receiver(window,tmp_path,monkeypatch,capsys):
    device = load_device(DEVICE)
    assert len(device.profiles)==25 and all(row.bands_ghz==E_BANDS for row in device.profiles)
    for f,expected in [(73,True),(78,False),(83,True)]:
        assert all(row.supports_frequency(f)==expected for row in device.profiles)
        assert cli(['--check-device',str(DEVICE),'--frequency',str(f)]) == (0 if expected else 1)
    assert '无适用档' in capsys.readouterr().out
    monkeypatch.setattr(QInputDialog,'getItem',lambda *args,**kwargs:(args[3][0],True))
    window.choose_device(0,'rx')
    case = replace(window.collect(),frequencies_ghz=(73,78,83))
    window.set_case(case,fresh=True)
    assert '71–76、81–86 GHz' in window.editors['ends'][0]['band_hint'].text()
    assert window.fields['end0','rate_profiles'][1].property('requiredMissing')
    assert 'required_snr' in window.editors['requirements']['direction0'] and 'required_snr' not in window.editors['requirements']['direction1']
    result = calculate(case)
    assert [r['solution'] is not None for r in result.rows] == [True,False,True]
    a,b = result.rows[0]['budgets']
    assert a['required_snr_db'] is not None and b['receiver_threshold_dbm'] is not None and b['required_snr_db'] is None
    req = case.directions[0]
    changed = replace(case,directions=(replace(req,values=put(req.values,'extra_loss',2,'dB')),case.directions[1]))
    budgets = calculate(changed).rows[0]['budgets']
    assert budgets[0]['link_margin_db']==pytest.approx(a['link_margin_db']-2) and budgets[1]['link_margin_db']==b['link_margin_db']
    window.finish((case,result,None,None))
    assert '已达标' in window.heading.text()
    high = replace(case,target_margin_db=result.best['solution']+1)
    window.finish((high,calculate(high),None,None))
    assert '未达标' in window.heading.text()
    name=tmp_path/'mix.json'; save_case(name,case)
    assert cli(['--check-case',str(name)])==1
    assert '71–76、81–86' in capsys.readouterr().out

@pytest.mark.parametrize('kind,key,unit', [('antenna','gain','dBi'),('transmitter','power','dBm'),('receiver','nf','dB')])
@pytest.mark.parametrize('manufacturer',[True,False])
def test_device_curve_json_excel(tmp_path,kind,key,unit,manufacturer):
    curve_file = tmp_path/'ground.csv'
    digest = 'a'*64
    cols = 'frequency_GHz,value' + (',point_source,pdf_filename,pdf_sha256,page,figure_or_table,value_type,reading_error_db' if manufacturer else '')
    src = f',spec_table,test.pdf,{digest},3,T2,typ,0.1' if manufacturer else ''
    curve_file.write_text(f'{cols}\n71,6{src}\n76,11{src}\n',encoding='utf-8')
    curve=load_rf_curve(curve_file,key,user_source=None if manufacturer else '台架录入')
    device=device_json(tmp_path/'device.json',kind,{key:asdict(curve)},**({'antenna_kind':'other'} if kind=='antenna' else {}))
    base=synthetic_case(); ends=list(base.ends); index=1 if kind=='receiver' else 0
    ends[index]=copy_to_end(ends[index],device)
    c=replace(base,ends=tuple(ends),frequencies_ghz=(73,83))
    casefile=tmp_path/'ground.json'; save_case(casefile,c)
    device_file=tmp_path/'device.json'; device_file.write_text('{}',encoding='utf-8')
    reopened=load_case(casefile); restored=reopened.ends[index].rf[key]
    assert restored.at(73)==(8,False) and restored.at(83)==(None,True) and restored==curve
    res=calculate(reopened); assert res.best['frequency_ghz']==73 and res.rows[-1]['solution'] is None
    book=load_workbook(export_excel(reopened,res,tmp_path/'ground.xlsx'),read_only=True)
    try:
        points=list(book['曲线点来源'].values)[1:]
        sources=list(book['参数来源'].values)
        curve_rows=[r for r in sources[1:] if r[2]=='曲线']
        assert len(points)==2 and len(curve_rows)==1
        assert curve_rows[0][8:10]==('ground.csv',sha256(curve_file.read_bytes()).hexdigest())
        if manufacturer:
            assert all(digest in row and 'test.pdf' in row and 'T2' in row and 'typ' in row and 0.1 in row for row in points)
        else:
            assert curve_rows[0][5]=='台架录入' and all('用户曲线' in row for row in points) and digest not in str(points)
        assert '设备库' in str(list(book['参数来源'].values))
    finally:
        book.close()

def test_legacy_axes_roundtrip_and_active_validation(window,tmp_path):
    base=replace(synthetic_case(),frequencies_ghz=(73,))
    old={'distance_km':[2,3],'diameter_a_m':[.2,.3],'height_b_m':[3,4],'sync_diameter':True,'equivalent_loss':True}
    source=tmp_path/'old.json'; source.write_text(json.dumps({**case_dict(base),'schema_version':4,'scan':old}),encoding='utf-8')
    c,spec=load_case(source,with_scan=True); original=scan_case(c,spec)
    assert original.points==8 and all(row['diameter_a_m']==row['diameter_b_m'] for row in original.rows)
    window.set_case(c,spec,fresh=True)
    assert len(window.editors['scan']['axes'])==2 and window.editors['scan']['fixed']
    target=tmp_path/'new.json'; save_case(target,window.collect(),window.collect_scan())
    c2,spec2=load_case(target,with_scan=True)
    assert spec2.axes==spec.axes and scan_case(c2,spec2).rows==original.rows
    assert cli(['--check-case',str(target)])==0
    invalid=replace(c2,objective='distance'); bad=ScanSpec(distance_km=(2,3),equivalent_loss=False)
    with pytest.raises(ValueError,match='当前模式不适用'):
        validate_scan(invalid,bad)
    save_case(target,invalid,bad)
    with pytest.raises(SystemExit) as exc:
        cli(['--check-case',str(target)])
    assert exc.value.code==2

def test_axis_graph_selection_export_and_targets(window,tmp_path):
    c=replace(synthetic_case(),frequencies_ghz=(73,)); s=ScanSpec(distance_km=(2,3,4),equivalent_loss=False)
    sweep=scan_case(c,s); window.set_case(c,s,fresh=True); window.finish((c,calculate(c),sweep,s))
    for index,d in enumerate((2,3,4)):
        window.summary.setCurrentCell(index,0)
        assert window.plot.x_label=='距离 (km)' and window.plot.selected_x==d and window.plot.target_margin==c.target_margin_db
        assert window.selected_budget['budgets'][0]['surface_distance_m']==pytest.approx(d*1000)
        chart = {label: values[index] for label, _, values in window.plot.lines}
        assert chart == {b['direction']: b['link_margin_db'] for b in window.selected_budget['budgets']}
    c=replace(c,frequencies_ghz=(72,73,74))
    for obj,base,unit in [('margin',c,'dB'),('device',c,'dBm'),('rate',eband_case(),'Mbps'),('distance',c,'km')]:
        trial=replace(base,objective=obj,frequencies_ghz=c.frequencies_ghz)
        res=calculate(trial); window.set_case(trial,fresh=True); window.finish((trial,res,None,None)); window.summary.setCurrentCell(1,0)
        assert unit in window.plot.quantity and window.plot.selected_x==73
        assert (window.plot.target_margin is not None)==(obj=='margin')
        if obj=='margin': assert len(window.plot.lines)==2
    rain=ScanAxis('environment.rain.intensity','mm/h',(0,1)); spec=ScanSpec(axes=(rain,))
    sweep=scan_case(c,spec); book=load_workbook(export_excel(c,calculate(c),tmp_path/'sweep.xlsx',sweep),read_only=True)
    try:
        rows=list(book['扫描摘要'].values); col=rows[0].index('雨强 (mm/h)'); assert [r[col] for r in rows[1:]]==[0,1]
    finally: book.close()

def test_direct_references_and_auto_edit_count(window):
    c=synthetic_case(); a,b=c.ends
    w=replace(c,ends=(replace(a,power_mode='eirp',values=put(a.values,'eirp',40,'dBm')),replace(b,receive_mode='gt',values=put(b.values,'gt',10,'dB/K'))))
    window.set_case(w,fresh=True); assert window.collect()==w
    assert ('end0','eirp') in window.fields and ('end1','gt') in window.fields
    ref=replace(a,values=put(put(a.values,'reference_gain',30,'dBi'),'reference_frequency',73,'GHz'))
    flat=replace(a,antenna=replace(a.antenna,kind='other',fixed_gain_dbi=30))
    for e,expected in [(ref, (30.,36.020599913279625)),(flat,(30.,30.))]:
        window.set_case(replace(c,ends=(e,b)),fresh=True)
        restored=window.collect().ends[0]
        assert [_gain(restored,f,'end0',set()) for f in (73,146)]==pytest.approx(expected)
    manual=replace(b.values['feed_temperature'],manual_override=True)
    window.set_case(replace(c,ends=(a,replace(b,values={**b.values,'feed_temperature':manual}))),fresh=True)
    assert any('已手改 1 项' in heading.text() for heading,_ in window.auto_sections)

def test_no_template_or_device_overwrite_on_second_start(tmp_path):
    old,root=tmp_path/'legacy',tmp_path/'library'; old.mkdir(); root.mkdir()
    (root/'mine.json').write_bytes(b'private device')
    for name in ('weather_templates.json','link_templates.json'):
        (old/name).write_bytes(b'[]'); (root/name).write_bytes(b'[ ]')
    initialize_library(root,old)
    def inventory(): return {p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()}
    first=inventory(); initialize_library(root,old); assert first==inventory()
    assert (root/'mine.json').read_bytes()==b'private device' and (root/'weather_templates.json').read_bytes()==b'[ ]'
    assert len(list(root.glob('*.旧版-*.json')))==2


def test_custom_weather_keeps_selector_alive_until_popup_closes(window):
    from PySide6.QtWidgets import QComboBox
    from shiboken6 import isValid
    from link_budget_app.models import WeatherTemplate
    from link_budget_app.weather import save_custom_weather

    save_custom_weather([WeatherTemplate('本地干燥', 12, 20, 0, 0, 1000)])
    window.set_case(synthetic_case(), fresh=True)
    selector = next(box for box in window.pages[1].findChildren(QComboBox) if box.findData('本地干燥') >= 0)
    index = selector.findData('本地干燥')
    selector.setCurrentIndex(index)
    selector.activated.emit(index)
    assert isValid(selector), 'Qt must finish handling the current popup event before the widget is destroyed'
    QApplication.processEvents()
    assert window.case.environment.weather_name == 'custom:本地干燥'


def test_small_result_headers_and_modulation_template_fit(window):
    from PySide6.QtWidgets import QFormLayout, QPushButton
    from PySide6.QtCore import Qt

    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.resize(1280, 720)
    window.show()
    c = replace(synthetic_case(), objective='distance', frequencies_ghz=(73.,), distance_limit_km=20.)
    window.set_case(c, fresh=True)
    window.finish((c, calculate(c), None, None))
    QApplication.processEvents()
    table = window.summary
    for j in range(table.columnCount()):
        caption = table.horizontalHeaderItem(j).text()
        width = table.columnWidth(j)
        assert all(table.fontMetrics().horizontalAdvance(line) + 10 <= width for line in caption.splitlines()), caption
    page = window.pages[2].widget()
    form = page.findChild(QFormLayout)
    modulation = window.editors['requirements']['direction0']['modulation']
    for row in range(form.rowCount()):
        field = form.itemAt(row, QFormLayout.ItemRole.FieldRole)
        if field and field.layout() and field.layout().indexOf(modulation) >= 0:
            assert any(isinstance(field.layout().itemAt(i).widget(), QPushButton) and
                       field.layout().itemAt(i).widget().text() == '调制模板' for i in range(field.layout().count()))
            break
    else:
        pytest.fail('调制模板应与调制编码位于同一行')


def test_manual_weather_is_identified_after_reopen(window, tmp_path):
    window.apply_weather('中雨')
    panel = window.editors['environment']
    rain = panel['rain_intensity'].edit
    rain.setText('3.25')
    rain.textEdited.emit('3.25')
    window.refresh_inputs()
    assert panel['weather_caption'].text() == '自定义'
    assert panel['weather'].group.checkedButton() is None
    path = tmp_path/'手改天气.json'
    save_case(path, window.collect())
    window.set_case(load_case(path), fresh=True)
    window.refresh_inputs()
    assert window.editors['environment']['weather_caption'].text() == '自定义'
    assert window.case.environment.rain.intensity == 3.25


def test_paste_in_sensitivity_editor_keeps_disjoint_bands(window):
    from PySide6.QtWidgets import QDialog
    from link_budget_app.device_profiles import PROFILE_COLUMNS
    from link_budget_app.profile_editor import ProfileEditor

    radio = load_device(DEVICE)
    end = copy_to_end(synthetic_case().ends[1], radio)
    dialog = ProfileEditor(end, window)
    threshold_column = PROFILE_COLUMNS.index('receiver_threshold_dBm')
    dialog.table.setCurrentCell(0, threshold_column)
    dialog.table.paste('-67.25')
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted, dialog.error.text()
    assert len(dialog.profile.profiles) == len(radio.profiles)
    row = dialog.profile.profiles[0]
    assert row.receiver_threshold_dbm == -67.25
    assert [row.supports_frequency(f) for f in (73, 78, 83)] == [True, False, True]
    assert dialog.profile.profiles[1] == radio.profiles[1]


def test_portable_manual_examples(tmp_path):
    manual = DEVICE.with_name('录入说明.md')
    assert manual.read_bytes() == (DEVICE.parents[3] / '设备库' / manual.name).read_bytes()
    text = manual.read_text(encoding='utf-8')
    examples = [json.loads(section.split('~~~', 1)[0]) for section in text.split('~~~json\n')[1:]]
    devices = [example for example in examples if 'type' in example]
    assert {example['type'] for example in devices} == {'antenna', 'transmitter', 'receiver'}
    assert load_device(DEVICE).kind == 'radio'
    for example in devices:
        path = tmp_path / (example['name'] + '.json')
        path.write_text(json.dumps(example, ensure_ascii=False), encoding='utf-8')
        assert cli(['--check-device', str(path), '--frequency', '73,83']) == 0
        assert cli(['--check-device', str(path), '--frequency', '78']) == 1

    curve = next(example['fields']['nf'] for example in devices if example['type'] == 'receiver')
    csv = tmp_path / curve['filename']
    csv.write_bytes(text.split('~~~csv\n')[1].split('~~~', 1)[0].encode('utf-8'))
    parsed = load_rf_curve(csv, 'nf', user_source=curve['source'])
    assert parsed.sha256 == curve['sha256'] and [asdict(p) for p in parsed.points] == curve['points']

    path = tmp_path / '双向方案.json'
    assert cli(['--preset', 'synthetic', '--save-case', str(path)]) == 0
    base = json.loads(path.read_text(encoding='utf-8'))
    base['scan'] = next(example for example in examples if 'axes' in example)
    settings = [example for example in examples if 'manual_override' in example]
    assert {item['manual_override'] for item in settings} == {False, True}
    for item in settings:
        base['case']['ends'][1]['values']['feed_temperature'] = item
        path.write_text(json.dumps(base, ensure_ascii=False), encoding='utf-8')
        assert cli(['--check-case', str(path)]) == 0
        case, axes = load_case(path, with_scan=True)
        assert case.ends[1].values['feed_temperature'].manual_override is item['manual_override']
        assert len(axes.axes) == 2 and axes.axes[1].linked_paths == ('ends.1.antenna.diameter_m',)


def test_optional_check_rows_round_trip(window, tmp_path):
    from PySide6.QtWidgets import QLabel
    from link_budget_app.link import value

    window.tabs.setCurrentIndex(2)
    page = window.tabs.currentWidget()
    headings = [label for label in page.findChildren(QLabel) if label.text().split('  ')[0] == '空地项目检查']
    assert len(headings) == 2 and all(label.toolTip() for label in headings)
    for key, flag, caption, entered in (
        ('coverage', 'coverage_enabled', '波束要覆盖的角度 (°)', '12.5'),
        ('guide_threshold', 'guide_enabled', '导引信号检测门限 (dBm)', '-42.5'),
    ):
        reqs = window.editors['requirements']
        assert key not in reqs['direction0'] and key not in reqs['direction1']
        checkbox = reqs[0, flag]
        assert checkbox.text() == caption and checkbox.toolTip()
        checkbox.click()
        QApplication.processEvents()
        reqs = window.editors['requirements']
        editor = reqs['direction0'][key].edit
        assert key not in reqs['direction1']
        assert editor.accessibleName().startswith('A→B ')
        editor.setText(entered)
        typed = window.collect().directions[0].values[key]
        assert typed.manual_override is True and typed.source == '用户录入'
        reqs[0, flag].click()
        QApplication.processEvents()
        assert key not in window.editors['requirements']['direction0']
        window.editors['requirements'][0, flag].click()
        QApplication.processEvents()
        assert window.editors['requirements']['direction0'][key].edit.text() == entered
    saved = save_case(tmp_path / '另存.json', window.collect())
    window.set_case(load_case(saved), fresh=True)
    a, b = window.collect().directions
    assert value(a.values, 'coverage') == 12.5 and value(a.values, 'guide_threshold') == -42.5
    assert all(value(a.values, flag) and not value(b.values, flag) for flag in ('coverage_enabled','guide_enabled'))


def test_automatic_refresh_keeps_source_and_notifies_dependents():
    from link_budget_app.link_gui import TraceEdit

    app = QApplication.instance() or QApplication([])
    first = trace(10., 'K', '自动温度', 'derived', manual_override=False)
    editor = TraceEdit(first)
    observed = []
    editor.edit.textChanged.connect(observed.append)
    updated = replace(first, value=12.)
    editor.show_automatic(updated)
    assert observed == ['12'] and editor.get() == updated
    editor.edit.setText('13')
    assert editor.get().value == 13. and editor.get().manual_override is True
    editor.show_automatic(first)
    assert editor.get().value == 13.
    editor.deleteLater()
    app.processEvents()


def ground_link_26():
    base = sample_case()
    ends = tuple(replace(end, rf={**end.rf, 'power': scalar_rf(-4., 'dBm')}) for end in base.ends)
    return replace(base, ends=ends, frequencies_ghz=(26.,), target_margin_db=3.)


def scalar_rf(number, unit):
    return FrequencyDependentInput(unit, single=trace(number, unit, '地面测试', 'synthetic'))


@pytest.mark.parametrize('storage', ['values', 'rf', 'curve'])
def test_direct_eirp_inverse_roundtrip(storage):
    base = ground_link_26()
    tx, rx = base.ends
    values = put(tx.values, 'eirp', 40. if storage == 'values' else -20., 'dBm')
    radio = dict(tx.rf)
    if storage == 'rf':
        radio['eirp'] = scalar_rf(40., 'dBm')
    elif storage == 'curve':
        radio['eirp'] = FrequencyDependentInput('dBm', points=(UserCurvePoint(25., 39.), UserCurvePoint(27., 41.)),
                                                curve_source='user', source='测试曲线', filename='eirp.csv', sha256='1'*64)
    tx = replace(tx, power_mode='eirp', rf=radio, values=values)
    original = replace(base, ends=(tx, rx))
    before = case_dict(original)
    assert calculate(original).best['solution'] == pytest.approx(14.226211631756, rel=0, abs=1e-6)
    row = calculate(replace(original, objective='device', device_field='eirp')).best
    assert row['solution'] == pytest.approx(28.773788368244, rel=0, abs=1e-6)
    assert row['budgets'][0]['transmit_eirp_dbm'] == pytest.approx(row['solution'], abs=1e-9)
    assert abs(row['residual_db']) < 1e-6
    # Write back independently of the solver's own device-replacement helper.
    if storage == 'values':
        tx = replace(tx, values=put(tx.values, 'eirp', row['solution'], 'dBm'))
    else:
        tx = replace(tx, rf={**tx.rf, 'eirp': scalar_rf(row['solution'], 'dBm')})
    assert calculate(replace(base, ends=(tx, rx))).best['solution'] == pytest.approx(3., rel=0, abs=1e-6)
    assert case_dict(original) == before


def test_measured_gain_diameter_choices(window):
    base = ground_link_26()
    tx, rx = base.ends
    tx = replace(tx, rf={**tx.rf, 'gain': scalar_rf(40., 'dBi')})
    case = replace(base, ends=(tx, rx), objective='device')
    window.set_case(case, fresh=True)
    assert 'diameter_m' not in window.editors['requirements']['device_field'].keys
    point = replace(tx, values=put(tx.values, 'pointing_error_deg', .05, '°'))
    assert 'diameter_m' in window.device_choices((point, rx), 1)[0]
    assert 'diameter_m' in available_axes_for_end(replace(base, ends=(point, rx)), 0)
    def margin_at_size(end, diameter):
        resized = replace(end, antenna=replace(end.antenna, diameter_m=diameter))
        return calculate(replace(base, ends=(resized, rx))).best['solution']
    assert margin_at_size(point, .1) > margin_at_size(point, 1.)
    explicit = replace(point, values=put(point.values, 'beamwidth_deg', 2., '°'))
    assert 'diameter_m' not in window.device_choices((explicit, rx), 1)[0]
    assert margin_at_size(explicit, .1) == margin_at_size(explicit, 1.)
    gt = replace(rx, receive_mode='gt')
    assert 'diameter_m' not in window.device_choices((tx, gt), 1).get(1, {})
    array = replace(tx, antenna=replace(tx.antenna, kind='phased_array'), power_mode='per_element')
    assert 'element_count' in window.device_choices((array, rx), 1)[0]
    array_case = replace(base, ends=(array, rx), target_margin_db=15.)
    solved = calculate(replace(array_case, objective='device', device_field='element_count')).best
    assert solved['solution'] == 4 and solved['weaker_margin_db'] >= 15.
    smaller = replace(array, antenna=replace(array.antenna, element_count=3))
    assert calculate(replace(array_case, ends=(smaller, rx))).best['solution'] < 15.


def available_axes_for_end(case, index):
    prefix = f'ends.{index}.antenna.'
    return {path.removeprefix(prefix) for path in available_axes(case, False) if path.startswith(prefix)}


def test_measured_gain_diameter_is_unidentifiable(tmp_path, capsys):
    base = ground_link_26()
    tx, rx = base.ends
    tx = replace(tx, rf={**tx.rf, 'gain': scalar_rf(40., 'dBi')})
    for size in (.1, 1.):
        forward = replace(tx, antenna=replace(tx.antenna, diameter_m=size))
        assert calculate(replace(base, ends=(forward, rx))).best['solution'] == pytest.approx(9.226211631756, rel=0, abs=1e-6)
    case = replace(base, ends=(tx, rx), objective='device', device_field='diameter_m')
    with pytest.raises(ValueError, match='口径'):
        calculate(case)
    file = tmp_path/'fixed-gain.json'
    file.write_text(json.dumps(case_dict(case)), encoding='utf-8')
    for flag in ('--check-case', '--case'):
        with pytest.raises(SystemExit) as exc:
            cli([flag, str(file)])
        assert exc.value.code == 2 and '口径' in capsys.readouterr().err


def test_receiver_noise_scan_matches_forward_gui_cli(window, tmp_path):
    base = ground_link_26()
    tx, rx = base.ends
    tx = replace(tx, power_mode='eirp', rf={**tx.rf, 'eirp': scalar_rf(40., 'dBm')})
    case = replace(base, ends=(tx, rx))
    key = 'ends.1.values.antenna_noise.value'
    axis = ScanAxis(key, 'K', (10., 100.))
    spec = ScanSpec(axes=(axis,), equivalent_loss=False)
    window.set_case(case, ScanSpec(equivalent_loss=False), fresh=True)
    editor = window.editors['scan']['axes'][0][1]
    action = next((a for a in editor.other.menu().actions() if a.text() == 'B 端 · 天线其他噪声'), None)
    assert action is not None
    action.trigger()
    editor.values.setText('10, 100')
    assert window.collect_scan().axes == (axis,)
    saved = save_case(tmp_path/'noise-scan.json', window.collect(), window.collect_scan())
    assert cli(['--check-case', str(saved)]) == 0
    xlsx = tmp_path/'noise-scan.xlsx'
    assert cli(['--case', str(saved), '--excel', str(xlsx)]) == 0
    book = load_workbook(xlsx, read_only=True)
    try:
        headers, *rows = book['扫描摘要'].values
        assert [r[headers.index('B 端 · 天线其他噪声 (K)')] for r in rows] == [10., 100.]
        sweep = scan_case(case, spec).rows
        for (noise, expected), row in zip(((10., 14.226211631756), (100., 13.9503285550994)), sweep, strict=True):
            receiver = replace(rx, values=put(rx.values, 'antenna_noise', noise, 'K'))
            direct = calculate(replace(case, ends=(tx, receiver))).best['solution']
            assert row['solution'] == pytest.approx(direct, rel=0, abs=1e-9)
            assert direct == pytest.approx(expected, rel=0, abs=1e-6)
    finally:
        book.close()
    assert 'ends.0.values.antenna_noise.value' not in available_axes(case, False)
    for mode in ('gt', 'threshold'):
        with pytest.raises(ValueError, match='不适用'):
            validate_scan(replace(case, ends=(tx, replace(rx, receive_mode=mode))), spec)
    with pytest.raises(ValueError, match='不适用'):
        validate_scan(case, replace(spec, equivalent_loss=True))


def test_related_active_receiver_and_transmitter_axes():
    base = ground_link_26()
    tx, rx = base.ends
    direct = replace(tx, power_mode='eirp', rf={**tx.rf, 'eirp': scalar_rf(40., 'dBm')})
    receiver = replace(rx, rf={**rx.rf, 'gain': scalar_rf(40., 'dBi')})
    axes = available_axes(replace(base, ends=(direct, receiver)), False)
    assert {'ends.1.values.feed_temperature.value', 'ends.1.rf.gain.single.value', 'ends.0.rf.eirp.single.value'} <= axes.keys()
    zero_feed = replace(rx, rf={**rx.rf, 'rx_feed_loss': scalar_rf(0., 'dB')})
    assert 'ends.1.values.feed_temperature.value' not in available_axes(replace(base, ends=(tx, zero_feed)), False)
    gt = replace(rx, receive_mode='gt', rf={**rx.rf, 'gt': scalar_rf(8., 'dB/K')})
    axes = available_axes(replace(base, ends=(direct, gt)), False)
    assert 'ends.1.rf.gt.single.value' in axes and 'ends.1.rf.nf.single.value' not in axes
    assert 'ends.1.values.gt.value' not in axes and 'ends.0.values.eirp.value' not in axes
    manual = replace(rx, receive_mode='threshold')
    assert 'directions.0.values.receiver_threshold.value' in available_axes(replace(base, ends=(tx, manual)), False)


@pytest.mark.parametrize('flag', ['--check-case', '--case'])
def test_misspelled_receive_mode_cli(flag, tmp_path, capsys):
    raw = case_dict(ground_link_26())
    raw['case']['ends'][1]['receive_mode'] = 'niose'
    file = tmp_path/'bad-mode.json'
    file.write_text(json.dumps(raw), encoding='utf-8')
    with pytest.raises(SystemExit) as exc:
        cli([flag, str(file)])
    assert exc.value.code == 2
    message = capsys.readouterr().err
    assert 'B 端' in message and '接收' in message


def test_valid_and_legacy_receive_modes(tmp_path):
    from link_budget_app.link_cases import case_from_dict
    raw = case_dict(ground_link_26())
    raw['schema_version'] = 4
    for mode in ('noise', 'gt', 'threshold'):
        raw['case']['ends'][1]['receive_mode'] = mode
        assert case_from_dict(raw).ends[1].receive_mode == mode
    del raw['case']['ends'][1]['receive_mode']
    assert case_from_dict(raw).ends[1].receive_mode == 'noise'
    with pytest.raises(ValueError, match='接收'):
        replace(ground_link_26().ends[1], receive_mode='niose')
