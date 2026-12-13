import json
from dataclasses import replace
from hashlib import sha256
import os
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from link_budget_app.link import calculate
from link_budget_app.link_cases import sample_case
from _synthetic_fixtures import incomplete_airground_case
from link_budget_app.link_export import export_scan_bundle
from link_budget_app.link_gui import MainWindow, TraceEdit
from openpyxl import load_workbook
from link_budget_app.link_scan import ScanSpec, scan_case


def wait_for_result(app, window):
    deadline = time.monotonic() + 15
    while window.job is not None and time.monotonic() < deadline:
        app.processEvents()
        QTest.qWait(15)
    assert window.payload is not None, window.error_banner.text()


def test_single_page_and_missing_jump():
    app = QApplication.instance() or QApplication([])
    win = MainWindow(incomplete_airground_case())
    win.resize(1280, 720)
    win.show()
    try:
        assert [win.tabs.tabText(i).split(' · ')[0] for i in range(win.tabs.count())] == list(win.PAGE_NAMES)
        assert not win._unsaved and win.results.isHidden()
        assert len(win._missing) > 0 and not win.missing_button.isHidden()
        field = win.fields['end1', 'rx_feed_loss'][1]
        assert isinstance(field, TraceEdit) and field.edit.property('requiredMissing') is True
        win._missing_cursor = win._missing.index(('end1', 'rx_feed_loss'))
        win.missing_button.click()
        app.processEvents()
        assert win.tabs.currentIndex() == 0 and field.edit.hasFocus()
        win.run_job()
        wait_for_result(app, win)
        assert not win.results.isHidden() and win.budget.rowCount() > 20
        assert win.pages[0].horizontalScrollBar().maximum() == 0
        assert [win.budget.horizontalHeaderItem(i).text() for i in (1,2)] == ['A→B', 'B→A']
    finally:
        win.close()


def test_live_missing_stale_and_trace():
    app = QApplication.instance() or QApplication([])
    win = MainWindow(sample_case())
    win.show()
    try:
        win.run_job()
        wait_for_result(app, win)
        assert win.file_buttons[2].isEnabled()
        field = win.fields['end0', 'height_msl'][1]
        assert field.get().status == 'synthetic'
        field.edit.setFocus()
        field.edit.selectAll()
        QTest.keyClicks(field.edit, '50')
        QTest.qWait(80)
        assert field.get().source == '用户录入' and field.get().status == 'initial'
        assert field.dot.isHidden()
        assert win.stale_banner.isVisible() and not win.file_buttons[2].isEnabled()
        field.edit.selectAll()
        QTest.keyClick(field.edit, Qt.Key.Key_Backspace)
        QTest.qWait(80)
        assert ('end0', 'height_msl') in win._missing
        assert field.edit.property('requiredMissing') is True
        assert '未保存' in win.windowTitle()
    finally:
        win._unsaved = False
        win.close()


def test_collect_both_ends_and_preserve_reverse_and_coordinates():
    app = QApplication.instance() or QApplication([])
    win = MainWindow(incomplete_airground_case())
    win.show()
    try:
        before = win.collect()
        assert before.environment.use_coordinates and before.environment.distance_mode == 'slant'
        win.select_end(1)
        assert win.collect() == before
        win.flow.group.button(0).click()
        app.processEvents()
        assert len(win.collect().directions) == 1
        win.flow.group.button(1).click()
        app.processEvents()
        assert win.collect().directions[1] == before.directions[1]
        assert win.collect().ends[0].platform == 'ground'
        assert win.collect().ends[1].platform == 'air'
    finally:
        win._unsaved = False
        win.close()


def test_result_bundle_manifest(tmp_path):
    case=sample_case()
    spec=ScanSpec(distance_km=(2.,3.),diameter_a_m=(.2,.3),sync_diameter=True)
    scan=scan_case(case,spec)
    path=export_scan_bundle(case,calculate(case),scan,spec,tmp_path/'bundle')
    manifest=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['points']==12
    for item in manifest['files']:
        content=(path/item['path']).read_bytes()
        assert len(content)==item['bytes']
        assert sha256(content).hexdigest()==item['sha256']
    assert not list(tmp_path.glob('.scan-*'))


def test_saved_scan_runs_and_exports_from_buttons(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    case = sample_case()
    case = replace(case, directions=case.directions * 2)
    spec = ScanSpec(distance_km=(2., 3.), diameter_a_m=(.2, .3), sync_diameter=True)
    win = MainWindow(case, spec)
    win.show()
    assert win.collect() == case
    target = tmp_path / 'test.xlsx'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (str(target), 'xlsx'))
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *a: str(tmp_path))
    try:
        win.run_button.click()
        deadline = time.monotonic() + 15
        while win.job is not None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.01)
        assert win.payload and win.payload[2].points == 12
        win.file_buttons[2].click()
        win.file_buttons[3].click()
        assert next(tmp_path.glob('链路扫描_*/manifest.json')).is_file()
        workbook = load_workbook(target, read_only=True, data_only=True)
        try:
            assert workbook['扫描摘要']['A1'].value == '距离 (km)'
            assert workbook['扫描摘要']['H1'].value == '等效损耗 (dB)'
            assert workbook['逐项预算']['G1'].value == '参考总气压 (hPa)'
        finally:
            workbook.close()
    finally:
        win.close()


def test_bad_input_keeps_live_missing_count_and_persistent_chinese_error():
    app = QApplication.instance() or QApplication([])
    win = MainWindow(sample_case())
    win.show()
    try:
        height = win.fields['end0', 'height_msl'][1].edit
        frequency = win.fields['requirements', 'frequency'][1]
        frequency.setText('NaN')
        height.clear()
        win.refresh_inputs()
        assert {('requirements', 'frequency'), ('end0', 'height_msl')}.issubset(win._missing)
        win.run_button.click()
        assert win.error_banner.isVisible() and '频率' in win.error_banner.text()
        height.setText('2')
        win.refresh_inputs()
        assert ('end0', 'height_msl') not in win._missing and win.error_banner.isVisible()
        assert not win.file_buttons[2].isEnabled()
        frequency.setText('110')
        win.run_button.click()
        wait_for_result(app, win)
        assert not win.error_banner.isVisible() and win.file_buttons[2].isEnabled()
    finally:
        win._unsaved = False
        win.close()


def test_platform_keyboard_and_gain_preview():
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QLineEdit
    from link_budget_app.link import put
    from link_budget_app.link_cases import blank_case, eband_case
    from link_budget_app.link_gui import FocusCombo

    app = QApplication.instance() or QApplication([])
    win = MainWindow(blank_case())
    win.show()
    win.activateWindow()
    app.processEvents()
    try:
        assert win.editors['ends'][0]['platform'].currentData() is None
        win.editors['ends'][0]['platform'].group.button(1).click()
        QTest.qWait(30)
        assert win.collect().ends[0].values['height_msl'].value == 6000
        height = win.fields['end0', 'height_msl'][1]
        height.edit.setFocus()
        app.processEvents()
        height.edit.selectAll()
        QTest.keyClicks(height.edit, '123')
        QTest.keyClick(height.edit, Qt.Key.Key_Return)
        app.processEvents()
        assert isinstance(app.focusWidget(), QLineEdit) and app.focusWidget() is not height.edit
        assert height.dot.focusPolicy() == Qt.FocusPolicy.NoFocus
        win.editors['ends'][0]['platform'].group.button(0).click()
        QTest.qWait(30)
        assert win.collect().ends[0].values['height_msl'].value == 123

        case = sample_case()
        end = case.ends[0]
        values = put(put(end.values, 'reference_gain', 31., 'dBi'), 'reference_frequency', 110., 'GHz')
        win.set_case(replace(case, ends=(replace(end, values=values), case.ends[1]), frequencies_ghz=(110.,)))
        panel = win.editors['ends'][0]
        assert '31.00 dBi' in panel['preview'].text() and not panel['antenna_fields']['diameter_m'].isEnabled()
        win.fields['requirements', 'frequency'][1].setText('112')
        win.refresh_inputs()
        assert '112 GHz' in panel['preview'].text() and '31.00 dBi' not in panel['preview'].text()

        win.set_case(eband_case())
        selector = win.fields['end0', 'rate_profiles'][1]
        assert isinstance(selector, FocusCombo) and selector.count() > 1
        win.fields['end0', 'height_msl'][1].edit.setFocus()
        wheel = QWheelEvent(QPointF(), QPointF(), QPoint(), QPoint(0, -120), Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(selector, wheel)
        assert selector.currentIndex() == 0 and not wheel.isAccepted()
    finally:
        win._unsaved = False
        win.close()


def test_receiver_template_propagates_file_provenance(tmp_path):
    from link_budget_app.device_profiles import builtin_device_profiles
    from link_budget_app.link_templates import LinkTemplate, export_link_template, load_link_template

    app = QApplication.instance() or QApplication([])
    win = MainWindow(sample_case())
    profile = next(iter(builtin_device_profiles().values()))
    path = tmp_path / '设备.xlsx'
    export_link_template(path, LinkTemplate(profile.name, 'receiver_threshold', device_profile=profile))
    try:
        win.apply_link_template(0, load_link_template(path), path)
        case = win.collect()
        assert case.ends[1].receive_mode == 'threshold'
        assert all(end.rate_profile_filename == path.name and end.rate_profile_name == profile.name
                   and end.rate_profile_sha256 == sha256(path.read_bytes()).hexdigest() for end in case.ends)
    finally:
        win._unsaved = False
        win.close()


def test_single_direction_title_and_distance_limit_message():
    app = QApplication.instance() or QApplication([])
    case = replace(sample_case(), frequencies_ghz=(73.,))
    win = MainWindow(case)
    try:
        win.run_job()
        wait_for_result(app, win)
        assert 'A→B 余量' in win.heading.text()
        limit_case = replace(case, objective='distance', distance_limit_km=2.)
        win.set_case(limit_case, fresh=True)
        win.finish((limit_case, calculate(limit_case), None, None))
        assert '2 km' in win.heading.text() and '仍达标' in win.heading.text()
    finally:
        win._unsaved = False
        win.close()


def test_distance_boundary_verdict_and_selected_margin():
    app = QApplication.instance() or QApplication([])
    case = replace(sample_case(), objective='distance', frequencies_ghz=(73., 83.),
                   target_margin_db=45., distance_limit_km=20.)
    win = MainWindow(case)
    try:
        result = calculate(case)
        win.finish((case, result, None, None))
        for index, row in enumerate(result.rows):
            assert row['solution'] is not None and abs(row['residual_db']) < 1e-6
            win.summary.setCurrentCell(index, 0)
            assert '已达标' in win.result_note.text()

        # Ordinary budgets retain the strict comparison, even when the rounded values match.
        measured = replace(case, objective='margin')
        margin_73 = calculate(measured).rows[0]['weaker_margin_db']
        measured = replace(measured, target_margin_db=margin_73 + 1e-7)
        win.set_case(measured, fresh=True)
        win.finish((measured, calculate(measured), None, None))
        assert '已达标' in win.heading.text() and '已达标' not in win.result_note.text()
        win.summary.setCurrentCell(0, 0)
        assert '未达标' in win.result_note.text()
    finally:
        win._unsaved = False
        win.close()
