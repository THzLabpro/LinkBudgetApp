"""Single-page link-budget workstation."""
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from hashlib import sha256
from math import isclose, isfinite
from threading import Event

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRect, QRunnable, Qt, QThreadPool, QTimer, QLibraryInfo, QTranslator, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPalette, QPen, QShortcut, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QFrame, QGraphicsColorizeEffect, QGridLayout, QHBoxLayout, QInputDialog, QHeaderView, QLabel, QLineEdit,
    QMainWindow, QMenu, QMessageBox, QPushButton, QScrollArea, QSplitter, QTabWidget,
    QSizePolicy, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from .airground import RF_FIELDS, FrequencyDependentInput, TracedInput, load_rf_curve, trace
from .atmosphere_reference import REFERENCE_NAMES
from .station_weather import (SETTING_FIELDS, WEATHER_PRESETS, comparison_at_site, comparison_freezing_level, edit_label,
                              has_station_observations, prepare_case_inputs, preset_environment, rain_notice,
                              setting_input, station_altitude, station_latitude_input, with_settings)
from .calculations import antenna_hpbw_deg
from .device_profiles import band_text, builtin_device_profiles, load_device_profile
from .device_library import copy_to_end, list_devices
from .scan_axes import ScanAxis, at_settings, available_axes, axis_key, validate_scan
from .device_templates import export_rate_profile_template
from .link import (ANTENNA_BY_KIND, LinkResult, Requirement, _gain, calculate,
                   active_antenna_fields, configured_antenna_input, device_fields, put, required_inputs, value)
from .link_cases import blank_case, eband_case, load_case, parse_axis as axis, save_case, synthetic_case, thz_220ghz_case
from .link_export import BUDGET_FIELDS, RF_LABELS, STATUS_LABELS, assumption_labels, budget_value, export_excel, export_scan_bundle, solution_name, typical_details
from .link_labels import ANTENNA_FIELDS, END_FIELDS, ENV_FIELDS, FIELD_LABELS, REQ_FIELDS, SCAN_FIELDS
from .link_scan import ScanResult, ScanSpec, scan_case
from .link_templates import (LinkTemplate, accepts_modulation_default, apply_modulation_values, export_link_template, link_templates_path, load_link_template,
                             load_saved_link_templates, save_link_template)
from .models import ModulationProfile, WeatherTemplate, default_modulation_profiles
from .propagation_p676.link_path import humidity_density
from .weather import all_weather_templates, load_custom_weather, save_custom_weather

COLORS = dict(historical='#64748b', initial='#cf881d', derived='#1c88a7', vendor_pending='#976822',
              field_measured='#268555', synthetic='#8060a9', typical='#667783')
TARGETS = {'margin':'余量', 'device':'所需设备', 'rate':'最高速率', 'distance':'最大距离'}
ANTENNAS = {'phased_array':'相控阵', 'cassegrain':'卡塞格伦', 'horn':'喇叭', 'other':'只知道增益'}
THEME = '''
QMainWindow, QWidget#workspace { background: #f3f5f5; color: #193343; }
QLabel#headline { color: #193343; font-size: 24px; font-weight: 700; }
QLabel#reading { color: #006e68; font-size: 18px; font-weight: 650; }
QFrame#diagram { background: #e6efed; border: 1px solid #cededb; border-radius: 7px; }
QPushButton#endpoint { background: #fff; border: 1px solid #aec7c2; padding: 9px 18px; min-width: 128px; text-align: left; font-weight: 650; }
QPushButton#endpoint:checked { border: 2px solid #047c73; }
QPushButton { background: white; color: #193343; border: 1px solid #c2cbcc; border-radius: 4px; padding: 5px 11px; }
QPushButton:hover { border-color: #07867a; }
QPushButton#run { background: #087b70; color: white; border: 1px solid #087b70; font-weight: bold; min-width: 85px; }
QPushButton:disabled { color: #889496; background: #ecefef; }
QLineEdit, QComboBox { background: white; color: #193343; border: 1px solid #c5cfd1; border-radius: 3px; padding: 4px 6px; min-height: 19px; }
QLineEdit[automatic="true"] { color: #63717a; }
QLineEdit:focus, QComboBox:focus { border: 1px solid #087b70; }
QLineEdit[requiredMissing="true"], QPushButton[requiredMissing="true"], QComboBox[requiredMissing="true"] { border: 1px solid #bd3d3c; background: #fff4f3; }
QLabel#sectionTitle { color: #006e68; background: #e7efee; padding: 6px; font-weight: bold; }
QLabel#endpointTitle[highlighted="true"] { background: #c4e4db; }
QPushButton[segment="true"] { border-radius: 0; padding: 5px 6px; }
QPushButton[segment="true"]:checked { background: #d5e9e4; color: #005c55; border-color: #65a69d; }
QLabel#stale { color: #424c53; background: #e3e7e9; padding: 6px; }
QLabel#error { color: #8d241f; background: #fde9e6; padding: 7px; }

QHeaderView::section { color: #193343; background: #e6edee; border: none; padding: 6px; font-weight: 600; }
QTableWidget { background: white; color: #193343; alternate-background-color: #f3f7f7; gridline-color: #dde5e6; }
QTabBar::tab { background: #e8edf0; padding: 7px 12px; color: #475f67; }
QTabBar::tab:selected { background: #fff; color: #006e68; font-weight: bold; border-bottom: 2px solid #087b70; }
QToolButton#dot { border: none; padding: 1px; min-width: 16px; }
'''


class FocusCombo(QComboBox):
    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class Segments(QWidget):
    activated = Signal(int)

    def __init__(self, items, selected, *, columns=None, allow_empty=False):
        super().__init__()
        self.keys = tuple(items)
        layout = QGridLayout(self) if columns else QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        self.group = QButtonGroup(self)
        for index, label in enumerate(items.values()):
            button = QPushButton(label, checkable=True)
            button.setProperty('segment', True)
            self.group.addButton(button, index)
            if columns:
                layout.addWidget(button, index // columns, index % columns)
            else:
                layout.addWidget(button)
        if selected in items or not allow_empty:
            self.setCurrentIndex(self.findData(selected))
        self.setFocusProxy(self.group.checkedButton() or self.group.button(0))
        self.group.idClicked.connect(self.activated)

    def clear_selection(self):
        self.group.setExclusive(False)
        if button := self.group.checkedButton():
            button.setChecked(False)
        self.group.setExclusive(True)

    def findData(self, value):
        return self.keys.index(value) if value in self.keys else 0

    def setCurrentIndex(self, index):
        self.group.button(index).setChecked(True)

    def currentData(self):
        index = self.group.checkedId()
        return self.keys[index] if index >= 0 else None


def combo(items, selected):
    control = FocusCombo()
    control.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)

    for key, label in items.items():
        control.addItem(label, key)
    index = control.findData(selected)
    control.setCurrentIndex(max(0,index))
    return control


def section_title(name, help_text):
    heading = QLabel(f'{name}  ⓘ', objectName='sectionTitle')
    heading.setToolTip(help_text)
    return heading


def shown(number):
    if number is None:
        return '—'
    if isinstance(number, bool):
        return '是' if number else '否'
    if isinstance(number, (int, float)):
        if number == 0:
            return '0'
        if abs(number) < .001:
            return f'{number:.2e}'
        return f'{number:,.3f}'.rstrip('0').rstrip('.')
    return str(number)


def input_text(number):
    if number is None:
        return ''
    if isinstance(number, float) and number.is_integer():
        return str(int(number))
    return str(number)


def traced_display(value):
    if isinstance(value, (int, float)):
        return f'{value:.4g}'
    return input_text(value)


class TraceEdit(QWidget):
    changed = Signal()

    def __init__(self, item, text=False):
        super().__init__()
        self.item = item
        self.text = text
        row = QHBoxLayout(self)
        row.setContentsMargins(0,0,0,0)
        row.setSpacing(4)
        self._value_edited = False
        self._showing_automatic = False
        self.edit = QLineEdit(traced_display(item.value))
        self.edit.setPlaceholderText('待填')
        self.edit.textChanged.connect(self._edited)
        self.edit.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.edit.customContextMenuRequested.connect(self._context_menu)
        self.dot = QToolButton(objectName='dot')
        self.dot.setText('●')
        self.dot.setAccessibleName('参数来源和状态')
        self.dot.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.dot.clicked.connect(self.edit_trace)
        self.edit.setMaximumWidth(160)
        self.setMaximumWidth(160)
        self.dot.hide()
        row.addWidget(self.edit)
        self.refresh()

    def _context_menu(self, position):
        menu = self.edit.createStandardContextMenu()
        menu.addSeparator()
        menu.addAction('来源和状态', self.edit_trace)
        menu.exec(self.edit.mapToGlobal(position))

    def _edited(self):
        if self._showing_automatic:
            return
        self._value_edited = True
        self.item = replace(self.item, source='用户录入', status='initial', uncertainty=None, manual_override=True)
        self.refresh()
        self.changed.emit()

    def refresh(self):
        details = [STATUS_LABELS[self.item.status], self.item.source]
        if self.item.manual_override is not None:
            details.append(edit_label(self.item.manual_override))
        tooltip = ' · '.join(details)
        self.dot.setToolTip(tooltip)
        self.edit.setToolTip(tooltip)
        MainWindow.restyle(self.edit, 'automatic', self.item.manual_override is False)

    def get(self, *, inspect=False):
        text = self.edit.text().strip()
        saved = traced_display(self.item.value)
        if text == saved and not self._value_edited:
            return self.item
        try:
            parsed = (text if self.text else float(text)) if text else None
        except ValueError as error:
            if not inspect:
                raise ValueError(f'{self.edit.accessibleName()}须填写数值。') from error
            parsed = None
        if isinstance(parsed, float) and not isfinite(parsed):
            if not inspect:
                raise ValueError(f'{self.edit.accessibleName()}须填写有限数值。')
            parsed = None
        status = self.item.status
        return replace(self.item, value=parsed, status='initial' if status == 'vendor_pending' and parsed is not None else status)

    def show_automatic(self, item):
        if self._value_edited or item is None or item.manual_override is not False or item == self.item:
            return
        self.item = item
        self._showing_automatic = True
        try:
            self.edit.setText(traced_display(item.value))
        finally:
            self._showing_automatic = False
        self.refresh()

    def edit_trace(self):
        try:
            item = self.get()
        except ValueError as error:
            QMessageBox.warning(self, '参数来源', str(error))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('参数来源')
        layout = QFormLayout(dialog)
        source = QLineEdit(self.item.source)
        status = combo(STATUS_LABELS, self.item.status)
        uncertainty = QLineEdit(input_text(self.item.uncertainty))
        layout.addRow('来源', source)
        layout.addRow('状态', status)
        layout.addRow('不确定度', uncertainty)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText('确定')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        if dialog.exec():
            self.item = replace(item, source=source.text().strip() or '来源待补', status=status.currentData(),
                                uncertainty=uncertainty.text().strip() or None)
            self.refresh()
            self.changed.emit()


class ScanAxisEditor(QWidget):
    changed = Signal()
    COMMON = ('距离','海拔','反射面口径','发射功率','雨强','指向误差')

    def __init__(self, original, choices):
        super().__init__()
        self.path = original.path if original else None
        self.unit = original.unit if original else ''
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0,0,0,0)
        self.layout_.setSpacing(3)
        self.buttons = QHBoxLayout()
        self.buttons.setSpacing(2)
        self.layout_.addLayout(self.buttons)
        self.endpoints = Segments({'A 端':'A 端','B 端':'B 端'},'A 端')
        self.endpoints.activated.connect(self.change_end)
        self.values = QLineEdit(', '.join(input_text(v) for v in original.values) if original else '')
        self.values.setPlaceholderText('取值列表或起:止:步长')
        self.values.setMaximumWidth(310)
        self.values.textChanged.connect(self.changed.emit)
        self.unit_label = QLabel()
        line = QHBoxLayout()
        line.addWidget(self.endpoints)
        line.addWidget(self.values)
        line.addWidget(self.unit_label)
        line.addStretch()
        self.layout_.addLayout(line)
        self.choices = None
        self.set_choices(choices)

    def set_choices(self, choices):
        if self.choices == choices:
            return
        while self.buttons.count():
            widget = self.buttons.takeAt(0).widget()
            if widget:
                widget.hide()
                widget.deleteLater()
        self.choices = choices
        self.groups = {}
        for path,(label, unit) in choices.items():
            owner,sep,name = label.partition(' · ')
            self.groups.setdefault(name if sep else owner,{})[owner if sep else ''] = path
        self.controls = {}
        for name in ('不选',*self.COMMON):
            if name != '不选' and name not in self.groups:
                continue
            button = QPushButton('口径' if name=='反射面口径' else name,checkable=True)
            button.setProperty('segment',True)
            button.clicked.connect(lambda checked=False,n=name:self.choose_group(n))
            self.controls[name] = button
            self.buttons.addWidget(button)
        self.other = QPushButton('其他…', self)
        menu = QMenu(self.other)
        for name, locations in self.groups.items():
            if name not in self.COMMON:
                for target in locations.values():
                    menu.addAction(choices[target][0],lambda checked=False,p=target:self.choose(p))
        self.other.setMenu(menu)
        self.other.setVisible(not menu.isEmpty())
        self.buttons.addWidget(self.other)
        self.buttons.addStretch()
        self.update_label()

    def choose_group(self, name):
        if name == '不选':
            self.choose(None)
        else:
            locations = self.groups[name]
            self.choose(locations.get(self.endpoints.currentData(),next(iter(locations.values()))))

    def change_end(self):
        self.choose(self.groups[self.parameter][self.endpoints.currentData()], keep_values=True)

    def update_label(self):
        label, unit = self.choices.get(self.path,('当前模式不适用' if self.path else '', self.unit))
        owner, sep, name = label.partition(' · ')
        self.parameter = name if sep else owner
        for option,button in self.controls.items():
            button.setChecked(self.parameter == option or not self.path and option=='不选')
        self.other.setText(self.parameter if self.path and self.parameter not in self.COMMON else '其他…')
        self.other.setToolTip(label)
        locations = self.groups.get(self.parameter,{})
        self.endpoints.setVisible(owner in ('A 端','B 端'))
        if owner in ('A 端','B 端'):
            self.endpoints.setCurrentIndex(self.endpoints.findData(owner))
            for index,key in enumerate(self.endpoints.keys):
                self.endpoints.group.button(index).setVisible(key in locations)
        self.values.setVisible(bool(self.path))
        self.values.setAccessibleName(label+'取值')
        self.unit_label.setText(unit if self.path else '')

    def choose(self,path,keep_values=False):
        changed = path != self.path
        self.path = path
        self.unit = self.choices[path][1] if path else ''
        if changed and not keep_values:
            self.values.clear()
        self.update_label()
        if changed:
            self.changed.emit()

    def get(self):
        return ScanAxis(self.path, self.unit, axis(self.values.text())) if self.path else None


class Plot(QWidget):
    def __init__(self):
        super().__init__()
        self.points = []
        self.quantity = ''
        self.slice = ''
        self.x_label = '频率 (GHz)'
        self.x_key = 'frequency_ghz'
        self.selected_x = None
        self.target_margin = None
        self.lines = []
        self.setMouseTracking(True)

    def series(self, points, quantity, x_key, x_label, selected, *, target=None, caption='', direction_lines=False):
        self.points = sorted(points, key=lambda r: r[x_key])
        self.quantity, self.x_key, self.x_label = quantity, x_key, x_label
        self.selected_x, self.target_margin, self.slice = selected, target, caption
        self.lines = [(quantity,'#087b70',[r['solution'] for r in self.points])]
        if direction_lines and self.points:
            first = self.points[0]
            if 'direction_margins_db' in first:
                self.lines = [(name, color, [p['direction_margins_db'][name] for p in self.points])
                              for name, color in zip(first['direction_margins_db'], ('#087b70', '#6452a0'))]
            elif 'budgets' in first:
                self.lines = [(b['direction'], color, [p['budgets'][i]['link_margin_db'] for p in self.points])
                              for i,(b,color) in enumerate(zip(first['budgets'], ('#087b70','#6452a0')))]
        self.setToolTip(caption)
        self.setVisible(bool(points))
        self.update()

    def mouseMoveEvent(self, event):
        from PySide6.QtWidgets import QToolTip
        if self.points:
            x0, x1 = self.points[0][self.x_key], self.points[-1][self.x_key]
            fraction = (event.position().x()-64) / max(self.width()-90, 1)
            nearest = min(self.points, key=lambda r: abs(r[self.x_key]-(x0+(x1-x0)*fraction)))
            QToolTip.showText(event.globalPosition().toPoint(),
                              f'{self.x_label} {shown(nearest[self.x_key])} · {self.quantity} {shown(nearest["solution"])}', self)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('white'))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        left, right, top, bottom = 64, self.width()-26, 27, self.height()-36
        painter.setPen(QColor('#193343'))
        painter.drawText(left, 16, self.quantity)
        painter.drawText(QRect(left, bottom+16, max(1,right-left), 20), Qt.AlignmentFlag.AlignCenter, self.x_label)
        values = [v for _,_,line in self.lines for v in line if v is not None]
        if len(self.lines)>1:
            for i,(name,color,_) in enumerate(self.lines):
                painter.setPen(QColor(color))
                painter.drawText(right-94+48*i,16,name)
        if not values or right <= left or bottom <= top:
            return
        if self.target_margin is not None:
            values.append(self.target_margin)
        x0, x1 = self.points[0][self.x_key], self.points[-1][self.x_key]
        y0, y1 = min(values), max(values)
        if y0 == y1:
            y0, y1 = y0-0.5, y1+0.5
        def position(x, y):
            return QPointF(left+(right-left)*(x-x0)/(x1-x0 or 1), bottom-(bottom-top)*(y-y0)/(y1-y0))
        painter.setPen(QPen(QColor('#84989a'), 1))
        painter.drawLine(left, top, left, bottom)
        painter.drawLine(left, bottom, right, bottom)
        for t in (0, 0.5, 1):
            x, y = x0+(x1-x0)*t, y0+(y1-y0)*t
            pt = position(x,y)
            painter.drawText(QRect(0,round(pt.y())-8,left-5,16), Qt.AlignmentFlag.AlignRight, f'{y:.4g}')
            painter.drawText(QRect(round(pt.x())-32,bottom+2,64,16), Qt.AlignmentFlag.AlignCenter, f'{x:.4g}')
        if self.target_margin is not None:
            painter.setPen(QPen(QColor('#ad7222'), 1, Qt.PenStyle.DashLine))
            painter.drawLine(position(x0,self.target_margin),position(x1,self.target_margin))
        for _, color, values in self.lines:
            line, connected, selected = QPainterPath(), False, None
            painter.setPen(QPen(QColor(color), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for row, y in zip(self.points,values):
                if y is None:
                    connected = False
                    continue
                point = position(row[self.x_key],y)
                if connected:
                    line.lineTo(point)
                else:
                    line.moveTo(point)
                painter.drawEllipse(point, 1.5, 1.5)
                connected = True
                if row[self.x_key] == self.selected_x:
                    selected = point
            painter.drawPath(line)
            if selected is not None:
                painter.setBrush(QColor('#e7ac45'))
                painter.drawEllipse(selected, 4, 4)


class JobSignals(QObject):
    finished = Signal(object)
    failed = Signal(str)
    progress = Signal(int,int)


class CalculationJob(QRunnable):
    def __init__(self, case, spec=None, default_grid=False):
        super().__init__()
        self.case = case
        self.spec = spec
        self.default_grid = default_grid
        self.cancel = Event()
        self.events = JobSignals()

    def run(self):
        try:
            result = LinkResult(self.case.objective, '', [], None) if self.default_grid else calculate(self.case, cancel=self.cancel.is_set)
            scan = None
            if self.default_grid:
                from .frequency_optimization import run_frequency_optimization
                from .optimization_config import load_optimization_config
                scan = run_frequency_optimization(load_optimization_config(), should_cancel=self.cancel.is_set,
                                                  progress=lambda i,n,_:self.events.progress.emit(i,n))
            elif self.spec is not None:
                scan = scan_case(self.case, self.spec, cancel=self.cancel.is_set, progress=self.events.progress.emit)
        except Exception as error:
            self.events.failed.emit(str(error))
        else:
            self.events.finished.emit((self.case,result,scan,self.spec))


class MainWindow(QMainWindow):
    PAGE_NAMES = ('两端', '距离与环境', '链路要求', '选频', '扫描')
    DIRECTIONS = ('A→B', 'B→A')

    def __init__(self, case=None, spec=None):
        super().__init__()
        self.setWindowTitle('链路预算')
        self.resize(1440, 900)
        self.setMinimumSize(1030, 640)
        self.setStyleSheet(THEME)
        self.case = case or blank_case()
        self.case_path = None
        self.active_end = 0
        self.fields = {}
        self.editors = {}
        self.scan_spec = None
        self.payload = None
        self.selected_budget = None
        self.display_rows = []
        self.best_summary_row = None
        self.job = None
        self._building = False
        self._unsaved = False
        self._stale = False
        self._missing = []
        self._missing_cursor = 0
        self._inactive_requirement = Requirement()
        self._refresh = QTimer(self, singleShot=True, interval=30)
        self._refresh.timeout.connect(self.refresh_inputs)
        self._create()
        self.set_case(self.case, spec, fresh=True)

    def _create(self):
        root = QWidget(objectName='workspace')
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(14, 10, 14, 10)
        bar = QHBoxLayout()
        layout.addLayout(bar)
        bar.addWidget(QLabel('链路预算', objectName='headline'))
        bar.addSpacing(12)
        self.new_button = QPushButton('新建')
        self.new_button.clicked.connect(self.guarded(self.new_case))
        bar.addWidget(self.new_button)
        self.file_buttons = [QPushButton(t) for t in ('打开方案', '保存', '导出 Excel', '导出结果包')]
        bar.addWidget(self.file_buttons[0])
        bar.addWidget(self.file_buttons[1])
        self.file_buttons[1].clicked.connect(self.guarded(self.save))
        self.save_as_button = QPushButton('另存为')
        self.save_as_button.clicked.connect(self.guarded(self.save_as))
        bar.addWidget(self.save_as_button)
        self.file_buttons[2].clicked.connect(self.guarded(self.export))
        self.file_buttons[3].clicked.connect(self.guarded(self.export_bundle))
        bar.addStretch()
        menu = QMenu(self)
        menu.addAction('打开文件…', self.guarded(self.load))
        examples = menu.addMenu('示例')
        for label, factory in (('110 GHz 地面示例', synthetic_case), ('220 GHz 地面示例', thz_220ghz_case),
                               ('E 波段设备', eband_case)):
            examples.addAction(label, self.guarded(lambda fn=factory: self.open_example(fn)))
        self.file_buttons[0].setMenu(menu)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.flow = Segments({1:'单向', 2:'双向'}, len(self.case.directions))
        self.target = Segments(TARGETS, self.case.objective)
        for name, control in (('这次要算', self.target), ('方向', self.flow)):
            controls.addWidget(QLabel(name))
            controls.addWidget(control)
            control.activated.connect(self.reconfigure)
        self.device_controls = QHBoxLayout()
        controls.addLayout(self.device_controls)
        controls.addStretch()
        self.missing_button = QPushButton()
        self.missing_button.clicked.connect(self.focus_missing)
        controls.addWidget(self.missing_button)
        self.run_button = QPushButton('计算', objectName='run')
        self.run_button.clicked.connect(self.run_job)
        controls.addWidget(self.run_button)
        self.cancel_button = QPushButton('取消')
        self.cancel_button.clicked.connect(lambda: self.job.cancel.set() if self.job else None)
        self.cancel_button.hide()
        controls.addWidget(self.cancel_button)
        self.shortcuts = [QShortcut(QKeySequence(k), self) for k in ('Ctrl+Return', 'Ctrl+Enter', 'F5')]
        for shortcut in self.shortcuts:
            shortcut.activated.connect(self.run_job)

        diagram = QFrame(objectName='diagram')
        dl = QHBoxLayout(diagram)
        dl.setContentsMargins(14, 8, 14, 8)
        self.endpoint = [QPushButton(objectName='endpoint', checkable=True) for _ in range(2)]
        for i, button in enumerate(self.endpoint):
            button.clicked.connect(lambda _, idx=i: self.select_end(idx))
        dl.addWidget(self.endpoint[0])
        self.arrows = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.arrows.setStyleSheet('color:#087b70; font-size: 15px; font-weight: 650;')
        dl.addWidget(self.arrows)
        dl.addWidget(self.endpoint[1])
        dl.addStretch()
        layout.addWidget(diagram)

        self.results_toggle = QPushButton('展开结果')
        self.results_toggle.clicked.connect(lambda: self.set_results_visible(self.results.isHidden()))
        controls.addWidget(self.results_toggle)
        self.split = QSplitter()
        self.split.setChildrenCollapsible(False)
        layout.addWidget(self.split, 1)
        self.tabs = QTabWidget()
        self.split.addWidget(self.tabs)
        self.pages = []
        for title in self.PAGE_NAMES:
            scroll = QScrollArea(widgetResizable=True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.tabs.addTab(scroll, title)
            self.pages.append(scroll)
        self.results = QWidget()
        self.stale_effect = QGraphicsColorizeEffect(self.results)
        self.stale_effect.setColor(QColor('#879097'))
        self.results.setGraphicsEffect(self.stale_effect)
        self.stale_effect.setEnabled(False)
        self.results.setMinimumWidth(410)
        rl = QVBoxLayout(self.results)
        rl.setContentsMargins(6, 0, 0, 0)
        self.heading = QLabel('待计算', objectName='reading', wordWrap=True)
        rl.addWidget(self.heading)
        self.stale_banner = QLabel('已过期', objectName='stale')
        self.error_banner = QLabel(objectName='error', wordWrap=True)
        for banner in (self.stale_banner, self.error_banner):
            rl.addWidget(banner)
            banner.hide()
        self.right = QWidget()
        stack = QVBoxLayout(self.right)
        stack.setContentsMargins(0,0,0,0)
        self.plot = Plot()
        self.plot.setMinimumHeight(90)
        self.plot.setMaximumHeight(160)
        self.plot.hide()
        stack.addWidget(self.plot, 1)
        self.summary = QTableWidget()
        self.summary.setAccessibleName('频点和工况')
        self.summary.currentCellChanged.connect(self.select_result)
        self.budget = QTableWidget()
        self.budget.setAccessibleName('逐项预算')
        stack.addWidget(self.summary, 1)
        stack.addWidget(self.budget, 2)
        self.valleys = QTableWidget()
        self.valleys.hide()
        stack.addWidget(self.valleys, 1)
        rl.addWidget(self.right, 1)
        self.result_note = QLabel(wordWrap=True)
        self.result_note.setStyleSheet('color:#53656d;')
        rl.addWidget(self.result_note)
        self.typical_button = QPushButton()
        self.typical_button.clicked.connect(self.show_typical_inputs)
        self.typical_button.setVisible(False)
        rl.addWidget(self.typical_button, 0, Qt.AlignmentFlag.AlignLeft)
        exports = QHBoxLayout()
        for button in self.file_buttons[2:]:
            exports.addWidget(button)
        exports.addStretch()
        rl.addLayout(exports)
        self.split.addWidget(self.results)
        self.split.setStretchFactor(0, 2)
        self.split.setStretchFactor(1, 1)
        self.set_results_visible(False)

    def set_results_visible(self, visible):
        self.results.setVisible(visible)
        self.results_toggle.setText('收起结果' if visible else '展开结果')
        if visible:
            self.split.setSizes([max(self.width()-460, 600), 440])

    def guarded(self, action):
        def invoke(*_):
            try:
                return action()
            except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as error:
                self.show_error(error, dialog=True)
        return invoke

    def show_error(self, error, *, dialog=False):
        message = str(error)
        if not any('\u4e00' <= c <= '\u9fff' for c in message):
            message = '操作失败。请核对输入、文件格式和保存位置。'
        self.error_banner.setText(message)
        self.error_banner.show()
        self.set_results_visible(True)
        if dialog:
            QMessageBox.warning(self, '操作失败', message)

    def watch(self, edit):
        edit.textChanged.connect(self.mark_dirty)
        edit.returnPressed.connect(lambda: self.focus_next_input(edit))

    @staticmethod
    def focus_next_input(edit):
        if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier:
            return
        widget = edit.nextInFocusChain()
        while widget is not edit:
            if isinstance(widget, QLineEdit) and widget.isVisible() and widget.isEnabled() and not widget.isReadOnly():
                widget.setFocus(Qt.FocusReason.TabFocusReason)
                return
            widget = widget.nextInFocusChain()


    def replace_page(self, index, page):
        area = self.pages[index]
        previous = area.takeWidget()
        if previous is not None:
            # A combo box or menu can still be handling the event that refreshed the page.
            previous.hide()
            previous.setParent(self)
            previous.deleteLater()
        area.setWidget(page)

    def _page(self, index):
        page=QWidget()
        layout=QVBoxLayout(page)
        layout.setContentsMargins(12,6,12,12)
        form=QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        form.setVerticalSpacing(5)
        layout.addLayout(form)
        layout.addStretch()
        self.replace_page(index, page)
        return form

    def _add(self, form, key, title, unit, item, tab, rf=None, *, optional=False, row_label=None):
        label = row_label if row_label is not None else title + (f' ({unit})' if unit and unit != 'text' else '')
        field = TraceEdit(item or trace(None, unit, '待填写'), unit == 'text')
        field.edit.setAccessibleName(title)
        field.edit.setPlaceholderText('0' if optional else '待填')
        field.changed.connect(self.mark_dirty)
        field.edit.returnPressed.connect(lambda: self.focus_next_input(field.edit))
        self.fields[key] = (tab, field, title)
        if key[1] in ('pointing_error_deg', 'beamwidth_deg', 'reference_gain', 'reference_frequency'):
            field.edit.editingFinished.connect(self.refresh_geometry_controls)
        if rf is None:
            form.addRow(label, field)
            return field
        wrapper = QWidget()
        line = QHBoxLayout(wrapper)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(field)
        field.setVisible(not rf.points)
        if rf.points:
            text = f'{rf.points[0].frequency_ghz:g}–{rf.points[-1].frequency_ghz:g} GHz · {len(rf.points)} 点'
            description = QLabel('曲线 · ' + rf.filename + ' · ' + text, wordWrap=True)
            description.setMaximumWidth(175)
            line.addWidget(description)
        button = QPushButton('更换' if rf.points else '导入曲线…')
        line.addWidget(button)
        button.setToolTip(rf.source or 'Excel 或 CSV')
        menu = QMenu(button)
        menu.addAction('选择文件…', self.guarded(lambda: self.import_rf(key)))
        menu.addAction('下载模板', self.guarded(lambda: self.rf_template(key[1])))
        if rf.points:
            menu.addAction('清除曲线', self.guarded(lambda: self.clear_rf(key)))
            self.fields[key] = (tab, button, title)
        button.setMenu(menu)
        line.addStretch()
        form.addRow(label, wrapper)
        return field

    def set_case(self, case, spec=None, *, fresh=False):
        case = prepare_case_inputs(case)
        if case.objective == 'device':
            allowed = self.device_choices(case.ends, len(case.directions))
            index = case.device_end if case.device_end in allowed else next(iter(allowed))
            field = case.device_field if case.device_field in allowed[index] else next(iter(allowed[index]))
            case = replace(case, device_end=index, device_field=field)
        self.case = replace(case, ends=tuple(replace(end, name=f'{letter} 端')
                                            for letter, end in zip('AB', case.ends)))
        self.scan_spec = spec
        if fresh:
            self._inactive_requirement = Requirement()
            self.payload = None
            self.selected_budget = None
            self.display_rows = []
            self.case_path = None
            self.plot.hide()
            self.valleys.hide()
            self._stale = self._unsaved = False
            self.setWindowTitle('链路预算')
            self.right.setEnabled(True)
            self.stale_effect.setEnabled(False)
            self.stale_banner.hide()
            self.error_banner.hide()
            self.result_note.clear()
            self.typical_button.hide()
            self.heading.setText('待计算')
            self.summary.setRowCount(0)
            self.budget.setRowCount(0)
            self.set_results_visible(False)
        scroll = [page.verticalScrollBar().value() for page in self.pages]
        self._building = True
        try:
            self.fields.clear()
            self.editors.clear()
            self.flow.setCurrentIndex(self.flow.findData(len(case.directions)))
            self.target.setCurrentIndex(self.target.findData(case.objective))
            self.build_end()
            self.build_environment()
            self.build_requirements()
            self.build_scan()
            for page, position in zip(self.pages, scroll):
                page.verticalScrollBar().setValue(0 if fresh else position)
        finally:
            self._building = False
        if not fresh:
            self.mark_dirty()
        self.update_exports()
        self.refresh_inputs()

    def refresh_diagram(self, case=None):
        case = case or self.case
        for i, end in enumerate(case.ends):
            antenna = end.antenna
            detail = ANTENNAS[antenna.kind]
            if antenna.kind == 'cassegrain' and antenna.diameter_m > 0:
                detail += f' {antenna.diameter_m:g} m'
            elif antenna.kind == 'phased_array' and antenna.element_count > 0:
                n = round(antenna.element_count**.5)
                detail += f' {n}×{n}' if n*n == antenna.element_count else f' {antenna.element_count:g} 阵元'
            elif antenna.kind == 'horn' and antenna.horn_width_m > 0 and antenna.horn_height_m > 0:
                detail += f' {antenna.horn_width_m:g}×{antenna.horn_height_m:g} m'
            elif antenna.kind == 'other' and value(end.values, 'fixed_gain_dbi') is not None:
                detail += f' {antenna.fixed_gain_dbi:g} dBi'
            icon = {'ground':'⌂', 'air':'✈'}.get(end.platform, '')
            count = sum(scope == f'end{i}' for scope, _ in self._missing)
            badge = f'  ·  缺 {count}' if count else ''
            self.endpoint[i].setText(f'{icon} {end.name}{badge}\n{detail}'.lstrip())
            self.endpoint[i].setChecked(self.active_end == i)
        self.refresh_arrows()

    def refresh_arrows(self, budgets=None):
        if budgets is None and self.selected_budget and not self._stale:
            budgets = self.selected_budget['budgets']
        lines = []
        for i in range(len(self.case.directions)):
            count = sum(scope == f'direction{i}' for scope, _ in self._missing)
            margin = budgets[i].get('link_margin_db') if budgets and i < len(budgets) else None
            detail = f'   缺 {count}' if count else ''
            if self.case.objective != 'device' and margin is not None:
                detail += f'   {shown(margin)} dB @ {shown(budgets[i]["frequency_ghz"])} GHz'
            elif self._stale:
                detail += '   已过期'
            lines.append(self.DIRECTIONS[i] + detail)
        self.arrows.setText('\n'.join(lines))

    def select_end(self, index):
        self.active_end = index
        self.tabs.setCurrentIndex(0)
        title = self.end_titles[index]
        self.pages[0].ensureWidgetVisible(title)
        self.restyle(title, 'highlighted', True)
        QTimer.singleShot(700, title, lambda: self.restyle(title, 'highlighted', False))
        for i, button in enumerate(self.endpoint):
            button.setChecked(i == index)

    def build_end(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 6, 10, 12)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(5)
        grid.setColumnMinimumWidth(0, 128)
        grid.setColumnStretch(3, 1)
        layout.addLayout(grid)
        layout.addStretch()
        self.replace_page(0, page)
        self.auto_sections = []
        rows = [{}, {}]
        self.editors['ends'] = [self.build_end_column(i, rows[i]) for i in range(2)]
        grid.addWidget(QLabel('参数'), 0, 0)
        self.end_titles = [QLabel(end.name, objectName='endpointTitle') for end in self.case.ends]
        for i, title in enumerate(self.end_titles, 1):
            grid.addWidget(title, 0, i)
        row = 1
        groups = (
            ('平台和位置', ('platform', 'height_msl', 'latitude', 'longitude')),
            ('天线', ('antenna', 'gain_override', 'gain', 'reference_gain', 'reference_frequency', *ANTENNA_FIELDS, 'surface_rms_m', 'pointing_error_deg', 'beamwidth_deg', 'preview')),
            ('发射', ('power_mode', 'per_element', 'power', 'backoff', 'tx_feed_loss', 'eirp')),
            ('接收', ('receive_mode', 'rate_profiles', 'rx_feed_loss', 'feed_temperature', 'antenna_noise', 'nf', 'gt')),
        )
        group_help = {'平台和位置': '海拔以平均海平面为基准。', '天线': '按天线尺寸计算增益，也可录入实测增益。',
                      '发射': '按手册给出的功率参考面填写。', '接收': '选择手册给出的接收指标。'}
        for group, keys in groups:
            if not any(any(key in column for key in keys) for column in rows):
                continue
            grid.addWidget(section_title(group, group_help[group]), row, 0)
            role = {'天线':'antenna','发射':'tx','接收':'rx'}.get(group)
            for i in range(2):
                applies = role == 'antenna' or role == 'tx' and i < len(self.case.directions) or role == 'rx' and 1-i < len(self.case.directions)
                if applies:
                    choose = QPushButton('从设备库选…')
                    choose.setToolTip(self.case.ends[i].device_sources.get(role, {}).get('name',''))
                    choose.clicked.connect(self.guarded(lambda k=i,g=role: self.choose_device(k,g)))
                    grid.addWidget(choose,row,i+1,Qt.AlignmentFlag.AlignLeft)
                    self.fields[f'end{i}', 'library_'+role] = (0,choose,group+'设备')
            row += 1
            automatic = {'aperture_efficiency_pct','array_efficiency_pct','antenna_noise','feed_temperature'}
            auto_keys = [k for k in keys if k in automatic and any(k in col for col in rows)]
            for key in [k for k in keys if k not in automatic] + auto_keys:
                if auto_keys and key == auto_keys[0]:
                    heading = QLabel('自动给出', objectName='sectionTitle')
                    heading.setToolTip('采用典型值，可在框内修改。')
                    grid.addWidget(heading,row,0,1,3)
                    self.auto_sections.append((heading,tuple((f'end{i}',k) for i in range(2) for k in auto_keys)))
                    row += 1
                cells = [column.get(key) for column in rows]
                if not any(cells):
                    continue
                labels = list(dict.fromkeys(cell[0] for cell in cells if cell))
                label = QLabel(' / '.join(labels), wordWrap=True)
                grid.addWidget(label, row, 0)
                if key == 'beamwidth_deg':
                    self.beamwidth_label = label
                for column, cell in enumerate(cells, 1):
                    if cell:
                        grid.addWidget(cell[1], row, column)
                row += 1

    def build_end_column(self, i, rows):
        class Column:
            def addRow(self, title, widget):
                rows[self.key] = (title, widget)

        form = Column()
        scope = f'end{i}'
        end = self.case.ends[i]
        data = {'values': {}, 'antenna_fields': {}, 'rf': {}}
        tx = i == 0 or len(self.case.directions) == 2
        rx = i == 1 or len(self.case.directions) == 2
        unknown = self.case.device_field if self.case.objective == 'device' and i == self.case.device_end else None

        def control(key, title, options, selected):
            data[key] = Segments(options, selected, allow_empty=key == 'platform')
            data[key].activated.connect(self.reconfigure)
            rows[key] = (title, data[key])

        control('platform', '平台', {'ground':'地面','air':'空中'}, end.platform)
        self.fields[scope, 'platform'] = (0, data['platform'], '平台')
        control('antenna', '天线类型', ANTENNAS, end.antenna.kind)
        if tx:
            control('power_mode', '手册上的发射指标', {'total':'发射功率','eirp':'EIRP'}, 'eirp' if end.power_mode == 'eirp' else 'total')
            if end.power_mode != 'eirp' and end.antenna.kind == 'phased_array':
                control('per_element','功率对应',{'total':'整阵','per_element':'每阵元'},end.power_mode)
        if rx:
            control('receive_mode', '手册上的接收指标', {'noise':'噪声系数','threshold':'灵敏度表','gt':'G/T'},end.receive_mode)
        keys = ['height_msl', 'pointing_error_deg']
        if self.case.environment.use_coordinates and self.case.objective != 'distance':
            keys += ['latitude', 'longitude']
        if end.antenna.kind == 'cassegrain':
            keys += ['surface_rms_m']
        if end.antenna.kind == 'other' or value(end.values, 'beamwidth_deg') is not None:
            keys += ['beamwidth_deg']
        if rx and end.receive_mode == 'noise':
            keys += ['antenna_noise', 'feed_temperature']
        if tx and end.power_mode != 'eirp' and unknown not in ('power','eirp') and not (end.use_tx_profile and (end.tx_rate_profiles or end.rate_profiles)):
            keys += ['backoff']
        for key in keys:
            title, unit = END_FIELDS[key]
            form.key = key
            data['values'][key] = self._add(form, (scope, key), title, unit, end.values.get(key), 0,
                                            optional=key in ('surface_rms_m', 'pointing_error_deg', 'backoff'))
        use_gain = tx and end.power_mode != 'eirp' or rx and end.receive_mode != 'gt'
        active_geometry = active_antenna_fields(end, use_gain=use_gain, per_element=tx and end.power_mode == 'per_element')
        legacy_reference = value(end.values,'reference_gain') is not None
        measured = 'gain' in end.rf or bool(end.antenna_gain_points) or legacy_reference
        if use_gain and end.antenna.kind != 'other':
            toggle = QCheckBox('有实测增益，用它代替')
            toggle.setChecked(measured)
            toggle.toggled.connect(self.guarded(lambda: self.toggle_gain(i, toggle.isChecked())))
            rows['gain_override'] = ('增益',toggle)
        if legacy_reference and use_gain:
            for key, title, unit in (('reference_gain','参考增益','dBi'),('reference_frequency','参考频率','GHz')):
                form.key = key
                data['values'][key] = self._add(form,(scope,key),title,unit,end.values.get(key),0)
        for key in ANTENNA_BY_KIND[end.antenna.kind]:
            if not use_gain and key not in active_geometry:
                continue
            if key == unknown or key == 'fixed_gain_dbi' and not legacy_reference:
                continue
            if measured and key != 'diameter_m' and key not in active_geometry:
                continue
            title, unit = ANTENNA_FIELDS[key]
            item = configured_antenna_input(end, key)
            form.key = key
            field = self._add(form, (scope,key), title, unit, item, 0, optional=key=='scan_loss_db')
            if measured:
                field.setEnabled(key in active_geometry)
            data['antenna_fields'][key] = field
            if key == 'diameter_m' and use_gain and not measured:
                wrapper = QWidget()
                line = QHBoxLayout(wrapper)
                line.setContentsMargins(0,0,0,0)
                line.addWidget(field)
                reverse = QPushButton('由增益反推')
                reverse.clicked.connect(self.guarded(lambda: self.gain_target(i)))
                line.addWidget(reverse)
                line.addStretch()
                rows[key] = (title + ' (m)', wrapper)
        data['preview'] = QLabel(wordWrap=True)
        if use_gain:
            rows['preview'] = ('天线预览', data['preview'])
        else:
            rows.pop('antenna',None)
        if end.antenna_gain_points and use_gain:
            button = QPushButton('曲线 · ' + (end.gain_curve_filename or '已导入'))
            button.clicked.connect(self.guarded(lambda: self.import_rf((scope,'gain'))))
            rows['gain'] = ('实测增益',button)
            self.fields[scope,'gain_curve'] = (0,button,'增益曲线')
        rf_keys = []
        if use_gain and (end.antenna.kind == 'other' or 'gain' in end.rf) and not legacy_reference and not end.antenna_gain_points:
            rf_keys.append('gain')
        if tx and end.power_mode == 'eirp' and unknown != 'eirp':
            rf_keys.append('eirp')
        if rx and end.receive_mode == 'gt':
            rf_keys.append('gt')
        if tx and end.power_mode != 'eirp' and unknown != 'eirp':
            rf_keys.append('tx_feed_loss')
            if not (end.use_tx_profile and (end.tx_rate_profiles or end.rate_profiles)) and unknown != 'power':
                rf_keys.append('power')
        if rx and end.receive_mode != 'gt':
            rf_keys.append('rx_feed_loss')
            if end.receive_mode == 'noise':
                rf_keys.append('nf')
        for key in rf_keys:
            label = RF_LABELS[key]
            unit = RF_FIELDS[key]
            existing = (configured_antenna_input(end, 'fixed_gain_dbi') if key == 'gain' and end.antenna.kind == 'other' else end.values.get(key))
            rf = end.rf.get(key, FrequencyDependentInput(unit, single=existing or trace(None, unit, '待填写')))
            form.key = key
            data['rf'][key] = self._add(form, (scope,key), label, unit, rf.single, 0, rf=rf)
            if key == 'power' and end.use_p1db:
                rows[key][1].setToolTip('填 1 dB 压缩点功率（P1dB）')
        if unknown:
            label, unit = (ANTENNA_FIELDS.get(unknown) or END_FIELDS.get(unknown) or ('发射功率','dBm'))
            rows[unknown] = (label + (f' ({unit})' if unit else ''), QLabel('待求'))
        if rx and end.receive_mode == 'threshold':
            profiles = list(builtin_device_profiles().values())
            current = end.rate_profile_name or (f'已导入 {len(end.rate_profiles)} 档' if end.rate_profiles else '选择规格表')
            options = {None: current, **{str(index): item.name for index, item in enumerate(profiles) if item.name != current},
                       'edit':'编辑灵敏度表…', 'import': '导入规格表', 'template': '导出规格表模板', 'clear': '清除规格表'}
            profile = combo(options, None)
            actions = {'edit':lambda: self.edit_profile(i), 'import': lambda: self.import_profile(i), 'template': self.profile_template,
                       'clear': lambda: self.set_profiles(i, None)}
            actions.update({str(index): (lambda entry=item: self.set_profiles(i, entry))
                            for index, item in enumerate(profiles)})

            def select_profile():
                action = actions.get(profile.currentData())
                profile.setCurrentIndex(0)
                if action:
                    QTimer.singleShot(0, self.guarded(action))

            profile.activated.connect(select_profile)
            self.fields[scope, 'rate_profiles'] = (0, profile, '设备速率规格表')
            host = QWidget()
            stack = QVBoxLayout(host)
            stack.setContentsMargins(0,0,0,0)
            stack.addWidget(profile)
            hint = QLabel(wordWrap=True)
            hint.setMaximumWidth(290)
            data['band_hint'] = hint
            stack.addWidget(hint)
            rows['rate_profiles'] = ('设备规格表', host)
        return data


    def build_environment(self):
        form=self._page(1)
        env=self.case.environment
        data={}
        self.editors['environment']=data
        standard = env.atmosphere_model == 'p835_7'
        modes = REFERENCE_NAMES if standard else {None: '关闭', **REFERENCE_NAMES}
        reference = data['reference_comparison'] = Segments(modes, env.reference_comparison)
        reference.setToolTip('射线、衰减、亮温和自动温度共用所选剖面。' if standard else '历史方案使用所存指数剖面，可在此对照标准大气。')
        reference.activated.connect(self.reconfigure)
        form.addRow(section_title('要你填', '按站点资料选择大气、天气及距离。'))
        form.addRow('大气剖面' if standard else '标准大气对照', reference)
        restore = QPushButton('恢复标准大气')
        restore.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        restore.clicked.connect(self.guarded(self.restore_standard))
        form.addRow(restore)

        weather_row = QWidget()
        layout = QHBoxLayout(weather_row)
        layout.setContentsMargins(0, 0, 0, 0)
        weather = data['weather'] = Segments({name: name for name in WEATHER_PRESETS}, env.weather_name, allow_empty=True)
        weather.activated.connect(self.guarded(lambda: self.apply_weather(weather.currentData())))
        layout.addWidget(weather)
        custom = load_custom_weather()
        if custom:
            choices = {None: '自定义天气', **{entry.name: entry.name for entry in custom}}
            saved = combo(choices, (env.weather_name or '').removeprefix('custom:') if (env.weather_name or '').startswith('custom:') else None)
            def select_weather(index):
                name = saved.itemData(index)
                QTimer.singleShot(0, self, self.guarded(lambda: self.apply_custom_weather(name)))
            saved.activated.connect(select_weather)
            data['saved_weather'] = saved
            layout.addWidget(saved)
        data['weather_caption'] = QLabel()
        layout.addWidget(data['weather_caption'])
        save_weather = QPushButton('保存天气')
        save_weather.clicked.connect(self.guarded(self.save_weather))
        layout.addWidget(save_weather)
        layout.addStretch()
        form.addRow('天气', weather_row)
        self.weather_notice = QLabel(wordWrap=True)
        form.addRow(self.weather_notice)
        self.weather_notice.hide()
        coordinate=Segments({'surface':'地表距离','slant':'链路斜距'} if self.case.objective == 'distance' else
                            {'surface':'地表距离','slant':'链路斜距','coordinates':'两端经纬度'},
                            'coordinates' if env.use_coordinates and self.case.objective != 'distance' else env.distance_mode)
        coordinate.activated.connect(self.reconfigure)
        data['geometry']=coordinate
        form.addRow('距离输入方式',coordinate)
        if env.use_coordinates:
            jump = QPushButton('在两端页填写经纬度 ›')
            jump.clicked.connect(lambda: self.select_end(0))
            form.addRow(jump)
        if not env.use_coordinates and self.case.objective != 'distance':
            label = '地表距离' if env.distance_mode == 'surface' else '斜距'
            data['distance_km'] = self._add(form, ('environment', 'distance_km'), label, 'km', env.inputs.get('distance_km'), 1)
        for key in ('site_latitude', 'reference_altitude'):
            name, unit = ENV_FIELDS[key]
            data[key] = self._add(form, ('environment', key), name, unit, env.inputs.get(key), 1)
        independent_ground = standard and all(end.platform == 'air' for end in self.case.ends)
        if independent_ground:
            name, unit = SETTING_FIELDS['ground_height_m']
            data['ground_height_m'] = self._add(form, ('environment', 'ground_height_m'), name, unit, setting_input(env, 'ground_height_m'), 1)
        heading = QLabel('自动给出', objectName='sectionTitle')
        form.addRow(heading)
        auto_keys = [k for k in (*ENV_FIELDS, *SETTING_FIELDS) if k not in data]
        self.auto_sections.append((heading, tuple(('environment', k) for k in auto_keys)))
        self.station_reading = QLabel(wordWrap=True)
        form.addRow(self.station_reading)
        self.environment_form = form
        for key, (name, unit) in ENV_FIELDS.items():
            if key in ('distance_km', 'reference_altitude', 'site_latitude'):
                continue
            if standard and key in ('temperature_lapse', 'water_scale_height'):
                continue
            if key == 'fog_thickness_m' and (env.weather_name != '雾' or key not in env.inputs):
                continue
            data[key] = self._add(form, ('environment', key), name, unit, env.inputs.get(key), 1)
        for key, (name, unit) in SETTING_FIELDS.items():
            if key == 'ground_height_m' and independent_ground:
                continue
            if key == 'polarization_deg' and env.polarization_deg in (0., 90., 45.):
                control = Segments({0.: '水平', 90.: '垂直', 45.: '圆极化'}, env.polarization_deg)
                control.activated.connect(self.reconfigure)
                item = setting_input(env, key)
                control.setToolTip(' · '.join((item.source, STATUS_LABELS[item.status], edit_label(item.manual_override))))
                data[key] = control
                form.addRow('极化', control)
            else:
                data[key] = self._add(form, ('environment', key), name, unit, setting_input(env, key), 1)
        for group in ('rain', 'fog'):
            intensity = data[group + '_intensity']
            def show_layer(_text='', group=group, editor=intensity):
                visible = (editor.get(inspect=True).value or 0.) > 0.
                for edge in ('bottom_m', 'top_m'):
                    derived_top = (group == 'fog' and edge == 'top_m' and 'fog_thickness_m' in data and
                                   setting_input(env, 'fog_top_m').manual_override is False)
                    form.setRowVisible(data[f'{group}_{edge}'], visible and not derived_top)
                if group == 'fog' and 'fog_thickness_m' in data:
                    form.setRowVisible(data['fog_thickness_m'], visible)
            intensity.edit.textChanged.connect(show_layer)
            show_layer()
        hints = {
            'ground_height_m': '可填写实际地面海拔。新方案默认取地面端天线中心海拔，两端均在地面时取较低一端。',
            'clearance_m': '射线路径最低点与地表之间要求保留的垂直距离。',
            'polarization_deg': '雨衰模型使用的极化倾角。水平、垂直和圆极化分别取 0°、90° 和 45°。',
            'ground_brightness': '从地表方向接收的辐射亮温，用于计算天线噪声。',
        }
        for key, hint in hints.items():
            form.labelForField(data[key]).setToolTip(hint)

    def restore_standard(self):
        case = self.collect()
        env = case.environment
        inputs = {k:v for k,v in env.inputs.items() if k not in ('reference_altitude','temperature','total_pressure','water_vapour_density', 'temperature_lapse','water_scale_height')}
        env = replace(env, inputs=inputs, atmosphere_model='p835_7', upper_extension='p835_7',
                      reference_comparison=env.reference_comparison or 'global')
        self.set_case(replace(case,environment=env), self.collect_scan())

    def refresh_station_reading(self, case):
        env = case.environment
        panel = self.editors['environment']
        seasonal = env.reference_comparison in ('summer', 'winter')
        (latitude_scope, _), latitude_item = station_latitude_input(case)
        self.environment_form.setRowVisible(panel['site_latitude'], seasonal and latitude_scope == 'environment')
        self.environment_form.setRowVisible(panel['reference_altitude'], env.atmosphere_model != 'p835_7' or has_station_observations(env))
        self.station_reading.setVisible(env.reference_comparison is not None)
        if env.reference_comparison is None:
            return
        try:
            altitude, latitude, reading, source = comparison_at_site(case)
            _, freezing_text = comparison_freezing_level(case.environment, latitude)
        except ValueError as error:
            self.station_reading.setText(str(error))
            missing_site = station_altitude(env) is None or (seasonal and (latitude_item is None or latitude_item.value is None))
            self.station_reading.setVisible(env.atmosphere_model != 'p835_7' or not missing_site)
            self.station_reading.setToolTip('')
            return
        height_label = '参考海拔' if env.atmosphere_model != 'p835_7' or has_station_observations(env) else '站点海拔'
        self.station_reading.setText(
            f'{height_label} {altitude:g} m　{reading.temperature_k:.2f} K　{reading.total_pressure_hpa:.2f} hPa　'
            f'{reading.water_density_g_m3:.4g} g/m³　{freezing_text}')
        self.station_reading.setToolTip(source if latitude is None else f'{source} · 站点纬度 {latitude:g}°')

    @staticmethod
    def device_choices(ends, flow):
        return {i: fields for i, end in enumerate(ends) if (fields := device_fields(end, i, flow))}

    def plain_field(self, form, data, key, label, number, tab, placeholder=''):
        field = QLineEdit(input_text(number))
        field.setAccessibleName(label)
        field.setMaximumWidth(360 if key == 'frequency' or key.startswith('rates') else 160)
        field.setPlaceholderText(placeholder)
        self.watch(field)
        data[key] = field
        self.fields['requirements', key] = (tab, field, label)
        form.addRow(label, field)
        return field

    def build_requirements(self):
        form = self._page(2)
        data = {}
        self.editors['requirements'] = data
        self.plain_field(form, data, 'frequency', '频率 (GHz)', ', '.join(input_text(f) for f in self.case.frequencies_ghz),
                         2, '单值、逗号列表，或起:止:步长')
        self.plain_field(form, data, 'target', '目标余量 (dB)', self.case.target_margin_db, 2, '0')
        while self.device_controls.count():
            widget = self.device_controls.takeAt(0).widget()
            if widget:
                widget.hide()
                widget.deleteLater()
        if self.case.objective == 'device':
            allowed = self.device_choices(self.case.ends, len(self.case.directions))
            end = Segments({i:self.case.ends[i].name for i in allowed}, self.case.device_end)
            field = Segments(allowed[end.currentData()], self.case.device_field)
            end.activated.connect(self.reconfigure)
            field.activated.connect(self.reconfigure)
            data.update(device_end=end, device_field=field)
            for widget in (QLabel('求'), end, QLabel('的'), field):
                self.device_controls.addWidget(widget)
        if self.case.objective == 'distance':
            self.plain_field(form, data, 'limit', '距离上限 (km)', self.case.distance_limit_km, 2)
        for i, req in enumerate(self.case.directions):
            scope = f'direction{i}'
            req_data = data[scope] = {}
            form.addRow(section_title(self.DIRECTIONS[i], '输入本方向的通信要求。'))
            tx, rx = self.case.ends[i], self.case.ends[1-i]
            threshold = rx.receive_mode == 'threshold'
            by_profile = threshold and bool(rx.rate_profiles)
            tx_profile = bool(tx.rate_profiles and tx.use_tx_profile and tx.power_mode != 'eirp')
            rate_search = self.case.objective == 'rate'
            profiles = {profile.modulation: profile for profile in default_modulation_profiles()}
            template_button = QPushButton('调制模板')
            selected_level = value(req.values, 'modulation_level')
            if selected_level is not None:
                template_button.setToolTip(f"{value(req.values, 'modulation_template')} · {selected_level}")
            menu = QMenu(template_button)
            for template in load_saved_link_templates():
                menu.addAction(template.name, self.guarded(lambda k=i, item=template: self.apply_link_template(k, item, link_templates_path())))
            if menu.actions():
                menu.addSeparator()
            menu.addAction('导入模板', self.guarded(lambda k=i: self.import_link_template(k)))
            menu.addAction('保存模板', self.guarded(lambda k=i: self.save_current_link_template(k)))
            menu.addAction('导出模板', self.guarded(lambda k=i: self.export_current_link_template(k)))
            template_button.setMenu(menu)
            keys = []
            derived_bandwidth = not threshold and value(req.values, 'bandwidth_mhz') is None
            if not rate_search:
                keys.append('rate_mbps')
            if not threshold:
                keys.extend(('modulation', 'required_snr'))
                if not rate_search:
                    keys.append('bandwidth_mhz')
                if rate_search or derived_bandwidth:
                    keys.extend(('bits_per_symbol', 'phy_efficiency', 'bandwidth_factor'))
            elif not by_profile:
                keys.append('receiver_threshold')
            for key in (*keys, 'extra_loss', 'beam_loss'):
                if key == 'required_snr':
                    heading = QLabel('自动给出', objectName='sectionTitle')
                    form.addRow(heading)
                    self.auto_sections.append((heading,tuple((scope,k) for k in ('required_snr','bandwidth_mhz',
                                                                                'bits_per_symbol','phy_efficiency','bandwidth_factor'))))
                if key == 'extra_loss':
                    form.addRow(section_title('其他损耗', '填写尚未计入的衰减，留空按 0 dB。'))
                label, unit = REQ_FIELDS[key]
                if key == 'modulation':
                    current = value(req.values, key)
                    selected = current if current in profiles or current is None else 'custom'
                    choices = {name: name for name in profiles} | {'custom': '自定义…'}
                    buttons = Segments(choices, selected, columns=4, allow_empty=True)
                    buttons.setAccessibleName(label)
                    if selected is not None:
                        item = req.values[key]
                        buttons.group.checkedButton().setToolTip(f'{current} · {STATUS_LABELS[item.status]} · {item.source}')
                    buttons.activated.connect(self.guarded(lambda k=i, group=buttons, options=profiles:
                                                           self.choose_modulation(k, group, options)))
                    req_data[key] = buttons
                    self.fields[scope, key] = (2, buttons, label)
                    line = QHBoxLayout()
                    line.addWidget(buttons)
                    line.addWidget(template_button)
                    line.addStretch()
                    form.addRow(label, line)
                    continue
                editor = req_data[key] = self._add(form, (scope,key), label, unit, req.values.get(key), 2,
                                                  optional=key in ('extra_loss', 'beam_loss'))
                if key == 'bandwidth_mhz':
                    editor.edit.editingFinished.connect(lambda k=i: self.refresh_bandwidth_rows(k))
            form.addRow(section_title('空地项目检查', '按本方向需要勾选并填写。'))
            for key, dependent, name, hint in (
                ('coverage_enabled', 'coverage', '波束要覆盖的角度', '填写规定的覆盖角。'),
                ('guide_enabled', 'guide_threshold', '导引信号检测门限', '填写接收门限，检测结果单独显示。'),
            ):
                unit = REQ_FIELDS[dependent][1]
                caption = f'{name} ({unit})'
                toggle = QCheckBox(caption)
                toggle.setAccessibleName(f'{self.DIRECTIONS[i]} {caption}')
                toggle.setToolTip(hint)
                toggle.setChecked(bool(value(req.values, key, 0)))
                toggle.toggled.connect(self.reconfigure)
                data[i, key] = toggle
                if toggle.isChecked():
                    field = self._add(form, (scope, dependent), name, unit, req.values.get(dependent), 2, row_label=toggle)
                    field.edit.setAccessibleName(f'{self.DIRECTIONS[i]} {name}')
                    req_data[dependent] = field
                else:
                    form.addRow(toggle)
            if rate_search and not by_profile:
                rates = self.plain_field(form, data, f'rates{i}', '速率档 (Mbps)',
                    ', '.join(input_text(value(r.values, 'rate_mbps')) for r in req.rate_options), 2, '例如 100, 250, 500')
                self.fields.pop(('requirements', f'rates{i}'))
                self.fields[scope, 'rate_options'] = (2, rates, '速率档')

    def refresh_bandwidth_rows(self, index):
        editors = self.editors['requirements'][f'direction{index}']
        if ('bits_per_symbol' in editors) == bool(editors['bandwidth_mhz'].edit.text().strip()):
            self.reconfigure()

    def build_scan(self):
        frequency = self._page(3)
        spec = self.scan_spec or ScanSpec()
        data = self.editors['scan'] = {}
        for key, label in (('valley_delta_db','低谷阈值 (dB)'), ('top_n','保留低谷数')):
            field = data[key] = QLineEdit(input_text(getattr(spec,key)))
            field.setAccessibleName(label)
            field.setMaximumWidth(160)
            self.watch(field)
            frequency.addRow(label,field)
        equivalent = QPushButton('计算传播—天线等效损耗')
        equivalent.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        equivalent.clicked.connect(lambda: self.run_job(frequency_view=True))
        frequency.addRow(equivalent)
        grid = QPushButton('运行默认水平网格')
        grid.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        grid.setToolTip('使用独立网格，结果可导出为结果包。')
        grid.clicked.connect(lambda: self.run_job(default_grid=True))
        frequency.addRow(grid)

        form = self._page(4)
        kind = data['kind'] = Segments({'none':'不扫','full':'当前求解量','equivalent':'等效损耗'},
                                       'none' if self.scan_spec is None else 'equivalent' if spec.equivalent_loss else 'full')
        form.addRow('扫描',kind)
        choices = available_axes(self.case,spec.equivalent_loss)
        data['axes'] = []
        data['fixed'] = {}
        for i, item in enumerate(spec.axes):
            if len(data['axes']) < 2 and not item.linked_paths:
                data['axes'].append((i, ScanAxisEditor(item,choices)))
            else:
                data['fixed'][i] = item
        for i in range(2-len(data['axes'])):
            data['axes'].append((len(spec.axes)+i, ScanAxisEditor(None,choices)))
        controls = []
        for index, (_, editor) in enumerate(data['axes'],1):
            form.addRow(f'轴 {index}',editor)
            editor.changed.connect(self.mark_dirty)
            controls.append(editor)
        for original in data['fixed'].values():
            names = [choices.get(p,(p,''))[0] for p in (original.path,*original.linked_paths)]
            summary = QLabel('、'.join(input_text(v) for v in original.values) + ' ' + original.unit, wordWrap=True)
            form.addRow(' ↔ '.join(names),summary)
            controls.append(summary)
        def show_axes():
            mode = kind.currentData()
            for _, editor in data['axes']:
                current = self.case if self._building else self.collect(inspect=True)
                editor.set_choices(available_axes(current, mode == 'equivalent'))
            for widget in controls:
                form.setRowVisible(widget, mode != 'none')
        kind.activated.connect(show_axes)
        kind.activated.connect(self.mark_dirty)
        show_axes()

    @staticmethod
    def _get_values(old, editors, *, inspect=False):
        updated = dict(old)
        for key, editor in editors.items():
            item = editor.get(inspect=inspect)
            if item.value is not None or key in old or item.source != '待填写':
                updated[key] = item
        return updated

    @staticmethod
    def parse(edit, convert=float, *, inspect=False, fallback=None):
        try:
            number = convert(edit.text())
            if isinstance(number, (int, float)) and not isfinite(number):
                raise ValueError
            return number
        except (TypeError, ValueError) as error:
            if inspect:
                return fallback
            raise ValueError(f'{edit.accessibleName()}须填写有效数值。') from error

    def collect_end(self, i, *, inspect=False):
        end = self.case.ends[i]
        data = self.editors['ends'][i]
        antenna = replace(end.antenna, kind=data['antenna'].currentData())
        values = self._get_values(end.values, data['values'], inspect=inspect)
        for key, editor in data['antenna_fields'].items():
            item = editor.get(inspect=inspect)
            original = configured_antenna_input(end, key)
            if item == original or (original is None and item.source == '待填写' and item.value is None):
                continue
            values[key] = item
            antenna = replace(antenna, **{key: 0. if item.value is None else item.value})
        platform = data['platform'].currentData()
        height = values.get('height_msl')
        may_set_height = height is None or height.manual_override is False or (
            height.manual_override is None and height.source == '平台默认值')
        if platform != end.platform and may_set_height:
            values['height_msl'] = trace(2. if platform == 'ground' else 6000., 'm', '平台默认值',
                                         'typical', manual_override=False)
        rf = dict(end.rf)
        for key, editor in data['rf'].items():
            original = end.rf.get(key)
            if original is not None and original.points:
                continue
            item = editor.get(inspect=inspect)
            if original is not None:
                rf[key] = replace(original, single=item)
            elif key in ('gt','eirp') and key in end.values:
                values[key] = item
            elif key == 'gain' and end.antenna.kind == 'other' and original is None:
                if item != configured_antenna_input(end, 'fixed_gain_dbi'):
                    values['fixed_gain_dbi'] = item
                    antenna = replace(antenna, fixed_gain_dbi=item.value or 0.)
            elif item.value is not None or item.source != '待填写':
                rf[key] = FrequencyDependentInput(RF_FIELDS[key], single=item)
        mode = data['power_mode'].currentData() if 'power_mode' in data else end.power_mode
        if mode != 'eirp' and 'per_element' in data and antenna.kind == 'phased_array':
            mode = data['per_element'].currentData()
        backoff = values.get('backoff')
        use_backoff = end.use_p1db
        if 'backoff' in data['values'] and backoff != end.values.get('backoff'):
            use_backoff = backoff is not None and backoff.value is not None
        return replace(end, antenna=antenna, values=values, rf=rf, platform=platform,
                       power_mode=mode,
                       receive_mode=data['receive_mode'].currentData() if 'receive_mode' in data else end.receive_mode,
                       use_p1db=use_backoff)

    def collect_requirements(self, *, inspect=False):
        data = self.editors['requirements']
        reqs = list(self.case.directions)
        for i, req in enumerate(reqs):
            editors = {k: v for k, v in data[f'direction{i}'].items() if k != 'modulation'}
            values = self._get_values(req.values, editors, inspect=inspect)
            for key in ('coverage_enabled', 'guide_enabled'):
                checked = data[i,key].isChecked()
                if checked != bool(value(req.values, key)):
                    values[key] = trace(int(checked), '', manual_override=True)
            for key in ('phy_efficiency', 'bandwidth_factor'):
                number = value(values, key)
                if key in data[f'direction{i}'] and number is not None and not 0 < number <= (1 if key == 'phy_efficiency' else 2):
                    limit = 1 if key == 'phy_efficiency' else 2
                    if not inspect:
                        raise ValueError(f'{FIELD_LABELS[key]}须大于 0 且不超过 {limit}。')
                    values[key] = replace(values[key], value=None)
            options = req.rate_options
            if f'rates{i}' in data:
                rates_widget = data[f'rates{i}']
                saved_rates = ', '.join(input_text(value(option.values, 'rate_mbps')) for option in options)
                if rates_widget.text() != saved_rates or values != req.values:
                    rates = self.parse(rates_widget, axis, inspect=inspect, fallback=())
                    options = tuple(Requirement(put(values, 'rate_mbps', rate, 'Mbps')) for rate in rates)
            reqs[i] = Requirement(values, options)
        return reqs

    def collect(self, *, inspect=False):
        ends = tuple(self.collect_end(i, inspect=inspect) for i in range(2))
        env_ui = self.editors['environment']
        old_env = self.case.environment
        geometry = env_ui['geometry'].currentData()
        objective = self.target.currentData()
        env_inputs = self._get_values(old_env.inputs, {k: v for k, v in env_ui.items() if k in ENV_FIELDS}, inspect=inspect)
        env = replace(old_env, inputs=env_inputs, reference_comparison=env_ui['reference_comparison'].currentData(),
                      use_coordinates=old_env.use_coordinates if self.case.objective == 'distance' else geometry == 'coordinates',
                      distance_mode=old_env.distance_mode if geometry == 'coordinates' else geometry)
        settings = {}
        for key in SETTING_FIELDS:
            control = env_ui[key]
            if isinstance(control, Segments):
                angle = control.currentData()
                if angle != old_env.polarization_deg:
                    settings[key] = trace(angle, '°', '用户选择极化', 'initial', manual_override=True)
            else:
                settings[key] = control.get(inspect=inspect)
        env = with_settings(env, settings)
        data = self.editors['requirements']
        reqs = self.collect_requirements(inspect=inspect)
        flow = self.flow.currentData()
        if flow == 2 and len(reqs) == 1:
            reqs.append(self._inactive_requirement)
        device_end = data['device_end'].currentData() if 'device_end' in data else self.case.device_end
        device_field = data['device_field'].currentData() if 'device_field' in data else self.case.device_field
        if objective == 'device':
            allowed = self.device_choices(ends, flow)
            device_end = device_end if device_end in allowed else next(iter(allowed))
            device_field = device_field if device_field in allowed[device_end] else next(iter(allowed[device_end]))
        collected = replace(self.case, ends=ends, directions=tuple(reqs[:flow]), environment=env, objective=objective,
                       frequencies_ghz=self.parse(data['frequency'], axis, inspect=inspect, fallback=()),
                       target_margin_db=self.parse(data['target'], inspect=inspect, fallback=0.) if data['target'].text().strip() else 0.,
                       device_end=device_end, device_field=device_field,
                       distance_limit_km=self.parse(data['limit'], inspect=inspect, fallback=self.case.distance_limit_km)
                       if 'limit' in data else self.case.distance_limit_km)
        return prepare_case_inputs(collected)

    def collect_scan(self, *, frequency_view=False):
        data = self.editors['scan']
        kind = data['kind'].currentData()
        if kind == 'none' and not frequency_view:
            return None
        axes = {} if frequency_view else dict(data['fixed'])
        if not frequency_view:
            for index, editor in data['axes']:
                if (item := editor.get()) is not None:
                    axes[index] = item
        return ScanSpec(axes=tuple(axes[i] for i in sorted(axes)), equivalent_loss=frequency_view or kind=='equivalent',
                        valley_delta_db=self.parse(data['valley_delta_db']), top_n=self.parse(data['top_n'], int))

    def refresh_geometry_controls(self):
        if self._building:
            return
        case = self.collect(inspect=True)
        if any(active_antenna_fields(old, use_gain=False) != active_antenna_fields(new, use_gain=False)
               for old, new in zip(self.case.ends, case.ends)):
            self.reconfigure()
        elif case.objective == 'device' and self.device_choices(self.case.ends, len(self.case.directions)) != self.device_choices(case.ends, len(case.directions)):
            self.reconfigure()

    def reconfigure(self, *_):
        if not self._building:
            self.mark_dirty()
            QTimer.singleShot(0, self, self.guarded(self.apply_controls))

    def apply_controls(self):
        requirements = self.collect_requirements()
        case, spec = self.collect(), self.collect_scan()
        if len(requirements) == 2 and len(case.directions) == 1:
            self._inactive_requirement = requirements[1]
        self.set_case(case, spec)

    @staticmethod
    def restyle(widget, name, value):
        if widget.property(name) != value:
            widget.setProperty(name, value)
            widget.style().unpolish(widget)
            widget.style().polish(widget)

    def show_weather_selection(self, env):
        panel = self.editors['environment']
        edited = any(setting_input(env, key).manual_override is True for key in SETTING_FIELDS
                     if key.startswith(('rain_', 'fog_')))
        edited |= any(env.inputs[key].manual_override is True for key in
                      ('temperature', 'total_pressure', 'water_vapour_density', 'fog_thickness_m') if key in env.inputs)
        name = env.weather_name or ''
        selected = name if not edited else None
        group = panel['weather'].group
        group.setExclusive(False)
        for button in group.buttons():
            button.setChecked(button.text() == selected)
        group.setExclusive(True)
        saved = panel.get('saved_weather')
        caption = '自定义' if edited else ''
        if not caption and name.startswith('custom:') and (saved is None or saved.findData(name[7:]) < 0):
            caption = name[7:]
        panel['weather_caption'].setText(caption)
        panel['weather_caption'].setVisible(bool(caption))

    def refresh_inputs(self):
        try:
            case = self.collect(inspect=True)
            self.refresh_station_reading(case)
            self.show_weather_selection(case.environment)
            notice = rain_notice(case.environment)
            self.weather_notice.setText(notice)
            self.weather_notice.setVisible(bool(notice))
            for key in SETTING_FIELDS:
                control = self.editors['environment'][key]
                if isinstance(control, TraceEdit):
                    control.show_automatic(setting_input(case.environment, key))
            for key, item in case.environment.inputs.items():
                if key in ENV_FIELDS and key in self.editors['environment']:
                    self.editors['environment'][key].show_automatic(item)
            for i, end in enumerate(case.ends):
                for name in ('values', 'antenna_fields'):
                    for key, editor in self.editors['ends'][i][name].items():
                        editor.show_automatic(end.values.get(key))
            scan = self.editors['scan']
            scan_choices = available_axes(case, scan['kind'].currentData() == 'equivalent')
            for _, editor in scan['axes']:
                editor.set_choices(scan_choices)
            raw_missing = {(scope,key) for scope,key,_ in required_inputs(case)}
            missing = {key for key in raw_missing if key in self.fields}
            missing.update((scope,'gain') for scope,key in raw_missing if key == 'fixed_gain_dbi' and (scope,'gain') in self.fields)
            for heading, keys in self.auto_sections:
                count = 0
                for key in keys:
                    entry = self.fields.get(key)
                    if entry and isinstance(entry[1],TraceEdit) and entry[1].get(inspect=True).manual_override is True:
                        count += 1
                heading.setText((f'自动给出 · 已手改 {count} 项' if count else '自动给出') + '  ⓘ')
                heading.setToolTip('灰字为自动值。手改值随方案保存。')
            for i,end in enumerate(case.ends):
                panel = self.editors['ends'][i]
                if 'band_hint' in panel:
                    bands = [band for profile in end.rate_profiles for band in profile.bands_ghz]
                    unsupported = [f for f in case.frequencies_ghz if not any(lo <= f <= hi for lo,hi in bands)]
                    text = '支持 '+band_text(bands) if bands else ''
                    if bands and unsupported:
                        text += '，超出频段 ' + '、'.join(f'{f:g}' for f in unsupported[:4]) + ' GHz'
                    panel['band_hint'].setText(text)
                    panel['band_hint'].setStyleSheet('color:#9f2826' if bands and unsupported else '')
                    panel['band_hint'].setVisible(bool(text))
                for key, spec in end.rf.items():
                    entry = self.fields.get((f'end{i}',key))
                    if spec.points and entry and (f'end{i}',key) in missing:
                        entry[1].setToolTip(f'曲线覆盖 {spec.points[0].frequency_ghz:g}–{spec.points[-1].frequency_ghz:g} GHz')
            if not case.frequencies_ghz:
                missing.add(('requirements', 'frequency'))
            self.update_preview(case)
            visible_beamwidth = False
            for index, end in enumerate(case.ends):
                field = self.editors['ends'][index]['values'].get('beamwidth_deg')
                if field is not None:
                    active = bool(value(end.values, 'pointing_error_deg', 0))
                    field.setVisible(active)
                    visible_beamwidth |= active
            if hasattr(self, 'beamwidth_label') and any(end.antenna.kind == 'other' for end in case.ends):
                self.beamwidth_label.setVisible(visible_beamwidth)
        except (ValueError, TypeError, ArithmeticError):
            return
        ordered = [key for key in self.fields if key in missing]
        if ordered != self._missing:
            self._missing_cursor = 0
        self._missing = ordered
        totals = [0] * len(self.pages)
        for key,(tab,field,_) in self.fields.items():
            control = field.edit if isinstance(field,TraceEdit) else field
            targets = control.group.buttons() if isinstance(control, Segments) else (control,)
            for target in targets:
                self.restyle(target, 'requiredMissing', key in missing)
            totals[tab] += int(key in missing)
        for tab,(label,count) in enumerate(zip(self.PAGE_NAMES,totals)):
            self.tabs.setTabText(tab, f'{label} · {count}' if count else label)
        self.missing_button.setText(f'还差 {len(missing)} 项 ›')
        self.missing_button.setVisible(bool(missing))
        self.refresh_diagram(case)

    def mark_dirty(self):
        if self._building:
            return
        self._unsaved = True
        if self.payload is not None:
            self._stale = True
            self.stale_banner.show()
            self.stale_effect.setEnabled(True)
            self.refresh_arrows()
            self.right.setEnabled(False)
            self.typical_button.setEnabled(False)
        self.setWindowTitle('链路预算 · 未保存')
        self.update_exports()
        self._refresh.start()

    def update_exports(self):
        valid = self.job is None and self.payload is not None and not self._stale
        self.file_buttons[2].setEnabled(valid and bool(self.payload[1].rows))
        self.file_buttons[3].setEnabled(valid and self.payload[2] is not None)

    def can_discard(self):
        if not self._unsaved:
            return True
        box = QMessageBox(QMessageBox.Icon.Question, '方案未保存', '保存当前方案？', parent=self)
        save = box.addButton('保存', QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton('放弃修改', QMessageBox.ButtonRole.DestructiveRole)
        box.addButton('取消', QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return box.clickedButton() == discard or (box.clickedButton() == save and self.save())

    def new_case(self):
        if self.can_discard():
            self.set_case(blank_case(), fresh=True)
            self.tabs.setCurrentIndex(0)

    def open_example(self, factory):
        if self.can_discard():
            self.set_case(factory(), fresh=True)
            self.tabs.setCurrentIndex(0)


    def apply_weather(self, name):
        if name not in WEATHER_PRESETS:
            return
        case = self.collect()
        self.set_case(replace(case, environment=preset_environment(case.environment, name)), self.collect_scan())

    def apply_custom_weather(self, name):
        item = next((entry for entry in load_custom_weather() if entry.name == name), None)
        if item is None:
            return
        case = self.collect()
        env = case.environment
        source = f'天气模板 · {name}'
        values = dict(env.inputs)
        for key, number, unit in (
            ('temperature', item.temperature_c + 273.15, 'K'), ('total_pressure', item.pressure_hpa, 'hPa'),
            ('water_vapour_density', humidity_density(item.temperature_c, item.relative_humidity_pct, item.pressure_hpa), 'g/m³'),
        ):
            if key not in values or (values[key].manual_override is not True and values[key].status != 'field_measured'):
                values[key] = trace(number, unit, source, 'derived' if key == 'water_vapour_density' else 'initial',
                                    manual_override=False)
        settings = {key: trace(number, SETTING_FIELDS[key][1], source, manual_override=False)
                    for key, number in (('rain_intensity', item.rain_rate_mm_per_h),
                                        ('fog_intensity', item.fog_liquid_water_g_per_m3))
                    if setting_input(env, key).manual_override is not True}
        env = replace(with_settings(env, settings), inputs=values, weather_name='custom:' + name, rain_top_method=None)
        self.set_case(replace(case, environment=env), self.collect_scan())

    def save_weather(self):
        try:
            case = self.collect()
            inputs = case.environment.inputs
            temp, pressure, density = (value(inputs, key) for key in ('temperature', 'total_pressure', 'water_vapour_density'))
            if None in (temp, pressure, density) or pressure <= 0:
                raise ValueError('请填写参考温度、总气压和水汽密度。')
            celsius = temp-273.15
            saturated = humidity_density(celsius, 100., pressure)
            relative = 100*density/saturated
            if not 0 <= relative <= 100:
                raise ValueError('相对湿度超出 0–100%。')
            name, ok = QInputDialog.getText(self, '保存天气', '名称')
            if ok and name.strip():
                name = name.strip()
                existing = all_weather_templates()
                if any(w.name == name for w in existing):
                    raise ValueError('天气名称已存在。')
                weather = WeatherTemplate(name, celsius, relative, case.environment.rain.intensity,
                                          case.environment.fog.intensity, pressure)
                save_custom_weather([*load_custom_weather(), weather])
                self.case=case
                self.build_environment()
                self.statusBar().showMessage('天气已保存')
        except (OSError, ValueError, TypeError) as error:
            self.show_error(error, dialog=True)

    def choose_modulation(self, index, group, profiles):
        choice = group.currentData()
        old = value(self.case.directions[index].values, 'modulation')
        # Keep the saved selection if editing is cancelled or another input fails validation.
        if old is None:
            group.clear_selection()
        else:
            group.setCurrentIndex(group.findData(old if old in profiles else 'custom'))
        if choice in profiles:
            self.apply_modulation(index, profiles[choice])
            return
        text, accepted = QInputDialog.getText(self, '自定义调制编码', '调制编码', text=old or '')
        if not accepted or not text.strip():
            return
        case = self.collect()
        reqs = list(case.directions)
        values = {k: v for k, v in reqs[index].values.items()
                  if k not in ('modulation_template', 'modulation_level', 'modulation_notes')}
        values['modulation'] = trace(text.strip(), 'text', '用户录入', 'initial', manual_override=True)
        reqs[index] = replace(reqs[index], values=values)
        self.set_case(replace(case, directions=tuple(reqs)), self.collect_scan())

    def apply_modulation(self, index, profile, template_name='自研基带-默认', level=None):
        case = self.collect()
        reqs = list(case.directions)
        ends = list(case.ends)
        level = level or profile.level or profile.modulation
        source = f'调制模板 · {template_name} · {level}'
        if profile.notes:
            source += f' · {profile.notes}'
        req = reqs[index]
        def updated(requirement):
            return apply_modulation_values(requirement.values, profile, template_name, level, source)
        options = tuple(replace(option, values=updated(option)) for option in req.rate_options)
        reqs[index] = replace(req, values=updated(req), rate_options=options)
        backoff = ends[index].values.get('backoff')
        if ends[index].use_p1db and accepts_modulation_default(backoff):
            item = trace(profile.p1db_backoff_db, 'dB', source, 'typical', manual_override=False)
            ends[index] = replace(ends[index], values={**ends[index].values, 'backoff': item})
        self.set_case(replace(case, ends=tuple(ends), directions=tuple(reqs)), self.collect_scan())
        self.statusBar().showMessage('已套用调制模板')

    def apply_link_template(self, index, template, path=None):
        if template.device_profile:
            case = self.collect()
            ends = list(case.ends)
            profile = dict(rate_profiles=tuple(template.device_profile.profiles),
                           rate_profile_name=template.device_profile.name,
                           rate_profile_filename=path.name if path else '',
                           rate_profile_sha256=sha256(path.read_bytes()).hexdigest() if path else '')
            ends[index] = replace(ends[index], **profile)
            ends[1-index] = replace(ends[1-index], receive_mode='threshold', **profile)
            self.set_case(replace(case, ends=tuple(ends)), self.collect_scan())
            self.statusBar().showMessage('已更新规格表和接收填法')
            return
        profiles = template.modulation_profiles
        if profiles:
            levels = [p.level or p.modulation for p in profiles]
            # Old tables may contain several coding rates with the same modulation name.
            if len(set(levels)) != len(levels):
                levels = [f'{ordinal} · {label}' for ordinal, label in enumerate(levels, 1)]
            level, ok = QInputDialog.getItem(self, template.name, '档位', levels, editable=False)
            if ok:
                self.apply_modulation(index, profiles[levels.index(level)], template.name, level)

    def import_link_template(self, index):
        name, _ = QFileDialog.getOpenFileName(self,'导入链路模板','','Excel / CSV (*.xlsx *.csv)')
        if name:
            try:
                path = Path(name)
                self.apply_link_template(index, load_link_template(path), path)
            except (ValueError, OSError, TypeError) as error:
                self.show_error(error, dialog=True)

    def current_link_template(self, index, name):
        from .device_profiles import DeviceProfile
        case = self.collect()
        receiver = case.ends[1-index]
        if receiver.receive_mode=='threshold' and receiver.rate_profiles:
            return LinkTemplate(name, 'receiver_threshold', device_profile=DeviceProfile(name,list(receiver.rate_profiles)))
        req = case.directions[index].values
        modulation, bits, snr = (value(req, key) for key in ('modulation', 'bits_per_symbol', 'required_snr'))
        if None in (modulation, bits, snr):
            raise ValueError('请填写调制编码、每符号比特数和所需 SNR。')
        profile = ModulationProfile(modulation, int(bits), snr, value(case.ends[index].values, 'backoff', 0.) or 0.,
                                    phy_efficiency=value(req, 'phy_efficiency'), bandwidth_factor=value(req, 'bandwidth_factor'),
                                    level=value(req, 'modulation_level') or '', notes=value(req, 'modulation_notes') or '')
        return LinkTemplate(name, 'snr_backoff', [profile])

    def save_current_link_template(self, index):
        name, ok = QInputDialog.getText(self, '保存链路模板', '名称')
        if ok and name.strip():
            try:
                if any(t.name == name.strip() for t in load_saved_link_templates()):
                    raise ValueError('链路模板名称已存在。')
                save_link_template(self.current_link_template(index, name.strip()))
                self.reconfigure()
                self.statusBar().showMessage('链路模板已保存')
            except (ValueError, OSError, TypeError) as error:
                self.show_error(error, dialog=True)

    def export_current_link_template(self, index):
        name, _ = QFileDialog.getSaveFileName(self,'导出链路模板','链路模板.xlsx','Excel (*.xlsx)')
        if name:
            try:
                export_link_template(Path(name), self.current_link_template(index, Path(name).stem))
            except (ValueError, OSError, TypeError) as error:
                self.show_error(error, dialog=True)

    def update_preview(self, case):
        for i, end in enumerate(case.ends):
            frequency = next(iter(case.frequencies_ghz), None)
            gain = _gain(end, frequency, f'end{i}', set()) if frequency is not None else None
            text = '—'
            if gain is not None:
                text = f'{frequency:g} GHz   {gain:.2f} dBi'
                if not end.antenna_gain_points and value(end.values, 'reference_gain') is None:
                    width = antenna_hpbw_deg(np.array([frequency]), end.antenna)[0]
                    if np.isfinite(width):
                        text += f'   波束宽度 {width:.2f}°'
            self.editors['ends'][i]['preview'].setText(text)

    def _update_end(self, index, **fields):
        case = self.collect()
        ends = list(case.ends)
        ends[index] = replace(ends[index], **fields)
        self.set_case(replace(case, ends=tuple(ends)), self.collect_scan())

    def choose_device(self, index, group):
        devices = list_devices(group)
        if not devices:
            self.statusBar().showMessage('设备库中没有此类设备')
            return
        labels = [f'{d.name} · {d.filename}' for d in devices]
        selected, ok = QInputDialog.getItem(self, '从设备库选', '设备', labels, editable=False)
        if ok:
            case = self.collect()
            ends = list(case.ends)
            ends[index] = copy_to_end(ends[index], devices[labels.index(selected)])
            self.set_case(replace(case, ends=tuple(ends)), self.collect_scan())

    def import_rf(self, key):
        name, _ = QFileDialog.getOpenFileName(self, '导入器件曲线', '', '曲线表 (*.xlsx *.csv)')
        if name:
            index = int(key[0][-1])
            end = self.collect().ends[index]
            path = Path(name)
            try:
                curve = load_rf_curve(path, key[1])
            except ValueError as error:
                if '曲线列缺失' not in str(error):
                    raise
                source, ok = QInputDialog.getText(self, '用户曲线', '来源', text=path.name)
                if not ok:
                    return
                curve = load_rf_curve(path, key[1], user_source=source)
            updates = dict(rf={**end.rf, key[1]:curve})
            if key[1] == 'gain':
                updates.update(antenna_gain_points=(), gain_curve_filename='', gain_curve_sha256='')
            self._update_end(index, **updates)

    def clear_rf(self, key):
        index = int(key[0][-1])
        end = self.collect().ends[index]
        self._update_end(index, rf={**end.rf, key[1]:FrequencyDependentInput(RF_FIELDS[key[1]], single=trace(None, RF_FIELDS[key[1]]))})

    def rf_template(self, key):
        name, _ = QFileDialog.getSaveFileName(self, '保存器件曲线模板', '器件曲线模板.xlsx', 'Excel (*.xlsx)')
        if name:
            from .device_templates import export_user_curve_template
            export_user_curve_template(Path(name))

    def import_gain(self, index):
        name, _ = QFileDialog.getOpenFileName(self, '导入增益曲线', '', '曲线表 (*.xlsx *.csv)')
        if name:
            from .gain_curves import load_gain_curve
            path = Path(name)
            curve = load_gain_curve(path)
            points = tuple(sorted((float(f), float(g)) for f, g in zip(curve.frequency_ghz, curve.gain_dbi)))
            self._update_end(index, antenna_gain_points=points, gain_curve_filename=path.name,
                             gain_curve_sha256=sha256(path.read_bytes()).hexdigest())

    def clear_gain(self, index):
        end = self.collect().ends[index]
        self._update_end(index, antenna_gain_points=(), gain_curve_filename='', gain_curve_sha256='',
                         values={k:v for k,v in end.values.items() if k not in ('reference_gain','reference_frequency')})

    def set_gain_reference(self, index):
        case = self.collect()
        frequency, ok = QInputDialog.getDouble(self, '参考频点', '频率 (GHz)', next(iter(case.frequencies_ghz), 110.), 1, 1000, 3)
        if ok:
            gain, ok = QInputDialog.getDouble(self, '参考增益', '增益 (dBi)', 35, -100, 100, 3)
            if ok:
                end = case.ends[index]
                self._update_end(index, antenna_gain_points=(), gain_curve_filename='', gain_curve_sha256='',
                                 values={**end.values, 'reference_gain':trace(gain, 'dBi', '用户录入'),
                                         'reference_frequency':trace(frequency, 'GHz', '用户录入')})

    def gain_target(self, index):
        from .calculations import aperture_diameter_for_gain_m, phased_array_elements_for_gain
        case = self.collect()
        end = case.ends[index]
        if end.antenna.kind not in ('cassegrain','phased_array'):
            raise ValueError('请选择反射面或相控阵。')
        if not case.frequencies_ghz:
            raise ValueError('请填写频率。')
        f = case.frequencies_ghz[0]
        gain, ok = QInputDialog.getDouble(self,'目标增益',f'{f:g} GHz 增益 (dBi)',35,-100,100,3)
        if ok:
            field = 'diameter_m' if end.antenna.kind=='cassegrain' else 'element_count'
            if field == 'diameter_m' and end.antenna.aperture_efficiency_pct <= 0:
                raise ValueError('请填写孔径效率。')
            number = (float(aperture_diameter_for_gain_m(f,gain,end.antenna.aperture_efficiency_pct)) if field=='diameter_m'
                      else phased_array_elements_for_gain(gain,end.antenna))
            self._update_end(index, antenna=replace(end.antenna, **{field:number}),
                             values={**end.values, field:trace(number, 'm' if field=='diameter_m' else '', '由目标增益反推', 'derived')})

    def toggle_gain(self, index, checked):
        end = self.collect().ends[index]
        rf = dict(end.rf)
        if checked:
            rf['gain'] = FrequencyDependentInput('dBi', single=trace(None, 'dBi', '待填写'))
        else:
            rf.pop('gain',None)
        self._update_end(index, rf=rf, antenna_gain_points=(), gain_curve_filename='', gain_curve_sha256='',
                         values={k:v for k,v in end.values.items() if k not in ('reference_gain','reference_frequency')})

    def edit_profile(self, index):
        from .profile_editor import ProfileEditor
        dialog = ProfileEditor(self.collect().ends[index], self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.set_profiles(index, dialog.profile)

    def import_profile(self, index):
        name, _ = QFileDialog.getOpenFileName(self, '导入规格表', '', '规格表 (*.xlsx *.csv)')
        if name:
            path = Path(name)
            self.set_profiles(index, load_device_profile(path), path)

    def set_profiles(self, index, item, path=None):
        self._update_end(index, rate_profiles=tuple(item.profiles) if item else (),
                         rate_profile_name=item.name if item else '', rate_profile_filename=path.name if path else '',
                         rate_profile_sha256=sha256(path.read_bytes()).hexdigest() if path else '')

    def profile_template(self):
        name,_=QFileDialog.getSaveFileName(self,'保存规格表模板','设备规格表.xlsx','Excel (*.xlsx)')
        if name:
            export_rate_profile_template(Path(name))

    def set_busy(self, busy):
        for widget in (*self.file_buttons[:2], *self.endpoint, self.new_button, self.save_as_button, self.flow,
                       self.target, self.split, self.run_button, self.missing_button):
            widget.setEnabled(not busy)
        self.cancel_button.setVisible(busy)
        self.update_exports()

    def run_job(self, checked=False, *, default_grid=False, frequency_view=False):
        if self.job:
            return
        self.error_banner.hide()
        try:
            case, spec = (self.case, None) if default_grid else (self.collect(), self.collect_scan(frequency_view=frequency_view))
            if spec is not None:
                validate_scan(case, spec)
        except (ValueError, TypeError, ArithmeticError) as error:
            self.failed(str(error))
            return
        self.job = CalculationJob(case, spec, default_grid)
        self.job.events.finished.connect(self.finish)
        self.job.events.failed.connect(self.failed)
        self.job.events.progress.connect(lambda i,n: self.statusBar().showMessage(f'扫描 {i:,} / {n:,}'))
        self.set_busy(True)
        self.statusBar().showMessage('计算中')
        QThreadPool.globalInstance().start(self.job)

    def failed(self, message):
        self.job = None
        self._stale = self.payload is not None
        self.set_busy(False)
        self.statusBar().clearMessage()
        self.show_error(message)
        self.heading.setText('计算失败')

    def finish(self, payload):
        self.job = None
        self.payload = payload
        case, result, scan, spec = payload
        self.selected_budget = None
        self._stale = False
        self.stale_banner.hide()
        self.stale_effect.setEnabled(False)
        self.error_banner.hide()
        self.right.setEnabled(True)
        self.set_busy(False)
        self.set_results_visible(True)
        self.result_note.clear()
        self.budget.setRowCount(0)
        self.plot.hide()
        self.valleys.hide()
        self.statusBar().clearMessage()
        self.set_typical_result(result)
        best = result.best
        title, unit = solution_name(case)
        self.display_rows = result.rows
        if isinstance(scan, ScanResult):
            if scan.is_equivalent_loss:
                title, unit = '等效损耗','dB'
            best = scan.best
            if spec.axes:
                self.display_rows = scan.rows
            else:
                self.display_rows = scan.preview or [dict(frequency_ghz=f,solution=None) for f in case.frequencies_ghz]
        if best:
            verdict = ''
            if case.objective=='margin' and not (isinstance(scan, ScanResult) and scan.is_equivalent_loss):
                verdict = ' · 已达标' if best['solution']>=case.target_margin_db else ' · 未达标'
            self.heading.setText(f'最佳 {shown(best["frequency_ghz"])} GHz · {title} {shown(best["solution"])} {unit}{verdict}')
        elif case.objective == 'distance' and self.display_rows and all(
                row.get('reason') == '搜索上限仍满足目标余量' for row in self.display_rows):
            self.heading.setText(f'到搜索上限 {shown(case.distance_limit_km)} km 仍达标')
        else:
            self.heading.setText('暂无可比较的频点' if result.rows else '默认水平网格')
        is_sweep = isinstance(scan, ScanResult) and bool(spec.axes)
        self.summary.blockSignals(True)
        try:
            headers = (['工况'] if is_sweep else []) + ['频率 (GHz)', f'{title} ({unit})']
            show_direction = scan is None and len(case.directions) > 1
            show_residual = scan is None and case.objective != 'margin'
            show_reason = any(row.get('reason') for row in self.display_rows)
            if show_direction:
                headers.append('较差方向')
            if show_residual:
                headers.append('余量 (dB)')
            if show_reason:
                headers.append('原因')
            def summary_row(row):
                cells = [self.slice_name(row, scan.axis_labels)] if is_sweep else []
                cells.extend((row['frequency_ghz'],row['solution']))
                if show_direction:
                    cells.append(row.get('weaker_direction'))
                if show_residual:
                    cells.append(row.get('weaker_margin_db'))
                if show_reason:
                    cells.append(row.get('reason'))
                return cells
            self._table(self.summary, headers, [summary_row(row) for row in self.display_rows[:2000]])
        finally:
            self.summary.blockSignals(False)
        self.summary.setVisible(bool(self.display_rows))
        self.budget.setVisible(bool(result.rows))
        if scan is not None:
            self.show_scan(scan)
        if self.display_rows:
            self.best_summary_row = next((i for i, row in enumerate(self.display_rows[:2000]) if row is best or
                                          (not is_sweep and best and row['frequency_ghz'] == best['frequency_ghz'])), None)
            idx = self.best_summary_row if self.best_summary_row is not None else 0
            self.summary.blockSignals(True)
            self.summary.setCurrentCell(idx,0)
            self.summary.blockSignals(False)
            self.select_result(idx)
        else:
            self.refresh_arrows()

    def set_typical_result(self, result):
        self.active_typical = result
        self.typical_button.setText(f'用了 {len(result.typical_inputs)} 个典型值 ›')
        self.typical_button.setVisible(bool(result.rows))
        self.typical_button.setEnabled(bool(result.typical_inputs))

    def show_typical_inputs(self):
        if self.payload is None or self._stale:
            return
        lines = [f'{scope} · {label}　{shown(item.value)} {item.unit}　{item.source}'
                 for scope, label, item in typical_details(self.active_typical)]
        if lines:
            QMessageBox.information(self, '本次使用的典型值', '\n'.join(lines))

    @staticmethod
    def slice_name(row, labels=None):
        return ' · '.join(f'{name} {shown(row[key])}' for key,name in (labels or SCAN_FIELDS).items() if row.get(key) is not None)

    def show_scan(self, scan):
        if isinstance(scan,ScanResult):
            valleys = [(self.slice_name(r,scan.axis_labels),r['f_min_ghz'],r['minimum_loss_db'],r['f_left_ghz'],r['f_right_ghz'])
                       for r in scan.valleys[:2000]]
            count = scan.points
        else:
            surface = next(iter(scan.typical_surfaces.values()),None)
            if surface is not None:
                points = [{'frequency_ghz':f,'solution':v} for f,v in zip(surface.frequency_ghz,surface.equivalent_loss_db[:,0])]
                self.plot.series(points,'传播—天线等效损耗 (dB)','frequency_ghz','频率 (GHz)',None,
                                 caption=f'距离 {shown(surface.distance_km[0])} km')
            valleys = [(self.slice_name(r),r.get('f_min_ghz'),r.get('L_min_db'),r.get('f_left_1db_ghz'),r.get('f_right_1db_ghz'))
                       for r in scan.valley_rows[:2000]]
            config = scan.config
            count = len(scan.frequency_ghz)*len(scan.distance_km)*len(scan.diameter_m)*len(config.weather_scenarios)*len(config.pointing_errors_deg)
        if valleys:
            self._table(self.valleys, ('工况', '低谷 (GHz)', '损耗 (dB)', '左端 (GHz)', '右端 (GHz)'), valleys)
            self.valleys.show()
        self.statusBar().showMessage(f'扫描完成 · {count:,} 点')

    def selected_case_and_plot(self, row):
        case, result, scan, spec = self.payload
        entry = self.display_rows[row]
        f = entry['frequency_ghz']
        title, unit = solution_name(case)
        metric = f'{title} ({unit})'
        target = case.target_margin_db if case.objective == 'margin' else None
        xkey, xlabel, current = 'frequency_ghz', '频率 (GHz)', f
        points = result.rows if len(result.rows) >= 3 else []
        trial = case
        if isinstance(scan,ScanResult):
            if scan.is_equivalent_loss:
                metric, target = '传播—天线等效损耗 (dB)', None
            if spec.axes:
                numbers = tuple(entry[axis_key(a.path)] for a in spec.axes)
                trial = at_settings(case,spec.axes,numbers)
                varying = next((a for a in spec.axes if len(a.values)>1),None)
                if varying is not None:
                    xkey = axis_key(varying.path)
                    xlabel, current = scan.axis_labels[xkey],entry[xkey]
                    others = tuple(axis_key(a.path) for a in spec.axes if a is not varying)
                    points = [r for r in scan.rows if all(r[k] == entry[k] for k in others)]
                else:
                    points = scan.preview if len(case.frequencies_ghz)>=3 else []
                if f is not None:
                    result = calculate(replace(trial,frequencies_ghz=(f,)))
            else:
                points = scan.preview if len(case.frequencies_ghz)>=3 else []
        margin_plot = case.objective == 'margin' and (scan is None or isinstance(scan, ScanResult) and not scan.is_equivalent_loss)
        self.plot.series(points, '余量 (dB)' if margin_plot else metric, xkey, xlabel, current,
                         target=target, direction_lines=margin_plot)
        return trial, result, next((r for r in result.rows if r['frequency_ghz']==f),None)

    @staticmethod
    def _table(widget, headers, rows):
        widget.clear()
        widget.setColumnCount(len(headers))
        widget.setRowCount(len(rows))
        # Reserve the scarce width for the measurements. Keep both the quantity
        # and its unit readable when the result pane has four or more columns.
        captions = []
        for title in headers:
            name, separator, unit = title.partition(' (')
            if separator and len(headers) >= 4:
                name = name.replace('最大地表距离', '地表距离').replace(' 端', ' 端\n').rstrip()
                captions.append(f'{name}\n({unit}')
            else:
                captions.append(title)
        widget.setHorizontalHeaderLabels(captions)
        for index, title in enumerate(headers):
            widget.horizontalHeaderItem(index).setToolTip(title)
        widget.setWordWrap(True)
        widget.setTextElideMode(Qt.TextElideMode.ElideNone)
        widget.horizontalHeader().setMinimumSectionSize(42)
        widget.setAlternatingRowColors(True)
        widget.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        widget.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        widget.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        widget.verticalHeader().hide()
        for i, row in enumerate(rows):
            for j, item in enumerate(row):
                text = shown(item)
                cell = QTableWidgetItem(text)
                cell.setToolTip(text)
                widget.setItem(i, j, cell)
        widget.resizeRowsToContents()

    def select_result(self, row, *_):
        if self.payload is None or self._stale or not 0 <= row < len(self.display_rows):
            return
        case, result, sample = self.selected_case_and_plot(row)
        self.selected_budget = sample
        if sample is None:
            self.budget.setRowCount(0)
            self.typical_button.hide()
            self.result_note.setText('当前工况无可用结果')
            self.refresh_arrows()
            return
        self.set_typical_result(result)
        budgets = sample['budgets']
        fields = BUDGET_FIELDS
        power_row = None
        detail = []
        starts = {'transmit_power_dbm':'发射', 'fspl_db':'路径', 'receive_gain_dbi':'接收', 'bandwidth_hz':'噪声与余量'}
        section_rows = []
        receivers = [case.ends[1-i].receive_mode for i in range(len(budgets))]
        for key, label in fields:
            if key == 'receiver_threshold_dbm' and 'threshold' not in receivers:
                continue
            if key == 'guide_detectable' and not any(value(req.values,'guide_enabled') for req in case.directions):
                continue
            if all(mode == 'threshold' for mode in receivers) and key in ('atmospheric_brightness_k','system_noise_temperature_k','noise_power_dbm',
                                                                          'actual_snr_db','required_snr_db','cno_dbhz','gt_dbk','eirp_plus_gt'):
                continue
            if key in starts:
                section_rows.append(len(detail))
                detail.append((starts[key],))
                if key == 'fspl_db':
                    for k, name, factor in (('surface_distance_m','地表距离 (km)',.001),
                                             ('distance_m','路径长度（斜距） (km)',.001),
                                             ('minimum_altitude_m','路径最低点海拔 (m)',1.)):
                        value_at_frequency = sample.get(k, budgets[0].get(k))
                        detail.append((name, *([None if value_at_frequency is None else value_at_frequency * factor]*len(budgets))))
            if key == 'transmit_power_dbm':
                power_row = len(detail)
            detail.append((label, *(budget_value(b, key) for b in budgets)))
        self._table(self.budget, ('预算项', *(b['direction'] for b in budgets)), detail)
        if power_row is not None:
            for column, budget in enumerate(budgets, 1):
                if budget['power_mode'] == 'per_element':
                    cell = self.budget.item(power_row, column)
                    cell.setToolTip('单阵元发射功率 (dBm)')
                    cell.setData(Qt.ItemDataRole.AccessibleDescriptionRole, cell.toolTip())
        self.budget.clearSpans()
        for index in section_rows:
            self.budget.setSpan(index, 0, 1, len(budgets)+1)
            self.budget.item(index, 0).setBackground(QColor('#e7efee'))
        self.budget.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.budget.setColumnWidth(0, 205)
        self.budget.resizeRowsToContents()
        self.refresh_arrows(budgets)
        available = sample.get('weaker_margin_db')
        target = case.target_margin_db
        goal = f'目标余量 {shown(target)} dB'
        verdict_in_heading = case.objective == 'margin' and row == self.best_summary_row
        if available is not None and not verdict_in_heading:
            # A solved root may lie just below the target by numerical roundoff.
            at_root = (case.objective in ('distance', 'device') and sample.get('solution') is not None
                       and isclose(available, target, rel_tol=0., abs_tol=1e-6))
            goal += ' · ' + ('已达标' if available >= target or at_root else '未达标')
        tags = tuple(dict.fromkeys(sample['warnings'])) + tuple(assumption_labels(sample, len(result.rows)>1))
        scan = self.payload[2]
        if isinstance(scan, ScanResult) and scan.is_equivalent_loss:
            self.result_note.clear()
        else:
            self.result_note.setText(goal)
        self.result_note.setToolTip(' · '.join(tags))

    def focus_missing(self):
        if not self._missing:
            return
        key = self._missing[self._missing_cursor % len(self._missing)]
        self._missing_cursor += 1
        tab, field, _ = self.fields[key]
        self.tabs.setCurrentIndex(tab)
        edit = field.edit if isinstance(field, TraceEdit) else field
        self.pages[tab].ensureWidgetVisible(edit)
        edit.setFocus()
        if isinstance(edit, QLineEdit):
            edit.selectAll()

    def load(self):
        if not self.can_discard():
            return
        name, _ = QFileDialog.getOpenFileName(self, '打开方案', '', '方案 (*.json)')
        if name:
            self.set_case(*load_case(name, with_scan=True), fresh=True)
            self.case_path = Path(name)
            self.tabs.setCurrentIndex(0)

    def save(self):
        return self.write_case(self.case_path) if self.case_path is not None else self.save_as()

    def save_as(self):
        name, _ = QFileDialog.getSaveFileName(self, '另存方案', str(self.case_path or '链路方案.json'), '方案 (*.json)')
        return self.write_case(Path(name)) if name else False

    def write_case(self, path):
        save_case(path, self.collect(), self.collect_scan())
        self.case_path = path
        self._unsaved = False
        self.setWindowTitle('链路预算 · ' + path.stem)
        self.statusBar().showMessage('方案已保存')
        return True

    def export(self):
        if self.payload is None or self._stale:
            return
        name,_=QFileDialog.getSaveFileName(self,'导出 Excel','链路预算.xlsx','Excel (*.xlsx)')
        if name:
            try:
                case,result,scan,_=self.payload
                export_excel(case,result,name,scan if isinstance(scan,ScanResult) else None)
                self.statusBar().showMessage('Excel 已导出')
            except (ValueError,OSError) as error:
                QMessageBox.warning(self,'导出 Excel',str(error))

    def export_bundle(self):
        if self.payload is None or self._stale or self.payload[2] is None:
            return
        name=QFileDialog.getExistingDirectory(self,'选择结果包位置')
        if name:
            case,result,scan,spec=self.payload
            try:
                if isinstance(scan,ScanResult):
                    directory=Path(name)/datetime.now().strftime('链路扫描_%Y%m%d_%H%M%S_%f')
                    export_scan_bundle(case,result,scan,spec,directory)
                else:
                    from .optimization_exporters import export_optimization_bundle
                    export_optimization_bundle(scan,base_dir=Path(name))
                self.statusBar().showMessage('结果包已导出')
            except (ValueError,OSError) as error:
                QMessageBox.warning(self,'导出结果包',str(error))

    def closeEvent(self,event):
        if not self.can_discard():
            event.ignore()
            return
        if self.job:
            self.job.cancel.set()
        super().closeEvent(event)


def install_theme(app):
    if app.findChild(QTranslator, 'qtBaseChinese') is None:
        translator = QTranslator(app)
        translator.setObjectName('qtBaseChinese')
        if translator.load('qtbase_zh_CN', QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
            app.installTranslator(translator)
    if hasattr(app.styleHints(), 'setColorScheme'):
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    app.setStyle('Fusion')
    palette = QPalette()
    for role, color in {'Window': '#f3f5f5', 'WindowText': '#193343', 'Base': '#ffffff',
                        'AlternateBase': '#f3f7f7', 'Text': '#193343', 'Button': '#ffffff',
                        'ButtonText': '#193343', 'PlaceholderText': '#65767b', 'Highlight': '#0b7e77',
                        'HighlightedText': '#ffffff', 'ToolTipBase': '#f4fcfb', 'ToolTipText': '#193343'}.items():
        palette.setColor(getattr(QPalette.ColorRole, role), QColor(color))
    app.setPalette(palette)
    app.setFont(QFont('Microsoft YaHei UI', 9))


def main(case=None, spec=None):
    app=QApplication.instance() or QApplication([])
    install_theme(app)
    window=MainWindow(case, spec)
    window.show()
    return app.exec()
