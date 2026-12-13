"""Provenance and frequency-dependent inputs for link budgets."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np

from .devices import read_curve_table

STATUSES = ('historical', 'initial', 'derived', 'vendor_pending', 'field_measured', 'synthetic', 'typical')
POINT_COLUMNS = ('point_source', 'pdf_filename', 'pdf_sha256', 'page', 'figure_or_table', 'value_type', 'reading_error_db')
RF_FIELDS = {'power': 'dBm', 'nf': 'dB', 'tx_feed_loss': 'dB', 'rx_feed_loss': 'dB',
             'eirp': 'dBm', 'gain': 'dBi', 'gt': 'dB/K'}


@dataclass(frozen=True)
class TracedInput:
    value: float | str | None
    unit: str
    source: str
    status: str
    uncertainty: float | str | None = None
    manual_override: bool | None = None

    def __post_init__(self):
        if self.manual_override is not None and type(self.manual_override) is not bool:
            raise ValueError('手改标记须为布尔值或空值。')
        if self.status not in STATUSES or not self.source.strip():
            raise ValueError('参数须有来源和有效状态。')
        if self.unit == 'text':
            if self.value is not None and not isinstance(self.value, str):
                raise ValueError('文本字段须为空或文字。')
            return
        if self.value is not None and (isinstance(self.value, bool) or not isinstance(self.value, (float, int)) or not isfinite(self.value)):
            raise ValueError('参数须为空或有限数值。')


def trace(value, unit, source='用户录入', status='initial', *, manual_override=None) -> TracedInput:
    return TracedInput(value, unit, source, status, manual_override=manual_override)


@dataclass(frozen=True)
class CurvePoint:
    frequency_ghz: float
    value: float
    point_source: str
    pdf_filename: str
    pdf_sha256: str
    page: int
    figure_or_table: str
    value_type: str
    reading_error_db: float

    def __post_init__(self):
        if not (isfinite(self.frequency_ghz) and self.frequency_ghz > 0 and isfinite(self.value)):
            raise ValueError('曲线频率须大于零，曲线值须为有限数值。')
        if (self.point_source not in {'spec_table', 'plot_digitized'} or not self.pdf_filename.strip()
                or self.page < 1 or self.page != int(self.page) or not self.figure_or_table.strip()
                or not self.value_type.strip() or len(self.pdf_sha256) != 64
                or any(c not in '0123456789abcdefABCDEF' for c in self.pdf_sha256)
                or not isfinite(self.reading_error_db) or self.reading_error_db < 0):
            raise ValueError('曲线点须有有效的来源类别、PDF 文件名及 SHA256、页码、图表号、数值类型和读数误差。')


@dataclass(frozen=True)
class UserCurvePoint:
    frequency_ghz: float
    value: float

    def __post_init__(self):
        if not (isfinite(self.frequency_ghz) and self.frequency_ghz > 0 and isfinite(self.value)):
            raise ValueError('曲线频率须大于零，曲线值须为有限数值。')


@dataclass(frozen=True)
class FrequencyDependentInput:
    unit: str
    single: TracedInput | None = None
    points: tuple[CurvePoint | UserCurvePoint, ...] = ()
    source: str = ''
    status: str = 'derived'
    uncertainty: float | str | None = None
    filename: str = ''
    sha256: str = ''
    curve_source: str = 'manufacturer'

    def __post_init__(self):
        if self.single is not None:
            if self.points or self.single.unit != self.unit:
                raise ValueError('射频参数只能选择单值或曲线，且单位须匹配。')
            return
        point_class = {'manufacturer': CurvePoint, 'user': UserCurvePoint}.get(self.curve_source)
        if not point_class or any(not isinstance(point, point_class) for point in self.points):
            raise ValueError('曲线类别与点来源不一致。')
        if not self.points or not self.source.strip() or self.status not in STATUSES or not self.filename or (self.curve_source == 'manufacturer' and self.status != 'derived'):
            raise ValueError('曲线须有点表、文件名和推导来源。')
        if len(self.sha256) != 64 or any(c not in '0123456789abcdefABCDEF' for c in self.sha256):
            raise ValueError('曲线缺少有效文件 SHA256。')
        ordered = tuple(sorted(self.points, key=lambda point: point.frequency_ghz))
        if len({point.frequency_ghz for point in ordered}) != len(ordered):
            raise ValueError('同一频率只能有一个设计工作点。请整理曲线后重新导入。')
        object.__setattr__(self, 'points', ordered)

    @property
    def kind(self) -> str:
        return 'single' if self.single is not None else 'curve'

    def at(self, frequency_ghz: float) -> tuple[float | None, bool]:
        if self.single is not None:
            return self.single.value, False
        frequencies = [point.frequency_ghz for point in self.points]
        if not frequencies[0] <= frequency_ghz <= frequencies[-1]:
            return None, True
        return float(np.interp(frequency_ghz, frequencies, [point.value for point in self.points])), False


def decode_rf(raw):
    point_class = UserCurvePoint if raw.get('curve_source') == 'user' else CurvePoint
    return FrequencyDependentInput(**{**raw, 'single': TracedInput(**raw['single']) if raw.get('single') else None,
                                      'points': tuple(point_class(**p) for p in raw.get('points', ()))})


def load_rf_curve(path: Path, parameter: str, *, user_source=None) -> FrequencyDependentInput:
    unit = RF_FIELDS[parameter]
    raw = path.read_bytes()
    frame = read_curve_table(io.BytesIO(raw), path.suffix, dtype=str)
    columns = {str(col).strip().replace(' ', '').casefold(): col for col in frame.columns}
    aliases = {
        'frequency_ghz': ('frequency_ghz', '频率(ghz)'),
        'value': (('value_dbm', 'p1db', '发射功率(dbm)', 'value', '值') if unit == 'dBm' else
                  ('feed_loss_db', '馈线损耗(db)', 'value_db', 'value', '值') if 'feed' in parameter else
                  ('value_db', 'nf', 'gain_dbi', 'value_dbi', 'gt_dbk', 'value', '值')),
    }
    aliases['value'] += ('数值',)
    manufacturer = user_source is None or any(key in columns for key in POINT_COLUMNS)
    if manufacturer:
        aliases.update({key: (key,) for key in POINT_COLUMNS})
    elif not user_source.strip():
        raise ValueError('请填写用户曲线来源。')
    selected = {key: next((columns[name] for name in options if name in columns), None)
                for key, options in aliases.items()}
    if any(column is None for column in selected.values()):
        missing = ', '.join(key for key, column in selected.items() if column is None)
        raise ValueError(f'曲线列缺失：{missing}')
    points = []
    for number, row in enumerate(frame.to_dict('records'), 2):
        values = {key: row[column] for key, column in selected.items()}
        try:
            if any(value is None or str(value).strip().casefold() in {'', 'nan', '<na>'} for value in values.values()):
                raise ValueError('必填项为空。')
            if not manufacturer:
                points.append(UserCurvePoint(float(values['frequency_ghz']), float(values['value'])))
                continue
            points.append(CurvePoint(float(values['frequency_ghz']), float(values['value']),
                                     str(values['point_source']), str(values['pdf_filename']),
                                     str(values['pdf_sha256']), float(values['page']), str(values['figure_or_table']),
                                     str(values['value_type']), float(values['reading_error_db'])))
        except (TypeError, ValueError) as error:
            raise ValueError(f'{path.name} 第 {number} 行：{error}') from error
    if not points:
        raise ValueError('曲线表没有数据。')
    if not manufacturer:
        return FrequencyDependentInput(unit, points=tuple(points), source=user_source, status='initial',
                                       filename=path.name, sha256=hashlib.sha256(raw).hexdigest(), curve_source='user')
    locations = sorted({f'{point.pdf_filename} p.{point.page:g} {point.figure_or_table}' for point in points})
    return FrequencyDependentInput(unit, points=tuple(points), source='厂家 PDF 数字化：' + '；'.join(locations),
                                   uncertainty=max(point.reading_error_db for point in points),
                                   filename=path.name, sha256=hashlib.sha256(raw).hexdigest())
