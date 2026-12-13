"""Bounded-memory sweeps using one frequency vector per geometry/antenna setting."""
from dataclasses import asdict, dataclass, field, replace
from itertools import product
from functools import lru_cache
from math import isfinite

from .scan_axes import LEGACY_PATHS, ScanAxis, at_settings, axis_key, validate_scan
from math import prod

import numpy as np

from .link_labels import FIELD_LABELS
from .propagation_p676.link_path import ObstructedPath
from .link import _gain, _pointing, calculate, path_for, put
from .valley_detection import detect_valleys


@dataclass(frozen=True)
class ScanSpec:
    distance_km: tuple[float, ...] = ()
    height_b_m: tuple[float, ...] = ()
    diameter_a_m: tuple[float, ...] = ()
    diameter_b_m: tuple[float, ...] = ()
    sync_diameter: bool = False
    pointing_a_deg: tuple[float, ...] = ()
    pointing_b_deg: tuple[float, ...] = ()
    equivalent_loss: bool = True
    valley_delta_db: float = 1.
    top_n: int = 3

    axes: tuple[ScanAxis, ...] = ()

    def __post_init__(self):
        if type(self.equivalent_loss) is not bool or type(self.sync_diameter) is not bool or type(self.top_n) is not int or self.top_n < 1 or not isfinite(self.valley_delta_db) or self.valley_delta_db < 0:
            raise ValueError('扫描类型、低谷数或低谷阈值无效。')
        axes = tuple(ScanAxis(**a) if isinstance(a,dict) else a for a in self.axes)
        if any(not isinstance(a,ScanAxis) for a in axes):
            raise ValueError('扫描轴格式有误。')
        if not axes:
            if self.sync_diameter and self.diameter_b_m:
                raise ValueError('同步扫口径时只填写 A 端口径。')
            axes = tuple(ScanAxis(path, unit, getattr(self,key), (LEGACY_PATHS['diameter_b_m'][0],)
                                  if key == 'diameter_a_m' and self.sync_diameter else ())
                         for key,(path,unit) in LEGACY_PATHS.items() if getattr(self,key))
        object.__setattr__(self, 'axes', axes)
        by_path = {a.path:a for a in axes}
        for key,(path,_) in LEGACY_PATHS.items():
            object.__setattr__(self, key, by_path[path].values if path in by_path else ())
        diameter = by_path.get(LEGACY_PATHS['diameter_a_m'][0])
        object.__setattr__(self, 'sync_diameter', bool(diameter and LEGACY_PATHS['diameter_b_m'][0] in diameter.linked_paths))

    def as_json(self):
        return {key:value for key,value in asdict(self).items() if key not in LEGACY_PATHS and key != 'sync_diameter'}


@dataclass(frozen=True)
class ScanResult:
    points: int
    rows: list[dict]
    valleys: list[dict]
    preview: list[dict]
    best: dict | None
    warnings: list[str] = field(default_factory=list)
    is_equivalent_loss: bool = False
    axis_labels: dict = field(default_factory=dict)


def scan_case(case, scan, *, cancel=None, progress=None):
    frequencies = np.array(sorted(set(case.frequencies_ghz)))
    if len(frequencies) != len(case.frequencies_ghz):
        raise ValueError('扫描频率不能重复。')
    choices = validate_scan(case, scan)
    slices = prod(len(a.values) for a in scan.axes)
    if slices > 250_000:
        raise ValueError('扫描切片超过 25 万，请缩小轴范围。')
    case = replace(case, frequencies_ghz=tuple(frequencies))
    rows, valleys, preview = [], [], []
    best = None
    minimize = scan.equivalent_loss or case.objective == 'device'
    warnings = set()
    labels = {axis_key(p): f'{choices[p][0]} ({choices[p][1]})' if choices[p][1] else choices[p][0]
              for a in scan.axes for p in (a.path, *a.linked_paths)}

    @lru_cache(maxsize=16)
    def path_losses(path):
        return np.array([path.losses(f)['total_path_loss_db'] for f in frequencies])

    def margins_at(result_row):
        return {budget['direction']: budget.get('link_margin_db') for budget in result_row['budgets']}

    for index,numbers in enumerate(product(*(a.values for a in scan.axes)), 1):
        if cancel and cancel():
            raise InterruptedError('已取消')
        trial = at_settings(case, scan.axes, numbers)
        if scan.equivalent_loss:
            missing = set()
            try:
                path = path_for(trial, missing)
            except ObstructedPath as exc:
                path = None
                warnings.add(str(exc))
            if missing:
                raise ValueError('传播输入未填齐：' + '、'.join(sorted({FIELD_LABELS.get(k,k) for _,k,_ in missing})))
            values = path_losses(path).copy() if path else np.full(len(frequencies), np.nan)
            for j,freq in enumerate(frequencies):
                terms = []
                for i,end in enumerate(trial.ends):
                    gain = _gain(end, freq, f'end{i}', missing)
                    point = _pointing(end, freq, f'end{i}', missing, warnings)
                    terms.append(np.nan if gain is None or point is None else point - gain)
                values[j] += sum(terms)
        else:
            solved = calculate(trial, cancel=cancel)
            values = np.array([np.nan if r['solution'] is None else r['solution'] for r in solved.rows])
        settings = dict.fromkeys(LEGACY_PATHS)
        for axis, number in zip(scan.axes,numbers):
            for path in (axis.path, *axis.linked_paths):
                settings[axis_key(path)] = number
        chosen = (int(np.nanargmin(values) if minimize else np.nanargmax(values)) if np.isfinite(values).any() else None)
        row = {**settings, 'frequency_ghz':float(frequencies[chosen]) if chosen is not None else None,
               'solution':float(values[chosen]) if chosen is not None else None}
        if not scan.equivalent_loss and case.objective == 'margin':
            row['direction_margins_db'] = margins_at(solved.rows[chosen]) if chosen is not None else {
                name: None for name in ('A→B', 'B→A')[:len(case.directions)]}
        rows.append(row)
        if chosen is not None and (best is None or (row['solution'] < best['solution'] if minimize else row['solution'] > best['solution'])):
            best = row
            preview = [{'frequency_ghz':float(f), 'solution':float(v) if np.isfinite(v) else None} for f,v in zip(frequencies,values)]
            if not scan.equivalent_loss and case.objective == 'margin':
                for j, point in enumerate(preview):
                    point['direction_margins_db'] = margins_at(solved.rows[j])
        if scan.equivalent_loss and len(values)>1 and np.isfinite(values).all():
            valleys.extend({**settings, **asdict(v)} for v in detect_valleys(frequencies, values, scan.valley_delta_db, scan.top_n))
        if progress:
            progress(index, slices)
    return ScanResult(slices*len(frequencies), rows, valleys, preview, best, sorted(warnings), scan.equivalent_loss, labels)
