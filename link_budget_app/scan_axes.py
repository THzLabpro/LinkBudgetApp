"""Editable numerical inputs of a fixed-site link case, addressed by JSON path."""
from dataclasses import dataclass, replace
from math import isfinite

from .airground import RF_FIELDS, FrequencyDependentInput, trace
from .link import ANTENNA_BY_KIND, active_antenna_fields, gain_from_geometry, value
from .link_labels import ANTENNA_FIELDS, END_FIELDS, REQ_FIELDS, RF_LABELS
from .station_weather import prepare_case_inputs, with_settings

LEGACY_PATHS = {
    'distance_km': ('environment.inputs.distance_km.value', 'km'),
    'height_b_m': ('ends.1.values.height_msl.value', 'm'),
    'diameter_a_m': ('ends.0.antenna.diameter_m', 'm'),
    'diameter_b_m': ('ends.1.antenna.diameter_m', 'm'),
    'pointing_a_deg': ('ends.0.values.pointing_error_deg.value', '°'),
    'pointing_b_deg': ('ends.1.values.pointing_error_deg.value', '°'),
}


_ROW_KEYS = {path: key for key, (path, _) in LEGACY_PATHS.items()}


def axis_key(path):
    return _ROW_KEYS.get(path, path)


@dataclass(frozen=True)
class ScanAxis:
    path: str
    unit: str
    values: tuple
    linked_paths: tuple = ()

    def __post_init__(self):
        if not isinstance(self.path, str) or not isinstance(self.unit, str):
            raise ValueError('扫描轴须填写参数路径及单位。')
        if not isinstance(self.values, (tuple, list)) or not self.values or any(type(v) not in (float,int) or not isfinite(v) for v in self.values):
            raise ValueError('扫描轴取值须为非空有限数值列表。')
        if len(set(self.values)) != len(self.values):
            raise ValueError('扫描轴取值不能重复。')
        if not isinstance(self.linked_paths, (tuple,list)) or any(not isinstance(p,str) for p in self.linked_paths):
            raise ValueError('联动路径须为列表。')
        object.__setattr__(self, 'values', tuple(self.values))
        object.__setattr__(self, 'linked_paths', tuple(self.linked_paths))


def _end_axes(case, index, equivalent):
    end = case.ends[index]
    tx = index < len(case.directions)
    rx = 1-index < len(case.directions)
    unknown = case.device_field if not equivalent and case.objective == 'device' and case.device_end == index else None
    direct_eirp = end.power_mode == 'eirp' or unknown == 'eirp'
    use_gain = equivalent or (tx and not direct_eirp) or (rx and end.receive_mode != 'gt')
    fields = active_antenna_fields(end, use_gain=use_gain,
                                   per_element=not equivalent and tx and not direct_eirp and end.power_mode == 'per_element')
    inputs = {'values.height_msl.value': ('海拔', 'm'), 'values.pointing_error_deg.value': END_FIELDS['pointing_error_deg']}
    for key in ANTENNA_BY_KIND[end.antenna.kind]:
        if key in fields and key != unknown:
            inputs['antenna.'+key] = ANTENNA_FIELDS[key]
    scalar_keys = []
    radio_keys = []
    if case.environment.use_coordinates and (equivalent or case.objective != 'distance'):
        scalar_keys.extend(('latitude', 'longitude'))
    if value(end.values, 'pointing_error_deg') and (end.antenna.kind == 'other' or value(end.values, 'beamwidth_deg') is not None):
        scalar_keys.append('beamwidth_deg')
    if use_gain:
        if 'gain' in end.rf:
            radio_keys.append('gain')
        elif not end.antenna_gain_points:
            if not gain_from_geometry(end):
                inputs['values.reference_gain.value'] = ('参考增益', 'dBi')
                inputs['values.reference_frequency.value'] = ('参考频率', 'GHz')
            elif end.antenna.kind == 'cassegrain':
                scalar_keys.append('surface_rms_m')
    if not equivalent and tx:
        if direct_eirp:
            if unknown != 'eirp':
                (radio_keys if 'eirp' in end.rf else scalar_keys).append('eirp')
        else:
            radio_keys.append('tx_feed_loss')
            if unknown != 'power':
                if not (end.use_tx_profile and (end.tx_rate_profiles or end.rate_profiles)):
                    radio_keys.append('power')
                if end.use_p1db:
                    scalar_keys.append('backoff')
    if not equivalent and rx:
        if end.receive_mode == 'gt':
            (radio_keys if 'gt' in end.rf else scalar_keys).append('gt')
        else:
            radio_keys.append('rx_feed_loss')
            if end.receive_mode == 'noise':
                radio_keys.append('nf')
                scalar_keys.append('antenna_noise')
                feed = end.rf.get('rx_feed_loss')
                if feed is None or (feed.single is not None and feed.single.value != 0) or (
                        feed.points and any((feed.at(f)[0] or 0) > 0 for f in case.frequencies_ghz)):
                    scalar_keys.append('feed_temperature')
    for key in scalar_keys:
        inputs[f'values.{key}.value'] = END_FIELDS[key]
    for key in radio_keys:
        if key not in end.rf or end.rf[key].single is not None:
            inputs[f'rf.{key}.single.value'] = (RF_LABELS[key], RF_FIELDS[key])
    return {f'ends.{index}.{path}': (f'{"AB"[index]} 端 · {name}', unit) for path, (name, unit) in inputs.items()}


def _requirement_axes(case, index):
    req = case.directions[index]
    # Explicit rate options each carry their own complete set of direction inputs.
    if case.objective == 'rate' and req.rate_options:
        return {}
    tx, rx = case.ends[index], case.ends[1-index]
    keys = ['extra_loss', 'beam_loss']
    profile_tx = tx.use_tx_profile and (tx.tx_rate_profiles or tx.rate_profiles) and tx.power_mode != 'eirp'
    if case.objective == 'device' and case.device_end == index and case.device_field in ('power', 'eirp'):
        profile_tx = False
    profile_rx = rx.receive_mode == 'threshold' and rx.rate_profiles
    derived_bandwidth = rx.receive_mode != 'threshold' and value(req.values, 'bandwidth_mhz') is None
    if case.objective != 'rate' and (profile_tx or profile_rx or derived_bandwidth):
        keys.append('rate_mbps')
    if rx.receive_mode == 'threshold':
        if not profile_rx:
            keys.append('receiver_threshold')
    elif case.objective != 'rate':
        keys.extend(('required_snr', 'bandwidth_mhz'))
        if derived_bandwidth:
            keys.extend(('bits_per_symbol', 'phy_efficiency', 'bandwidth_factor'))
    direction = ('A→B', 'B→A')[index]
    return {f'directions.{index}.values.{key}.value': (f'{direction} · {REQ_FIELDS[key][0]}', REQ_FIELDS[key][1]) for key in keys}


def available_axes(case, equivalent):
    choices = {'environment.rain.intensity': ('雨强', 'mm/h'), 'environment.fog.intensity': ('雾液态水密度', 'g/m³')}
    if not case.environment.use_coordinates and (equivalent or case.objective != 'distance'):
        choices[LEGACY_PATHS['distance_km'][0]] = ('距离', 'km')
    for index in range(len(case.ends)):
        choices.update(_end_axes(case, index, equivalent))
    if not equivalent:
        for index in range(len(case.directions)):
            choices.update(_requirement_axes(case, index))
    return choices


def validate_scan(case, scan):
    choices = available_axes(case, scan.equivalent_loss)
    seen = set()
    for axis in scan.axes:
        for path in (axis.path, *axis.linked_paths):
            if path not in choices:
                raise ValueError(f'当前模式不适用扫描参数 {path}。')
            if path in seen or axis.unit != choices[path][1]:
                raise ValueError(f'扫描路径重复或单位不符：{choices[path][0]}（{choices[path][1]}）。')
            seen.add(path)
            key = path.removesuffix('.single.value').removesuffix('.value').split('.')[-1]
            if key in ('intensity','nf','rx_feed_loss','tx_feed_loss','pointing_error_deg','extra_loss','beam_loss','scan_loss_db',
                       'antenna_noise','feed_temperature','surface_rms_m','backoff') and min(axis.values) < 0:
                raise ValueError(f'{choices[path][0]}不能为负。')
            if key in ('distance_km','diameter_m','horn_width_m','horn_height_m','element_count','bandwidth_mhz','element_spacing_lambda','aperture_efficiency_pct','array_efficiency_pct',
                       'reference_frequency','beamwidth_deg','rate_mbps','bits_per_symbol','phy_efficiency','bandwidth_factor') and min(axis.values) <= 0:
                raise ValueError(f'{choices[path][0]}须大于零。')
            if (key.endswith('efficiency_pct') and max(axis.values) > 100
                    or key in ('element_count', 'bits_per_symbol') and any(v != int(v) for v in axis.values)
                    or key == 'phy_efficiency' and max(axis.values) > 1
                    or key == 'bandwidth_factor' and max(axis.values) > 2
                    or key == 'latitude' and max(map(abs, axis.values)) > 90
                    or key == 'longitude' and max(map(abs, axis.values)) > 180):
                raise ValueError(f'{choices[path][0]}取值超出适用范围。')
    return choices


def at_settings(case, axes, numbers):
    ends, reqs, env = list(case.ends), list(case.directions), case.environment
    for axis, number in zip(axes,numbers):
        item = trace(number, axis.unit, '扫描设置', 'initial', manual_override=True)
        for path in (axis.path, *axis.linked_paths):
            scope, part, field, *tail = path.split('.')
            if scope == 'environment':
                if part == 'inputs':
                    env = replace(env, inputs={**env.inputs, field:item})
                else:
                    env = with_settings(env, {part+'_'+field:item})
            elif scope == 'directions':
                req = reqs[int(part)]
                reqs[int(part)] = replace(req, values={**req.values, tail[0]:item})
            else:
                end = ends[int(part)]
                key = tail[0]
                if field == 'rf':
                    end = replace(end, rf={**end.rf, key:FrequencyDependentInput(axis.unit,single=item)})
                elif field == 'antenna':
                    end = replace(end, antenna=replace(end.antenna, **{key:number}), values={**end.values,key:item})
                else:
                    end = replace(end, values={**end.values,key:item})
                ends[int(part)] = end
    return prepare_case_inputs(replace(case, ends=tuple(ends), directions=tuple(reqs), environment=env))
