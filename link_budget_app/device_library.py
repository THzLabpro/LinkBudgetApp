"""Manual-backed devices. All selected values are copied into the link case."""
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path

from .airground import FrequencyDependentInput, RF_FIELDS, decode_rf, trace
from .device_profiles import frequency_bands, read_rate_row
from .library_store import FAMILIES, initialize_library
from .link_labels import ANTENNA_FIELDS, END_FIELDS

GROUPS = {'antenna': ('antenna',), 'transmitter': ('tx',), 'receiver': ('rx',), 'radio': ('tx', 'rx')}
RF_GROUP = dict(power='tx', eirp='tx', tx_feed_loss='tx', gain='antenna', nf='rx', rx_feed_loss='rx', gt='rx')
FIELD_GROUP = {**dict.fromkeys(ANTENNA_FIELDS, 'antenna'), 'backoff': 'tx', 'beamwidth_deg': 'antenna',
               'surface_rms_m': 'antenna', 'antenna_noise': 'rx', 'feed_temperature': 'rx'}


@dataclass(frozen=True)
class LibraryDevice:
    name: str
    kind: str
    manual: dict
    bands: tuple
    settings: dict
    profiles: tuple
    antenna_kind: str | None
    filename: str
    sha256: str

    @property
    def source(self):
        return f'设备库 · {self.name} · 第 {self.manual["page"]} 页'


def load_device(path):
    path = Path(path)
    data = path.read_bytes()
    raw = json.loads(data.decode('utf-8-sig'))
    if not isinstance(raw, dict) or raw.get('schema_version') != 1 or raw.get('type') not in GROUPS:
        raise ValueError('设备文件须填写版本 1 和有效设备类型。')
    kind, name, manual = raw['type'], raw.get('name'), raw.get('manual')
    if not isinstance(name, str) or not name.strip():
        raise ValueError('设备缺少名称。')
    if (not isinstance(manual, dict) or not isinstance(manual.get('filename'), str)
            or not manual['filename'].lower().endswith('.pdf') or type(manual.get('page')) is not int or manual['page'] < 1):
        raise ValueError('设备缺少 PDF 手册文件名或有效页码。')
    bands = frequency_bands(raw.get('bands_ghz') or [[raw.get('freq_min_ghz'), raw.get('freq_max_ghz')]])
    antenna_kind = raw.get('antenna_kind')
    if kind == 'antenna' and antenna_kind not in ('other', 'horn', 'cassegrain', 'phased_array'):
        raise ValueError('天线设备须填写天线类型。')
    settings = {}
    for key, item in raw.get('fields', {}).items():
        if RF_GROUP.get(key, FIELD_GROUP.get(key)) not in GROUPS[kind] or not isinstance(item, dict):
            raise ValueError(f'当前设备类型不支持字段 {key}。')
        unit = RF_FIELDS[key] if key in RF_FIELDS else (ANTENNA_FIELDS.get(key) or END_FIELDS[key])[1]
        if item.get('unit') != unit:
            raise ValueError(f'{key} 的单位应为 {unit}。')
        page = item.get('page', manual['page'])
        if type(page) is not int or page < 1:
            raise ValueError(f'{key} 的手册页码无效。')
        if 'points' in item:
            if key not in RF_FIELDS:
                raise ValueError(f'{key} 只接受单值。')
            settings[key] = decode_rf({k:v for k,v in item.items() if k != 'page'})
        else:
            value = item.get('value')
            if type(value) not in (float, int):
                raise ValueError(f'{key} 缺少数值。')
            item = trace(value, unit, f'设备库 · {name} · 第 {page} 页 · {manual["filename"]}', 'derived')
            settings[key] = FrequencyDependentInput(unit, single=item) if key in RF_FIELDS else item
    profiles = []
    for i, row in enumerate(raw.get('profiles', []), 1):
        if not isinstance(row, dict):
            raise ValueError(f'第 {i} 档规格须为对象。')
        row = {'freq_min_ghz': bands[0][0], 'freq_max_ghz': max(b[1] for b in bands), **row}
        row_bands = frequency_bands(row.get('bands_ghz') or [[row['freq_min_ghz'], row['freq_max_ghz']]])
        overlaps = {(max(a,c), min(b,d)) for a,b in bands for c,d in row_bands if max(a,c) <= min(b,d)}
        if not overlaps:
            raise ValueError(f'第 {i} 档不在设备支持的频段内。')
        profiles.append(read_rate_row({**row, 'bands_ghz': sorted(overlaps)}, name))
    if not settings and not profiles:
        raise ValueError('设备缺少可复制的参数或规格档。')
    if kind == 'radio' and not profiles:
        raise ValueError('整机须提供含发射功率和接收灵敏度的规格档。')
    if kind == 'antenna' and profiles:
        raise ValueError('天线设备不能填写速率档。')
    return LibraryDevice(name, kind, dict(manual), bands, settings, tuple(profiles), antenna_kind,
                         path.name, sha256(data).hexdigest())


def list_devices(group):
    choices = []
    for path in sorted(initialize_library().glob('*.json')):
        if path.name in FAMILIES or path.name.startswith(('weather_templates.', 'link_templates.')):
            continue
        try:
            device = load_device(path)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if group in GROUPS[device.kind]:
            choices.append(device)
    return choices


def copy_to_end(end, device):
    rf, values = dict(end.rf), dict(end.values)
    sources = dict(end.device_sources)
    antenna = end.antenna
    changes = {}
    if device.antenna_kind:
        antenna = replace(antenna, kind=device.antenna_kind)
        rf.pop('gain', None)
        for key in ('reference_gain', 'reference_frequency'):
            values.pop(key, None)
        changes.update(antenna_gain_points=(), gain_curve_filename='', gain_curve_sha256='')
    for key, item in device.settings.items():
        if key in RF_FIELDS:
            rf[key] = item
        else:
            values[key] = item
            if key in ANTENNA_FIELDS:
                antenna = replace(antenna, **{key:item.value})
    for group in GROUPS[device.kind]:
        sources[group] = {'name':device.name, 'manual':dict(device.manual), 'bands_ghz':[list(b) for b in device.bands],
                          'filename':device.filename, 'sha256':device.sha256}
    if 'tx' in GROUPS[device.kind]:
        changes.update(power_mode='eirp' if 'eirp' in device.settings else 'total',
                       use_p1db='backoff' in device.settings, use_tx_profile=bool(device.profiles),
                       tx_rate_profiles=device.profiles)
    if 'rx' in GROUPS[device.kind]:
        if end.use_tx_profile and end.rate_profiles and 'tx_rate_profiles' not in changes:
            changes['tx_rate_profiles'] = end.tx_rate_profiles or end.rate_profiles
        changes.update(receive_mode='threshold' if device.profiles else 'gt' if 'gt' in device.settings else 'noise',
                       rate_profiles=device.profiles, rate_profile_name=device.name,
                       rate_profile_filename=device.filename, rate_profile_sha256=device.sha256)
        if not (end.tx_rate_profiles or end.rate_profiles or 'tx' in GROUPS[device.kind]):
            changes['use_tx_profile'] = False
    return replace(end, antenna=antenna, values=values, rf=rf, device_sources=sources, **changes)
