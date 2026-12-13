"""Versioned link cases and application defaults."""
from dataclasses import asdict, replace
import json
from math import floor, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from .airground import FrequencyDependentInput, TracedInput, decode_rf, trace
from .calculations import resource_path
from .device_profiles import read_rate_row
from .link import End, Environment, LinkCase, Requirement, validate_device_target
from .models import AntennaConfig
from .station_weather import prepare_case_inputs, with_settings
from .link_scan import ScanSpec
from .propagation_p676.link_path import WeatherLayer, humidity_density

SCHEMA_VERSION = 5
SCHEMA_NAME = 'link_budget_single_page'


def parse_axis(text):
    text = text.strip().replace('，', ',').replace('：', ':')
    if not text:
        return ()
    try:
        if ':' in text:
            start, stop, step = (float(x) for x in text.split(':'))
            if not all(map(isfinite, (start, stop, step))) or step <= 0 or start > stop:
                raise ValueError
            steps = (stop-start)/step
            if steps > 50000:
                raise ValueError
            return tuple(start+step*i for i in range(floor(steps+1e-9)+1))
        points = tuple(float(x) for x in text.split(','))
        if len(points) > 50001 or not all(map(isfinite, points)):
            raise ValueError
        return points
    except ValueError as error:
        raise ValueError('须填写数值、逗号列表或起:止:正步长，最多 50,001 点。') from error


def _items(values):
    return {k: TracedInput(**v) for k, v in values.items()}


def _rf(data):
    return {key: decode_rf(item) for key, item in data.items()}


def _direction(raw):
    return Requirement(_items(raw['values']), tuple(_direction(option) for option in raw.get('rate_options', ())))


def case_dict(case):
    return {'schema': SCHEMA_NAME, 'schema_version': SCHEMA_VERSION, 'case': asdict(case)}


def case_from_dict(raw):
    if not isinstance(raw, dict):
        raise ValueError('方案文件须包含一个 JSON 对象。')
    version = raw.get('schema_version')
    if raw.get('schema') not in (None, SCHEMA_NAME) or type(version) is not int:
        raise ValueError('文件不是有效的链路方案。')
    if version < 4:
        raise ValueError('旧版方案，请用旧版 EXE 打开。')
    if version > SCHEMA_VERSION:
        raise ValueError('方案版本高于当前程序。')
    if raw.get('schema') != SCHEMA_NAME or not isinstance(raw.get('case'), dict):
        raise ValueError('方案缺少链路配置。')
    case = prepare_case_inputs(_decode_case(raw['case']))
    validate_device_target(case)
    return case


def _decode_case(data):
    try:
        ends = tuple(End(**{**end, 'name': f'{chr(65+i)} 端',
                           'antenna': AntennaConfig(**end['antenna']), 'values': _items(end['values']),
                           'rf': _rf(end['rf']), 'antenna_gain_points': tuple(tuple(p) for p in end['antenna_gain_points']),
                           'tx_rate_profiles': tuple(read_rate_row(p) for p in end.get('tx_rate_profiles', ())),
                           'rate_profiles': tuple(read_rate_row(p, end.get('rate_profile_name')) for p in end['rate_profiles'])})
                     for i, end in enumerate(data['ends']))
        raw_env = data['environment']
        env = Environment(**{**raw_env, 'inputs': _items(raw_env['inputs']),
                             'rain': WeatherLayer(**raw_env['rain']), 'fog': WeatherLayer(**raw_env['fog'])})
        return LinkCase(**{**data, 'ends': ends, 'directions': tuple(_direction(d) for d in data['directions']),
                           'environment': env, 'frequencies_ghz': tuple(data['frequencies_ghz'])})
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ValueError('方案数据缺失或格式有误。') from exc


def load_case(path, *, with_scan=False):
    try:
        with Path(path).open(encoding='utf-8-sig') as file:
            raw = json.load(file)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError('无法读取方案 JSON。') from exc
    case = case_from_dict(raw)
    if not with_scan:
        return case
    try:
        spec = ScanSpec(**raw['scan']) if raw.get('scan') is not None else None
    except (TypeError, ValueError) as exc:
        raise ValueError('扫描设置格式有误。') from exc
    return case, spec


def save_case(path, case, scan=None):
    path = Path(path)
    payload = case_dict(prepare_case_inputs(case))
    if scan is not None:
        payload['scan'] = scan.as_json()
    tmp = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', suffix='.json', dir=path.parent, delete=False) as file:
            tmp = Path(file.name)
            json.dump(payload, file, ensure_ascii=False, allow_nan=False, indent=2)
            file.write('\n')
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return path


def blank_case():
    ends = tuple(End(name, AntennaConfig(diameter_m=0., aperture_efficiency_pct=0.)) for name in ('A 端', 'B 端'))
    env = Environment(fog=WeatherLayer(top_m=1000.), atmosphere_model='p835_7', upper_extension='p835_7',
                      reference_comparison='global', ground_height_m=None)
    env = with_settings(env, {'polarization_deg': trace(45., '°', '圆极化', 'typical', manual_override=False)})
    return prepare_case_inputs(LinkCase(ends, (Requirement(),), env, (), automatic_defaults=True))


def synthetic_case():
    case = sample_case()
    return replace(case, directions=(case.directions[0], case.directions[0]))


def eband_case():
    from .device_profiles import builtin_device_profiles

    case = synthetic_case()
    profile = next(iter(builtin_device_profiles().values()))
    ends = tuple(replace(end, rate_profiles=tuple(profile.profiles), rate_profile_name=profile.name,
                         receive_mode='threshold') for end in case.ends)
    return replace(case, ends=ends, frequencies_ghz=(73., 83.), objective='rate')


def sample_case():
    def item(number, unit):
        return trace(number, unit, '软件验收合成输入', 'synthetic')

    def end(name, height, feed):
        signals = {'power': (28., 'dBm'), 'tx_feed_loss': (1., 'dB'), 'rx_feed_loss': (feed, 'dB'), 'nf': (5., 'dB')}
        return End(name, AntennaConfig(diameter_m=.3),
                   {'height_msl': item(height, 'm'), 'antenna_noise': item(10., 'K'), 'feed_temperature': item(285., 'K')},
                   {k: FrequencyDependentInput(unit, single=item(number, unit)) for k, (number, unit) in signals.items()}, platform='ground')

    common = {'reference_altitude': (0., 'm'), 'temperature': (288.15, 'K'), 'total_pressure': (1013.25, 'hPa'),
              'water_vapour_density': (humidity_density(15, 50, 1013.25), 'g/m³'), 'temperature_lapse': (6.5, 'K/km'),
              'water_scale_height': (2., 'km'), 'distance_km': (5., 'km'), 'ground_brightness': (270., 'K')}
    directions = {'required_snr': (12., 'dB'), 'bandwidth_mhz': (100., 'MHz'), 'rate_mbps': (100., 'Mbps'),
                  'modulation': ('QPSK', 'text'), 'extra_loss': (0., 'dB'), 'beam_loss': (0., 'dB')}
    req = Requirement({k: item(number, unit) for k, (number, unit) in directions.items()})
    return LinkCase((end('A 端', 2., 3.25), end('B 端', 2., 1.75)), (req,),
                    Environment({k: item(x, unit) for k, (x, unit) in common.items()}), (109., 110., 111.))


def thz_220ghz_case():
    def item(number, unit):
        return trace(number, unit, '220 GHz 地面通信示例', 'synthetic')

    def end(name):
        signals = {'power': (15., 'dBm'), 'tx_feed_loss': (1., 'dB'), 'rx_feed_loss': (2., 'dB'), 'nf': (8., 'dB')}
        return End(name, AntennaConfig(diameter_m=.1),
                   {'height_msl': item(2., 'm'), 'antenna_noise': item(10., 'K'), 'feed_temperature': item(290., 'K')},
                   {k: FrequencyDependentInput(unit, single=item(number, unit)) for k, (number, unit) in signals.items()}, platform='ground')

    common = {'reference_altitude': (0., 'm'), 'temperature': (288.15, 'K'), 'total_pressure': (1013.25, 'hPa'),
              'water_vapour_density': (humidity_density(15, 50, 1013.25), 'g/m³'), 'temperature_lapse': (6.5, 'K/km'),
              'water_scale_height': (2., 'km'), 'distance_km': (.5, 'km'), 'ground_brightness': (270., 'K')}
    directions = {'required_snr': (12., 'dB'), 'bandwidth_mhz': (100., 'MHz'), 'rate_mbps': (100., 'Mbps'),
                  'modulation': ('QPSK', 'text'), 'extra_loss': (0., 'dB'), 'beam_loss': (0., 'dB')}
    req = Requirement({k: item(number, unit) for k, (number, unit) in directions.items()})
    return LinkCase((end('A 端'), end('B 端')), (req, req),
                    Environment({k: item(x, unit) for k, (x, unit) in common.items()}), (215., 220., 225.))
