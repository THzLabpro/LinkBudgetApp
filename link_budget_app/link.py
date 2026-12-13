"""Unified two-terminal link budget, four solver targets and traced case inputs."""
from dataclasses import dataclass, field, replace
from functools import lru_cache
from math import ceil, isfinite, log10
from typing import Literal

import numpy as np
from scipy.optimize import brentq

from .airground import FrequencyDependentInput, TracedInput, trace
from .calculations import antenna_gain, antenna_hpbw_deg, surface_rms_loss_db
from .device_profiles import RateProfile
from .input_usage import collect_typical_inputs, record_fields, record_item
from .link_labels import ANTENNA_FIELDS
from .models import AntennaConfig
from .station_weather import (ATMOSPHERE_KEYS, STATION_KEYS, ground_station_index, liquid_rain_layer,
                              prepare_case_inputs, profile_latitude, setting_input, standard_profile, station_latitude_input, station_override,
                              validate_environment_metadata)
from .pointing import pointing_loss_from_hpbw
from .propagation_p676.atmosphere import ExponentialAtmosphere
from .propagation_p676.link_path import (EARTH_RADIUS_M, ObstructedPath, Propagation, WeatherLayer,
    arc_for_slant, central_angle_sphere, geometry, minimum_clearance_height_m)
from .propagation_p676.rf import formal_noise_power_dbm

MARGIN = 'margin'
DEVICE = 'device'
RATE = 'rate'
DISTANCE = 'distance'
CRITERIA = {MARGIN: '较差侧余量最大', DEVICE: '所需设备值最小', RATE: '可用速率最高', DISTANCE: '可用距离最远'}


@dataclass(frozen=True)
class End:
    name: str
    antenna: AntennaConfig = field(default_factory=AntennaConfig)
    values: dict[str, TracedInput] = field(default_factory=dict)
    rf: dict[str, FrequencyDependentInput] = field(default_factory=dict)
    power_mode: Literal['total', 'per_element', 'eirp'] = 'total'
    use_p1db: bool = False
    receive_mode: Literal['noise', 'threshold', 'gt'] = 'noise'
    antenna_gain_points: tuple[tuple[float, float], ...] = ()
    rate_profiles: tuple[RateProfile, ...] = ()
    use_tx_profile: bool = True
    platform: Literal['ground', 'air'] | None = None
    rate_profile_name: str = ''
    rate_profile_filename: str = ''
    rate_profile_sha256: str = ''
    gain_curve_filename: str = ''
    gain_curve_sha256: str = ''
    device_sources: dict = field(default_factory=dict)
    tx_rate_profiles: tuple[RateProfile, ...] = ()

    def __post_init__(self):
        if self.receive_mode not in ('noise', 'threshold', 'gt'):
            raise ValueError(f'{self.name}接收填法无效，请选择噪声系数、灵敏度或 G/T。')


ANTENNA_BY_KIND = {
    'cassegrain': ('diameter_m', 'aperture_efficiency_pct'),
    'horn': ('horn_width_m', 'horn_height_m', 'aperture_efficiency_pct'),
    'phased_array': ('element_count', 'element_gain_dbi', 'element_spacing_lambda', 'array_efficiency_pct', 'scan_loss_db'),
    'other': ('fixed_gain_dbi',),
}
POINTING_SIZE_FIELDS = {
    'cassegrain': ('diameter_m',), 'horn': ('horn_width_m', 'horn_height_m'),
    'phased_array': ('element_count', 'element_spacing_lambda'), 'other': (),
}
POSITIVE_ANTENNA_FIELDS = {'diameter_m', 'aperture_efficiency_pct', 'horn_width_m', 'horn_height_m',
                           'element_count', 'array_efficiency_pct'}


def configured_antenna_input(end, key):
    if key in end.values:
        return end.values[key]
    number = getattr(end.antenna, key)
    if key in POSITIVE_ANTENNA_FIELDS and number <= 0:
        return None
    return trace(number, ANTENNA_FIELDS[key][1], '天线参数')


@dataclass(frozen=True)
class Requirement:
    values: dict[str, TracedInput] = field(default_factory=dict)
    rate_options: tuple['Requirement', ...] = ()


@dataclass(frozen=True)
class Environment:
    inputs: dict[str, TracedInput] = field(default_factory=dict)
    rain: WeatherLayer = field(default_factory=WeatherLayer)
    fog: WeatherLayer = field(default_factory=WeatherLayer)
    polarization_deg: float = 0.0
    ground_height_m: float = 0.0
    use_coordinates: bool = False
    distance_mode: Literal['slant', 'surface'] = 'surface'
    clearance_m: float = 0.0
    atmosphere_model: str = 'exponential_v4'
    upper_extension: str = 'isothermal_v4'
    reference_comparison: Literal['summer', 'winter', 'global'] | None = None
    weather_name: str | None = None
    rain_top_method: Literal['freezing_level'] | None = None
    setting_evidence: dict[str, dict] = field(default_factory=dict)

    def __post_init__(self):
        validate_environment_metadata(self)


@dataclass(frozen=True)
class LinkCase:
    ends: tuple[End, End]
    directions: tuple[Requirement, ...]
    environment: Environment
    frequencies_ghz: tuple[float, ...] = (110.,)
    objective: str = MARGIN
    target_margin_db: float = 0.
    device_end: int = 0
    device_field: str = 'power'
    distance_limit_km: float = 1000.
    automatic_defaults: bool = False

    def __post_init__(self):
        if type(self.automatic_defaults) is not bool:
            raise ValueError('自动预填设置须为布尔值。')
        if len(self.ends) != 2 or len(self.directions) not in (1, 2):
            raise ValueError('须设置两个端点和一条或两条链路方向。')
        if any(not isfinite(f) or not 1 <= f <= 1000 for f in self.frequencies_ghz):
            raise ValueError('频率须在 1–1000 GHz 范围内。')
        if self.objective not in CRITERIA or self.device_end not in (0, 1):
            raise ValueError('无效求解目标或端点。')


@dataclass(frozen=True)
class LinkResult:
    objective: str
    criterion: str
    rows: list[dict]
    best: dict | None
    typical_inputs: dict[tuple[str, str], TracedInput] = field(default_factory=dict)


def value(inputs, field, default=None):
    item = inputs.get(field)
    return default if item is None else item.value


def put(inputs, key, number, unit):
    return {**inputs, key: trace(number, unit, '软件生成', 'derived')}


def _need(inputs, names, scope, missing):
    record_fields(scope, inputs, names)
    result = tuple(value(inputs, field) for field in names)
    missing.update((scope, field, '') for field, v in zip(names, result) if v is None)
    return result


@lru_cache(maxsize=192)
def _propagation(atmosphere, heights, surface_distance, ground_height, rain, fog, polarization, clearance):
    if any(height >= 100_000 for height in heights):
        raise ValueError('端点海拔须位于地表与 100 km 大气顶之间。')
    ray = geometry(atmosphere, *heights, surface_distance, ground_height_m=ground_height, clearance_m=clearance)
    return Propagation(atmosphere, ray, heights, ground_height, rain, fog, polarization)


def path_for(case, missing, distance_km=None):
    env = case.environment
    if env.atmosphere_model == 'p835_7':
        latitude = profile_latitude(case)
        atmosphere = standard_profile(env, latitude)
        if env.reference_comparison != 'global' and latitude is None:
            (scope, field), _ = station_latitude_input(case)
            missing.add((scope, field, '季节剖面需要站点纬度' if scope == 'environment' else ''))
        elif atmosphere is None:
            for key in ('reference_altitude', *STATION_KEYS):
                item = env.inputs.get(key)
                if station_override(item) and item.value is None:
                    missing.add(('environment', key, ''))
        record_fields('environment', env.inputs, STATION_KEYS)
    else:
        weather = _need(env.inputs, ATMOSPHERE_KEYS, 'environment', missing)
        atmosphere = None
    if env.ground_height_m is None:
        station = ground_station_index(case.ends)
        if env.atmosphere_model == 'p835_7' and station is None and any(end.platform is None for end in case.ends):
            missing.update((f'end{i}', 'platform', '') for i, end in enumerate(case.ends) if end.platform is None)
        elif env.atmosphere_model != 'p835_7' or station is None or value(case.ends[station].values, 'height_msl') is not None:
            missing.add(('environment', 'ground_height_m', ''))
        # A ground endpoint with no elevation is already reported below.
    rain = liquid_rain_layer(env)
    for key, layer in (('rain', rain), ('fog', env.fog)):
        if layer.intensity is None:
            missing.add(('environment', f'{key}_intensity', ''))
        elif layer.intensity > 0:
            for edge in ('bottom_m', 'top_m'):
                if getattr(layer, edge) is None:
                    missing.add(('environment', f'{key}_{edge}', ''))
    heights = tuple(_need(end.values, ('height_msl',), f'end{i}', missing)[0] for i, end in enumerate(case.ends))
    if env.use_coordinates and distance_km is None:
        coordinates = [_need(end.values, ('latitude', 'longitude'), f'end{i}', missing)
                       for i, end in enumerate(case.ends)]
        surface = None if any(None in coord for coord in coordinates) else EARTH_RADIUS_M * central_angle_sphere(*coordinates[0], *coordinates[1])
    else:
        if distance_km is None:
            distance_km, = _need(env.inputs, ('distance_km',), 'environment', missing)
        surface = None if distance_km is None else distance_km * 1000
        if surface is not None and env.distance_mode == 'slant' and None not in heights:
            surface = arc_for_slant(surface, *heights)
    if missing:
        return None
    if env.atmosphere_model == 'exponential_v4':
        if weather[1] <= 150 or weather[2] <= 0 or weather[3] < 0 or weather[5] <= 0:
            raise ValueError('大气温度、气压、水汽密度或标高超出范围。')
        atmosphere = ExponentialAtmosphere(*weather)
    if atmosphere is None:
        return None
    path = _propagation(atmosphere, heights, surface, env.ground_height_m,
                        rain, env.fog, env.polarization_deg, env.clearance_m)
    settings_used = {'ground_height_m', 'clearance_m', 'rain_intensity', 'fog_intensity'}
    for name, layer in (('rain', rain), ('fog', env.fog)):
        if layer.intensity:
            settings_used.update((f'{name}_bottom_m', f'{name}_top_m'))
    if path.rain_km and 0 < rain.intensity:
        if env.polarization_deg is None:
            missing.add(('environment', 'polarization_deg', ''))
            return None
        settings_used.add('polarization_deg')
    if env.weather_name == '雾' and env.fog.intensity and setting_input(env, 'fog_top_m').manual_override is False:
        record_fields('environment', env.inputs, ('fog_thickness_m',))
    for key in settings_used.intersection(env.setting_evidence):
        record_item('environment', key, setting_input(env, key))
    return path


def _rf(end, key, frequency, scope, missing, notes):
    item = end.rf.get(key)
    number, outside = (item.at(frequency) if item is not None else (None, False))
    if number is None:
        missing.add((scope, key, '超出曲线范围' if outside else ''))
    elif key in ('nf', 'tx_feed_loss', 'rx_feed_loss') and number < 0:
        raise ValueError('馈线损耗和接收机 NF 须非负。')
    else:
        record_item(scope, key, item.single)
        basis = ('按用户曲线' if item.curve_source == 'user' else '按厂家曲线') if item.points else '按单值假设'
        notes.setdefault(basis, set()).add(key)
    return number


def gain_from_geometry(end):
    return ('gain' not in end.rf and not end.antenna_gain_points and
            (value(end.values, 'reference_gain') is None or value(end.values, 'reference_frequency') is None))


def active_antenna_fields(end, *, use_gain, per_element=False):
    kind = end.antenna.kind
    fields = set()
    if use_gain and gain_from_geometry(end):
        fields.update(ANTENNA_BY_KIND[kind])
        fields.discard('element_spacing_lambda')  # Spacing affects beamwidth only.
    if value(end.values, 'pointing_error_deg') and value(end.values, 'beamwidth_deg') is None:
        fields.update(POINTING_SIZE_FIELDS[kind])
    if per_element:
        fields.add('element_count')
    return fields


def device_fields(end, index, flow):
    tx, rx = index < flow, 1-index < flow
    fields = {}
    if tx:
        if end.power_mode != 'eirp':
            fields['power'] = '发射功率'
        fields['eirp'] = '等效全向辐射功率'
    geometry = active_antenna_fields(end, use_gain=(tx and end.power_mode != 'eirp' or rx and end.receive_mode != 'gt'),
                                     per_element=tx and end.power_mode == 'per_element')
    for key in ('diameter_m', 'element_count'):
        if key in geometry:
            fields[key] = ANTENNA_FIELDS[key][0]
    return fields


def validate_device_target(case):
    if case.objective != DEVICE:
        return
    end = case.ends[case.device_end]
    if case.device_field not in device_fields(end, case.device_end, len(case.directions)):
        label = {'power': '发射功率', 'eirp': 'EIRP', 'diameter_m': '反射面口径', 'element_count': '阵元数'}.get(case.device_field, '设备参数')
        raise ValueError(f'{end.name}的{label}在当前配置下不参与预算，无法反求。')


def _gain(end, frequency, scope, missing):
    if 'gain' in end.rf:
        return _rf(end, 'gain', frequency, scope, missing, {})
    if end.antenna_gain_points:
        f, gain = zip(*end.antenna_gain_points)
        if not f[0] <= frequency <= f[-1]:
            missing.add((scope, 'gain_curve', '超出曲线范围'))
            return None
        return float(np.interp(frequency, f, gain))
    reference, ref_frequency = value(end.values, 'reference_gain'), value(end.values, 'reference_frequency')
    if reference is not None and ref_frequency is not None:
        record_fields(scope, end.values, ('reference_gain', 'reference_frequency'))
        return reference + 20*log10(frequency/ref_frequency)
    antenna = end.antenna
    fields = {'cassegrain': ('diameter_m', 'aperture_efficiency_pct'),
              'horn': ('horn_width_m', 'horn_height_m', 'aperture_efficiency_pct'),
              'phased_array': ('element_count', 'element_gain_dbi', 'array_efficiency_pct', 'scan_loss_db'),
              'other': ('fixed_gain_dbi',)}[antenna.kind]
    invalid = [f for f in fields if (f != 'scan_loss_db' and f in end.values and end.values[f].value is None) or
               f in POSITIVE_ANTENNA_FIELDS and getattr(antenna, f) <= 0]
    if invalid:
        missing.update((scope, f, '') for f in invalid)
        return None
    record_fields(scope, end.values, fields)
    if antenna.kind == 'cassegrain':
        record_fields(scope, end.values, ('surface_rms_m',))
    if antenna.kind == 'phased_array' and antenna.element_count % 1:
        from .calculations import phased_array_gain_dbi
        gain = phased_array_gain_dbi(antenna) + 10*log10(antenna.element_count/round(antenna.element_count))
    else:
        gain = float(antenna_gain(np.array([frequency]), antenna)[0])
    surface = value(end.values, 'surface_rms_m', 0.)
    if surface and antenna.kind == 'cassegrain':
        gain -= surface_rms_loss_db(frequency, surface)
    return gain


def _pointing(end, frequency, scope, missing, warnings):
    record_fields(scope, end.values, ('pointing_error_deg',))
    error = value(end.values, 'pointing_error_deg') or 0.
    if error == 0:
        return 0.
    beamwidth = value(end.values, 'beamwidth_deg')
    if beamwidth is None:
        record_fields(scope, end.values, POINTING_SIZE_FIELDS[end.antenna.kind])
        beamwidth = float(antenna_hpbw_deg(np.array([frequency]), end.antenna)[0])
    else:
        record_fields(scope, end.values, ('beamwidth_deg',))
    if not isfinite(beamwidth) or beamwidth <= 0 or end.antenna.kind == 'other' and 'beamwidth_deg' not in end.values:
        missing.add((scope, 'beamwidth_deg', ''))
        return None
    p = pointing_loss_from_hpbw(np.array([beamwidth]), error)
    if p.model_limit_mask[0]:
        warnings.add('指向误差超出主瓣模型范围')
    elif p.severe_mask[0]:
        warnings.add('指向误差超过半波束宽度')
    return float(p.loss_per_end_db[0])


def _profile(end, frequency, rate, missing, scope):
    if rate is None:
        return None
    profiles = [p for p in end.rate_profiles if p.supports_frequency(frequency) and p.capacity_mbps >= rate]
    if not profiles:
        from .device_profiles import band_text
        supported = [band for p in end.rate_profiles for band in p.bands_ghz]
        reason = '规格表支持 ' + band_text(supported) if supported and not any(p.supports_frequency(frequency) for p in end.rate_profiles) else '速率超出规格档'
        missing.add((scope, 'rate_profiles', reason))
        return None
    return min(profiles, key=lambda p: (p.capacity_mbps, p.receiver_threshold_dbm))


def _direction(case, frequency, index, path, losses, path_missing, *, inspect_only=False):
    tx, rx = case.ends[index], case.ends[1-index]
    tx_scope, rx_scope, scope = f'end{index}', f'end{1-index}', f'direction{index}'
    req = case.directions[index].values
    missing = set(path_missing)
    advisory = set()
    warnings = set()
    notes = {}
    for end, role, location in ((tx, 'tx', tx_scope), (rx, 'rx', rx_scope)):
        for group in (role, 'antenna'):
            if group == 'antenna' and (role == 'tx' and tx.power_mode == 'eirp' or role == 'rx' and rx.receive_mode == 'gt'):
                continue
            selection = end.device_sources.get(group)
            if selection and not any(lo <= frequency <= hi for lo,hi in selection['bands_ghz']):
                from .device_profiles import band_text
                missing.add((location, 'library_' + group, '设备支持 ' + band_text(tuple(map(tuple, selection['bands_ghz'])))))
    rate = value(req, 'rate_mbps')
    modulation = value(req, 'modulation')
    bandwidth = value(req, 'bandwidth_mhz')
    required_snr = value(req, 'required_snr')
    tx_profiles = tx.tx_rate_profiles or tx.rate_profiles
    use_tx_profile = bool(tx_profiles and tx.use_tx_profile and tx.power_mode != 'eirp')
    use_rx_profile = bool(rx.receive_mode == 'threshold' and rx.rate_profiles)
    if use_tx_profile or use_rx_profile or case.objective == RATE:
        record_fields(scope, req, ('rate_mbps',))
    if rx.receive_mode != 'threshold':
        record_fields(scope, req, ('required_snr',))
        if case.objective != RATE and bandwidth is not None:
            record_fields(scope, req, ('bandwidth_mhz',))
    if (use_tx_profile or use_rx_profile or case.objective == RATE) and rate is None:
        missing.add((scope, 'rate_mbps', ''))
    tx_profile = _profile(replace(tx, rate_profiles=tx_profiles), frequency, rate, missing, tx_scope) if use_tx_profile else None
    rx_profile = _profile(rx, frequency, rate, missing, rx_scope) if use_rx_profile else None
    if rx.receive_mode == 'threshold':
        required_snr = None
        modulation = rx_profile.modulation if rx_profile else None
        bandwidth = rx_profile.occupied_bw_mhz if rx_profile else None
    elif case.objective == RATE or bandwidth is None:
        bandwidth = None
        if rate is not None or case.objective == RATE:
            names = ('bits_per_symbol', 'phy_efficiency', 'bandwidth_factor')
            record_fields(scope, req, ('rate_mbps', *names))
            bits, efficiency, factor = (value(req, key) for key in names)
            if case.objective == RATE:
                _need(req, names, scope, missing)
            elif bits and efficiency and factor is None:
                factor = 1.
            if None not in (rate, bits, efficiency, factor):
                if not 0 < efficiency <= 1 or not 0 < factor <= 2 or bits < 1 or int(bits) != bits:
                    raise ValueError('每符号比特数须为正整数，物理层效率须大于 0 且不超过 1，带宽系数须大于 0 且不超过 2。')
                bandwidth = rate / (bits * efficiency) * factor
    bandwidth_hz = None if bandwidth is None else bandwidth*1e6
    record_fields(scope, req, ('extra_loss', 'beam_loss'))
    extra = value(req, 'extra_loss') or 0.
    beam = value(req, 'beam_loss') or 0.
    if min(extra, beam) < 0:
        raise ValueError('额外衰减与波束损耗须非负。')
    tx_gain = _gain(tx, frequency, tx_scope, missing) if tx.power_mode != 'eirp' else None
    rx_gain = _gain(rx, frequency, rx_scope, missing) if rx.receive_mode != 'gt' else None
    tx_point = _pointing(tx, frequency, tx_scope, missing, warnings)
    rx_point = _pointing(rx, frequency, rx_scope, missing, warnings)
    tx_feed = None
    power = None
    if tx.power_mode == 'eirp':
        eirp = (_rf(tx, 'eirp', frequency, tx_scope, missing, notes) if 'eirp' in tx.rf else
                _need(tx.values, ('eirp',), tx_scope, missing)[0])
    else:
        power = tx_profile.tx_power_dbm if tx_profile else _rf(tx, 'power', frequency, tx_scope, missing, notes)
        tx_feed = _rf(tx, 'tx_feed_loss', frequency, tx_scope, missing, notes)
        if tx.use_p1db:
            backoff, = _need(tx.values, ('backoff',), tx_scope, missing)
            power = None if None in (power, backoff) else power-backoff
        total_power = power
        if power is not None and tx.power_mode == 'per_element':
            record_fields(tx_scope, tx.values, ('element_count',))
            total_power = power + 10*log10(tx.antenna.element_count) if tx.antenna.element_count >= 1 else None
        eirp = None if None in (total_power, tx_feed, tx_gain) else total_power - tx_feed + tx_gain
    aperture = None
    if losses and None not in (eirp, rx_gain, tx_point, rx_point, extra, beam):
        aperture = eirp - losses['total_path_loss_db'] - extra - beam - tx_point - rx_point + rx_gain
    temperature = noise = brightness = snr = margin = gt = cno = threshold = None
    rx_feed = _rf(rx, 'rx_feed_loss', frequency, rx_scope, missing, notes) if rx.receive_mode != 'gt' else None
    input_power = None if None in (aperture, rx_feed) else aperture-rx_feed
    boundary = None
    if rx.receive_mode == 'threshold':
        if rx_profile is not None:
            threshold = rx_profile.receiver_threshold_dbm
        elif not use_rx_profile:
            threshold, = _need(req, ('receiver_threshold',), scope, missing)
        if None not in (threshold, input_power):
            margin = input_power-threshold
    else:
        if (bandwidth_hz is None or bandwidth_hz <= 0) and case.objective != RATE:
            missing.add((scope, 'bandwidth_mhz', ''))
        if required_snr is None:
            missing.add((scope, 'required_snr', ''))
        if rx.receive_mode == 'gt':
            gt = (_rf(rx, 'gt', frequency, rx_scope, missing, notes) if 'gt' in rx.rf else
                  _need(rx.values, ('gt',), rx_scope, missing)[0])
            if losses and None not in (gt, eirp, tx_point, rx_point):
                cno = eirp - losses['total_path_loss_db'] - tx_point - rx_point - extra - beam + gt - 10*log10(1.380649e-20)
                if bandwidth_hz and bandwidth_hz > 0:
                    snr = cno - 10*log10(bandwidth_hz)
                    margin = snr-required_snr if required_snr is not None else None
        else:
            nf = _rf(rx, 'nf', frequency, rx_scope, missing, notes)
            other_noise, = _need(rx.values, ('antenna_noise',), rx_scope, missing)
            feed_temperature = (0. if rx_feed == 0 else
                                _need(rx.values, ('feed_temperature',), rx_scope, missing)[0])
            if path is not None:
                ground = value(case.environment.inputs, 'ground_brightness')
                if inspect_only:
                    boundary = 'ground' if path.looks_at_ground(1-index) else 'sky'
                else:
                    brightness, boundary = path.brightness(frequency, 1-index, ground)
                if boundary == 'ground':
                    record_fields('environment', case.environment.inputs, ('ground_brightness',))
                if boundary == 'ground' and ground is None:
                    missing.add(('environment', 'ground_brightness', ''))
            chain = formal_noise_power_dbm(bandwidth_hz if bandwidth_hz and bandwidth_hz > 0 else None,
                                           brightness, other_noise, rx_feed, feed_temperature, nf)
            temperature = chain.get('system_noise_temperature_k')
            noise = chain.get('noise_power_dbm')
            if None not in (temperature, rx_gain, rx_feed):
                gt = rx_gain-rx_feed-10*log10(temperature)
        signal = aperture if rx.receive_mode == 'gt' else input_power
        if None not in (signal, noise):
            snr = signal-noise
            cno = snr+10*log10(bandwidth_hz)
            if required_snr is not None:
                margin = snr-required_snr
    guide = value(req, 'guide_threshold') if value(req, 'guide_enabled') else None
    coverage = value(req, 'coverage') if value(req, 'coverage_enabled') else None
    if value(req, 'guide_enabled', 0) and guide is None:
        advisory.add((scope, 'guide_threshold', ''))
    if value(req, 'coverage_enabled', 0) and coverage is None:
        advisory.add((scope, 'coverage', ''))
    if advisory:
        if beam is not None:
            warnings.add(f'窄跟踪，波束损耗 {beam:g} dB')
        if any(field == 'coverage' for _, field, _ in advisory):
            warnings.add('覆盖角未定')
        if any(field == 'guide_threshold' for _, field, _ in advisory):
            warnings.add('导引检测未判定')
    if losses and losses['hydrometeor_extrapolation']:
        warnings.add('200 GHz 以上雨雾工程外推')
    return {**losses, 'direction': 'A→B' if index == 0 else 'B→A', 'frequency_ghz': frequency,
            'transmit_power_dbm': power, 'power_mode': tx.power_mode, 'transmit_feed_loss_db': tx_feed,
            'transmit_gain_dbi': tx_gain, 'transmit_eirp_dbm': eirp, 'extra_loss_db': extra, 'beam_gain_loss_db': beam,
            'tx_pointing_loss_db': tx_point, 'rx_pointing_loss_db': rx_point, 'receive_gain_dbi': rx_gain,
            'minimum_altitude_m': path.geometry.minimum_altitude_m if path else None,
            'received_power_dbm': aperture, 'receiving_feed_loss_db': rx_feed,
            'received_power_at_receiver_input_dbm': input_power, 'bandwidth_hz': bandwidth_hz,
            'atmospheric_brightness_k': brightness, 'brightness_boundary': boundary,
            'system_noise_temperature_k': temperature, 'noise_power_dbm': noise, 'actual_snr_db': snr,
            'required_snr_db': required_snr, 'receiver_threshold_dbm': threshold,
            'link_margin_db': margin if not missing else None, 'cno_dbhz': cno, 'gt_dbk': gt,
            'eirp_plus_gt': None if None in (eirp, gt) else eirp+gt, 'rate_mbps': rate, 'modulation': modulation,
            'guide_detectable': None if None in (guide, aperture) else aperture >= guide,
            'missing': sorted(missing | advisory), 'margin_status': 'evaluated' if margin is not None and not missing else 'not_evaluable',
            'overall_status': 'not_evaluable' if missing else 'partially_evaluated' if advisory else 'evaluated',
            'warnings': sorted(warnings), 'assumptions': {k: sorted(v) for k, v in notes.items()}}


def evaluate(case, frequency, *, distance_km=None, path=None):
    missing = set()
    obstruction = None
    if path is None:
        try:
            path = path_for(case, missing, distance_km)
        except ObstructedPath as exc:
            obstruction = str(exc)
    losses = path.losses(frequency) if path else {}
    budgets = [_direction(case, frequency, index, path, losses, missing) for index in range(len(case.directions))]
    weaker = min(budgets, key=lambda row: row['link_margin_db']) if all(row['link_margin_db'] is not None for row in budgets) else None
    warnings = sorted({w for d in budgets for w in d['warnings']})
    if obstruction:
        for budget in budgets:
            budget['overall_status'] = 'not_evaluable'
        warnings.append(obstruction)
    return {'frequency_ghz': frequency, 'budgets': budgets, 'weaker_direction': weaker['direction'] if weaker else None,
            'weaker_margin_db': weaker['link_margin_db'] if weaker else None,
            'missing': sorted({tuple(x) for d in budgets for x in d['missing']}), 'warnings': warnings,
            **({'reason': obstruction} if obstruction else {}),
            'minimum_clearance_m': (minimum_clearance_height_m(frequency, path.geometry.surface_distance_m)
             if path and max(path.heights) - path.ground_height_m <= 100 else None)}


def _replace_device(case, number):
    name = case.device_field
    index = case.device_end
    end = case.ends[index]
    if name in {'power', 'eirp'}:
        item = FrequencyDependentInput('dBm', single=trace(number, 'dBm', '反推结果', 'derived'))
        if name == 'power':
            end = replace(end, rf={**end.rf, 'power': item}, use_p1db=False,
                          power_mode='total' if end.power_mode == 'eirp' else end.power_mode, use_tx_profile=False)
        elif 'eirp' in end.rf:
            end = replace(end, rf={**end.rf, 'eirp': item}, power_mode='eirp')
        else:
            end = replace(end, values={**end.values, 'eirp': item.single}, power_mode='eirp')
    elif name == 'diameter_m' and end.antenna.kind == 'cassegrain' or name == 'element_count' and end.antenna.kind == 'phased_array':
        end = replace(end, antenna=replace(end.antenna, **{name: number}),
                      values=put(end.values, name, number, 'm' if name == 'diameter_m' else '-'))
    else:
        raise ValueError('未知量与所选天线类型不匹配。')
    ends = list(case.ends)
    ends[index] = end
    return replace(case, ends=tuple(ends))


def _device(case, frequency, path):
    target, name = case.target_margin_db, case.device_field
    if name in {'power', 'eirp'}:
        trial = evaluate(_replace_device(case, 0.), frequency, path=path)
        if any(d['link_margin_db'] is None for d in trial['budgets']):
            return {**trial, 'solution': None}
        if any(d['link_margin_db'] < target for i, d in enumerate(trial['budgets']) if i != case.device_end):
            return {**trial, 'solution': None, 'reason': '另一方向达不到目标余量'}
        solution = target - trial['budgets'][case.device_end]['link_margin_db']
    else:
        is_count = name == 'element_count'
        sizes = np.geomspace(1 if is_count else .001, 1e7 if is_count else 1000, 95)
        previous = None
        solution = None
        for size in sizes:
            row = evaluate(_replace_device(case, size), frequency, path=path)
            margin = row['weaker_margin_db']
            if margin is None:
                return {**row, 'solution': None}
            if margin >= target:
                solution = (float(size) if previous is None else brentq(
                    lambda d: evaluate(_replace_device(case, d), frequency, path=path)['weaker_margin_db']-target,
                    previous, size, xtol=1e-12))
                break
            previous = size
        if solution is None:
            return {**row, 'solution': None, 'reason': '搜索范围内未达到目标'}
        if is_count:
            solution = ceil(solution)
    row = evaluate(_replace_device(case, solution), frequency, path=path)
    return {**row, 'solution': solution, 'residual_db': row['weaker_margin_db']-target}


def _rate_options(case, frequency):
    for index, req in enumerate(case.directions):
        if req.rate_options:
            yield req.rate_options
            continue
        end = case.ends[1-index]
        if end.receive_mode != 'threshold' or not end.rate_profiles:
            raise ValueError(f'{"A→B" if index == 0 else "B→A"} 须填写速率档。')
        rates = {r.capacity_mbps for r in end.rate_profiles if r.supports_frequency(frequency)}
        if not rates:
            rates = {r.capacity_mbps for r in end.rate_profiles}
        yield tuple(Requirement(put(req.values, 'rate_mbps', rate, 'Mbps')) for rate in rates)


def _rate(case, frequency, path):
    selected = []
    warnings = set()
    for index, options in enumerate(_rate_options(case, frequency)):
        choice = None
        rejected = None
        signatures = set()
        for req in sorted(options, key=lambda r: value(r.values, 'rate_mbps') or 0., reverse=True):
            trial = list(case.directions)
            trial[index] = req
            row = evaluate(replace(case, directions=tuple(trial)), frequency, path=path)
            d = row['budgets'][index]
            signatures.add((d['bandwidth_hz'], d['required_snr_db'], d['receiver_threshold_dbm']))
            if d['rate_mbps'] is not None and d['link_margin_db'] is not None and d['link_margin_db'] >= case.target_margin_db:
                if choice is None:
                    choice = req
            else:
                rejected = row
        if len(options) > 1 and len(signatures) == 1 and next(iter(signatures))[0] is not None:
            warnings.add('余量与速率无关')
        if choice is None:
            return {**rejected, 'solution': None,
                    'reason': '待填输入' if rejected['budgets'][index]['link_margin_db'] is None else '速率档未达到目标余量',
                    'warnings': sorted(warnings | set(rejected['warnings']))}
        selected.append(choice)
    row = evaluate(replace(case, directions=tuple(selected)), frequency, path=path)
    return {**row, 'solution': min(d['rate_mbps'] for d in row['budgets']),
            'warnings': sorted(warnings | set(row['warnings']))}


def _distance(case, frequency):
    heights = [value(end.values, 'height_msl') for end in case.ends]
    start = max(0.001, abs(heights[0]-heights[1])/1000) if None not in heights and case.environment.distance_mode == 'slant' else .001
    limit = case.distance_limit_km
    if not start < limit <= 1200:
        raise ValueError('检索上限须大于最小距离且不超过 1200 km。')
    target = case.target_margin_db

    def trial(d):
        return evaluate(case, frequency, distance_km=d)

    previous = None
    bracket = None
    feasible = None
    row = None
    obstruction = False
    for distance in map(float, np.geomspace(start, limit, 40)):
        row = trial(distance)
        obstruction = row.get('reason') == str(ObstructedPath())
        if obstruction and previous is not None:
            visible, blocked = previous, distance
            while blocked - visible > 1e-9:
                midpoint = (visible + blocked) / 2
                if trial(midpoint).get('reason') == str(ObstructedPath()):
                    blocked = midpoint
                else:
                    visible = midpoint
            distance = visible
            row = trial(distance)
        margin = row['weaker_margin_db']
        if margin is None:
            return {**row, 'solution': None}
        if margin >= target:
            feasible = float(distance)
            bracket = None
        elif previous is not None and feasible == previous:
            bracket = feasible, float(distance)
        previous = distance
        if obstruction:
            if margin >= target:
                return {**row, 'solution': distance, 'reason': '受地球遮挡限制',
                        'residual_db': margin-target, 'distance_tolerance_km': 1e-9}
            break
    if bracket is None:
        reason = '搜索上限仍满足目标余量' if feasible is not None else '搜索范围内未达到目标'
        return {**row, 'solution': None, 'reason': reason}
    solution = brentq(lambda d: trial(d)['weaker_margin_db']-target, *bracket, xtol=1e-9, rtol=1e-12)
    row = trial(solution)
    return {**row, 'solution': solution, 'residual_db': row['weaker_margin_db']-target, 'distance_tolerance_km': 1e-9}


def required_inputs(case):
    """Inspect active inputs and geometry without evaluating signal or noise losses."""
    case = prepare_case_inputs(case)
    validate_device_target(case)
    missing = set()
    if not case.frequencies_ghz:
        missing.add(('requirements', 'frequency', ''))
    if case.objective == DEVICE:
        defaults = {'power': 0., 'eirp': 0., 'diameter_m': 1., 'element_count': 1.}
        case = _replace_device(case, defaults[case.device_field])
    distance = None
    if case.objective == DISTANCE:
        heights = [value(end.values, 'height_msl') for end in case.ends]
        distance = 0.001
        if case.environment.distance_mode == 'slant' and None not in heights:
            distance = max(distance, abs(heights[0] - heights[1]) / 1000)
    try:
        path = path_for(case, missing, distance)
    except ObstructedPath:
        path = None
    frequencies = case.frequencies_ghz
    has_bands = any(end.rate_profiles or end.tx_rate_profiles or end.device_sources for end in case.ends)
    probe = (sorted(set(frequencies)) if has_bands else sorted({min(frequencies), max(frequencies)})) if frequencies else [110.]
    for frequency in probe:
        directions = list(case.directions)
        if case.objective == RATE:
            for index, req in enumerate(directions):
                rx = case.ends[1-index]
                if req.rate_options:
                    choice = req.rate_options[0]
                elif rx.receive_mode == 'threshold' and rx.rate_profiles:
                    profile = next((p for p in rx.rate_profiles if p.supports_frequency(frequency)), rx.rate_profiles[0])
                    choice = Requirement(put(req.values, 'rate_mbps', profile.capacity_mbps, 'Mbps'))
                else:
                    missing.add((f'direction{index}', 'rate_options', ''))
                    choice = Requirement(put(req.values, 'rate_mbps', 1., 'Mbps'))
                directions[index] = choice
        inspected = replace(case, directions=tuple(directions))
        for index in range(len(directions)):
            budget = _direction(inspected, frequency, index, path, {}, (), inspect_only=True)
            missing.update(x for x in budget['missing'] if frequencies or not x[2])
    return sorted(missing)


def calculate(case, *, cancel=None):
    case = prepare_case_inputs(case)
    with collect_typical_inputs(case) as used:
        result = _calculate(case, cancel=cancel)
    return replace(result, typical_inputs=used)


def _calculate(case, *, cancel=None):
    validate_device_target(case)
    if not case.frequencies_ghz:
        raise ValueError('须填写频率。')
    rows = []
    blocked = False
    try:
        path = None if case.objective == DISTANCE else path_for(case, set())
    except ObstructedPath:
        path = None
        blocked = True
    for frequency in case.frequencies_ghz:
        if cancel and cancel():
            raise InterruptedError('已取消')
        if case.objective == MARGIN or blocked:
            row = evaluate(case, frequency, path=path)
            row['solution'] = row['weaker_margin_db']
        elif case.objective == DEVICE:
            row = _device(case, frequency, path)
        elif case.objective == RATE:
            row = _rate(case, frequency, path)
        else:
            row = _distance(case, frequency)
        if row['solution'] is None and 'reason' not in row:
            row['reason'] = '待填输入' if row['missing'] else '未求得结果'
        rows.append(row)
    best = min((r for r in rows if r['solution'] is not None),
               key=lambda r: (r['solution'] if case.objective == DEVICE else -r['solution'], r['frequency_ghz']),
               default=None)
    criterion = '链路余量最大' if case.objective == MARGIN and len(case.directions) == 1 else CRITERIA[case.objective]
    return LinkResult(case.objective, criterion, rows, best)
