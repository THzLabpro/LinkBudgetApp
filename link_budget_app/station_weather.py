"""Station weather entry and the evidence retained with each weather setting."""
from dataclasses import replace

from .airground import TracedInput, trace
from .atmosphere_reference import REFERENCE_NAMES, ReferenceAtmosphere, reference_reading, reference_source
from .propagation_p676.atmosphere import ExponentialAtmosphere
from .propagation_p676.background import ExtendedAtmosphere


SETTING_FIELDS = {
    'ground_height_m': ('站点地面海拔', 'm'), 'clearance_m': ('地表余隙', 'm'),
    'polarization_deg': ('极化倾角', '°'),
    'rain_intensity': ('雨强', 'mm/h'), 'rain_bottom_m': ('雨层底海拔', 'm'), 'rain_top_m': ('雨层顶海拔', 'm'),
    'fog_intensity': ('雾液态水密度', 'g/m³'), 'fog_bottom_m': ('雾层底海拔', 'm'), 'fog_top_m': ('雾层顶海拔', 'm'),
}
WEATHER_PRESETS = {'晴': (0., 0.), '小雨': (1.5, 0.), '中雨': (6.9, 0.), '大雨': (14.9, 0.), '雾': (0., .05)}
RAIN_SOURCE = 'DB63/T 2048—2022（青海），1 小时等级上限'
FOG_SOURCE = 'ITU-R P.840-9 附件 1，中等雾'
NO_LIQUID_RAIN = '本工况液态雨衰取 0，雪衰未建模'
RAIN_TOP_SOURCE = '工程假设：雨顶取方案指数剖面 0 °C 层'
FOG_DEPTH_SOURCE = '工程假设：贴地雾层厚度 300 m'
ATMOSPHERE_KEYS = ('reference_altitude', 'temperature', 'total_pressure', 'water_vapour_density',
                   'temperature_lapse', 'water_scale_height')


def edit_label(manual_override):
    if manual_override is None:
        return '未记录'
    return '手改' if manual_override else '自动'


def setting_input(env, key):
    group, _, name = key.partition('_')
    number = getattr(getattr(env, group), name) if group in ('rain', 'fog') else getattr(env, key)
    evidence = env.setting_evidence.get(key, {'source': '方案设置', 'status': 'initial'})
    return TracedInput(number, SETTING_FIELDS[key][1], **evidence)


def validate_environment_metadata(env):
    if (env.atmosphere_model, env.upper_extension) not in {('exponential_v4', 'isothermal_v4'), ('p835_7', 'p835_7')}:
        raise ValueError('此版本无法计算方案指定的大气剖面或高空延拓。')
    if env.atmosphere_model == 'p835_7' and env.reference_comparison not in REFERENCE_NAMES:
        raise ValueError('标准剖面须选择夏季、冬季或全球参考大气。')
    if env.reference_comparison is not None and env.reference_comparison not in REFERENCE_NAMES:
        raise ValueError('参考大气选项无效。')
    if env.rain_top_method not in (None, 'freezing_level'):
        raise ValueError('雨顶计算方式无效。')
    if env.weather_name is not None and not isinstance(env.weather_name, str):
        raise ValueError('天气名称须为文字。')
    if not isinstance(env.setting_evidence, dict):
        raise ValueError('天气和地表参数来源须为对象。')
    for key, evidence in env.setting_evidence.items():
        if key not in SETTING_FIELDS or not isinstance(evidence, dict):
            raise ValueError('天气或地表参数的来源格式有误。')
        setting_input(env, key)


def with_settings(env, updates):
    """Keep weather numbers in their original fields; only metadata is stored separately."""
    fields = {}
    layers = {'rain': {}, 'fog': {}}
    evidence = dict(env.setting_evidence)
    for key, item in updates.items():
        if item == setting_input(env, key):
            continue
        evidence[key] = {name: getattr(item, name) for name in ('source', 'status', 'uncertainty', 'manual_override')}
        group, _, name = key.partition('_')
        if group in layers:
            layers[group][name] = item.value
        else:
            fields[key] = item.value
    if not fields and not any(layers.values()):
        return env
    for name, changes in layers.items():
        if changes:
            fields[name] = replace(getattr(env, name), **changes)
    return replace(env, setting_evidence=evidence, **fields)


def follows_template(item):
    return item.manual_override is not True and item.status != 'field_measured'


STATION_KEYS = ('temperature', 'total_pressure', 'water_vapour_density')
STATION_UNITS = ('K', 'hPa', 'g/m³')


def ground_station_index(ends):
    """Choose a single ground endpoint for both elevation and latitude; ties keep A first."""
    ground = [i for i, end in enumerate(ends) if end.platform == 'ground']
    def height(index):
        item = ends[index].values.get('height_msl')
        return item.value if item is not None and item.value is not None else float('inf')
    return min(ground, key=height, default=None)


def station_latitude_input(case):
    index = ground_station_index(case.ends)
    if index is not None:
        item = case.ends[index].values.get('latitude')
        if (item is not None and item.value is not None) or (case.environment.use_coordinates and case.objective != 'distance'):
            return (f'end{index}', 'latitude'), item
    return ('environment', 'site_latitude'), case.environment.inputs.get('site_latitude')


def profile_latitude(case):
    _, item = station_latitude_input(case)
    return item.value if item is not None else None


GROUND_HEIGHT_SOURCES = ('A 端天线中心海拔', 'B 端天线中心海拔')


def refresh_ground_height(case):
    env = case.environment
    if env.atmosphere_model != 'p835_7':
        return env
    current = setting_input(env, 'ground_height_m')
    derived = current.manual_override is False and current.source in GROUND_HEIGHT_SOURCES
    if not follows_template(current) or (current.value is not None and not derived):
        return env
    index = ground_station_index(case.ends)
    if index is None:
        if not derived:
            return env
        ground = trace(None, 'm', '待填写')
    else:
        height = case.ends[index].values.get('height_msl')
        ground = trace(height.value if height else None, 'm', GROUND_HEIGHT_SOURCES[index], 'derived', manual_override=False)
    return with_settings(env, {'ground_height_m': ground})


def station_override(item):
    return item is not None and (item.manual_override is True or item.status == 'field_measured'
                                 or (item.value is not None and 'era5' in item.source.casefold()))


def has_station_observations(env):
    return any(station_override(env.inputs.get(key)) for key in STATION_KEYS)


def station_altitude(env):
    item = env.inputs.get('reference_altitude')
    if env.atmosphere_model != 'p835_7':
        return item.value if item is not None else env.ground_height_m
    if has_station_observations(env) and item is not None and (item.manual_override is not False or station_override(item)):
        if item.value is not None or item.manual_override is True:
            return item.value
    return env.ground_height_m


def standard_profile(env, latitude):
    mode = env.reference_comparison
    if mode is None or (mode != 'global' and latitude is None):
        return None
    overrides = [env.inputs.get(key) for key in STATION_KEYS]
    if not any(station_override(item) for item in overrides):
        return ReferenceAtmosphere(mode, latitude)
    altitude = station_altitude(env)
    if altitude is None or any(station_override(item) and item.value is None for item in overrides):
        return None
    ref = reference_reading(mode, altitude, latitude)
    t, p, w = [item.value if station_override(item) else nominal for item, nominal in zip(overrides, ref)]
    if ref.water_density_g_m3 == 0 and w != 0:
        raise ValueError('标准水汽密度为零，无法按比值订正该站点。')
    return ReferenceAtmosphere(mode, latitude, t - ref.temperature_k, p / ref.total_pressure_hpa,
                               w / ref.water_density_g_m3 if ref.water_density_g_m3 else 1.)


def refresh_station(env, latitude):
    if env.atmosphere_model != 'p835_7':
        return env
    altitude = station_altitude(env)
    source = reference_source(env.reference_comparison, latitude)
    available = altitude is not None and (env.reference_comparison == 'global' or latitude is not None)
    values = reference_reading(env.reference_comparison, altitude, latitude) if available else (None,) * 3
    inputs = dict(env.inputs)
    for key, unit, number in zip(STATION_KEYS, STATION_UNITS, values):
        if not station_override(inputs.get(key)):
            inputs[key] = trace(number, unit, source, 'derived', manual_override=False)
    anchor = inputs.get('reference_altitude')
    if anchor is None or (not station_override(anchor) and (anchor.manual_override is False or anchor.value is None)):
        inputs['reference_altitude'] = trace(altitude, 'm', '站点地面海拔', 'derived', manual_override=False)
    return replace(env, inputs=inputs)


def stored_atmosphere(env, latitude=...):
    """Use the same temperature and upper continuation as the saved budget profile."""
    if env.atmosphere_model == 'p835_7':
        if latitude is ...:
            item = env.inputs.get('site_latitude')
            latitude = item.value if item else None
        return standard_profile(env, latitude)
    parameters = [env.inputs[key].value if key in env.inputs else None for key in ATMOSPHERE_KEYS]
    if None in parameters or parameters[1] <= 150 or parameters[2] <= 0 or parameters[3] < 0 or parameters[5] <= 0:
        return None
    return ExtendedAtmosphere(ExponentialAtmosphere(*parameters))


def stored_rain_top(env, bottom, latitude=None):
    profile = stored_atmosphere(env, latitude)
    if bottom is None or profile is None:
        return None
    if isinstance(profile, ReferenceAtmosphere):
        from scipy.optimize import brentq
        def residual(height):
            return profile.state(height)['temperature_k'] - 273.15
        if residual(bottom) <= 0:
            return bottom
        lo = bottom
        while lo < 100_000.:
            hi = min(lo + 500., 100_000.)
            if residual(hi) <= 0:
                return brentq(residual, lo, hi)
            lo = hi
        return None
    base = profile.base
    upper = max(bottom, profile.transition_m)
    t_bottom = profile.state(bottom)['temperature_k']
    t_upper = profile.state(upper)['temperature_k']
    if max(t_bottom, t_upper) <= 273.15:
        return bottom
    if t_bottom > 273.15 >= t_upper:
        return base.reference_altitude_m + 1000. * (base.temperature_k - 273.15) / base.temperature_lapse_k_per_km
    return None


def rain_notice(env):
    if (env.rain_top_method != 'freezing_level' or not env.rain.intensity or
            not follows_template(setting_input(env, 'rain_top_m'))):
        return ''
    rain = env.rain
    if rain.top_m is None:
        return '缺少可用的 0 °C 层，请填写雨层顶海拔'
    if rain.bottom_m is not None and rain.top_m == rain.bottom_m:
        return NO_LIQUID_RAIN
    return ''


def liquid_rain_layer(env):
    return replace(env.rain, intensity=0.) if rain_notice(env) == NO_LIQUID_RAIN else env.rain


def refresh_weather_layers(env, latitude=None):
    updates = {}
    def automatic(key, number, source, status='derived'):
        if follows_template(setting_input(env, key)):
            updates[key] = trace(number, SETTING_FIELDS[key][1], source, status, manual_override=False)

    if env.rain_top_method == 'freezing_level' and env.rain.intensity:
        automatic('rain_bottom_m', env.ground_height_m, '站点地面海拔')
        bottom = updates.get('rain_bottom_m', setting_input(env, 'rain_bottom_m')).value
        if follows_template(setting_input(env, 'rain_top_m')):
            source = '工程假设：雨顶取所选大气剖面 0 °C 层' if env.atmosphere_model == 'p835_7' else RAIN_TOP_SOURCE
            automatic('rain_top_m', stored_rain_top(env, bottom, latitude), source)
    if env.weather_name == '雾' and 'fog_thickness_m' in env.inputs:
        automatic('fog_bottom_m', env.ground_height_m, '站点地面海拔')
        bottom = updates.get('fog_bottom_m', setting_input(env, 'fog_bottom_m')).value
        depth = env.inputs['fog_thickness_m']
        if depth.value is not None and depth.value <= 0:
            raise ValueError('雾层厚度须大于 0 m。')
        top = None if bottom is None or depth.value is None else bottom + depth.value
        automatic('fog_top_m', top, f'雾层底海拔加厚度 · {depth.source}')
    return with_settings(env, updates)


def preset_environment(env, name):
    rain, fog = WEATHER_PRESETS[name]
    sources = (('rain_intensity', rain, RAIN_SOURCE if rain else name + '天气'),
               ('fog_intensity', fog, FOG_SOURCE if fog else name + '天气'))
    updates = {key: trace(number, SETTING_FIELDS[key][1], source, 'typical', manual_override=False)
               for key, number, source in sources if follows_template(setting_input(env, key))}
    inputs = dict(env.inputs)
    if fog and 'fog_thickness_m' not in inputs:
        inputs['fog_thickness_m'] = trace(300., 'm', FOG_DEPTH_SOURCE, 'typical', manual_override=False)
    env = replace(with_settings(env, updates), inputs=inputs, weather_name=name,
                  rain_top_method='freezing_level' if rain else None)
    site = env.inputs.get('site_latitude')
    return refresh_weather_layers(env, site.value if site else None)


def comparison_at_site(case):
    env = case.environment
    latitude = profile_latitude(case)
    altitude = station_altitude(env)
    if altitude is None:
        field = '站点地面海拔' if env.atmosphere_model == 'p835_7' and not has_station_observations(env) else '大气参考海拔'
        raise ValueError(f'请填写{field}。')
    reading = reference_reading(env.reference_comparison, altitude, latitude)
    return altitude, latitude, reading, reference_source(env.reference_comparison, latitude)


def comparison_freezing_level(env, latitude):
    from .atmosphere_reference import reference_freezing_level
    if env.ground_height_m is None:
        return None, '待填站点地面海拔'
    level = reference_freezing_level(env.reference_comparison, env.ground_height_m, latitude)
    return level, '地表以上无连续液态雨层' if level is None else f'0 °C 层 {level:,.0f} m'


def prepare_case_inputs(case):
    """Refresh opted-in defaults. A v4 field with unknown edit history is left verbatim."""
    latitude = profile_latitude(case)
    env = refresh_weather_layers(refresh_station(refresh_ground_height(case), latitude), latitude)
    if not case.automatic_defaults:
        return case if env is case.environment else replace(case, environment=env)

    def set_default(values, key, number, unit, source):
        old = values.get(key)
        if old is None or (old.manual_override is False and old.status == 'typical' and old.source == source):
            values[key] = trace(number, unit, source, 'typical', manual_override=False)

    atmosphere = stored_atmosphere(env, latitude)
    def temperature(height):
        if height is not None and atmosphere is not None:
            return atmosphere.state(height)['temperature_k']
        return None

    ends = []
    for index, end in enumerate(case.ends):
        values = dict(end.values)
        antenna = end.antenna
        reference = values.get('reference_gain')
        if not end.antenna_gain_points and (reference is None or reference.value is None):
            defaults = {'cassegrain': ('aperture_efficiency_pct', 55.), 'horn': ('aperture_efficiency_pct', 50.),
                        'phased_array': ('array_efficiency_pct', 70.)}
            if antenna.kind in defaults:
                key, efficiency = defaults[antenna.kind]
                set_default(values, key, efficiency, '%', '工程典型天线效率')
                antenna = replace(antenna, **{key: values[key].value or 0.})
        if 1-index < len(case.directions) and end.receive_mode == 'noise':
            set_default(values, 'antenna_noise', 10., 'K', '工程典型天线其他噪声')
            height = values.get('height_msl')
            feed_loss = end.rf.get('rx_feed_loss')
            if feed_loss is None or feed_loss.single is None or feed_loss.single.value != 0.:
                set_default(values, 'feed_temperature', temperature(height.value if height else None), 'K',
                            '方案温度剖面在天线中心海拔处的气温')
        ends.append(replace(end, values=values, antenna=antenna))
    if any(ends[1-i].receive_mode == 'noise' for i in range(len(case.directions))):
        inputs = dict(env.inputs)
        ground = temperature(env.ground_height_m)
        set_default(inputs, 'ground_brightness', None if ground is None else .9*ground, 'K', '地表亮温工程近似')
        env = replace(env, inputs=inputs)
    return replace(case, ends=tuple(ends), environment=env)
