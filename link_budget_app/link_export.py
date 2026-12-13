"""Reviewable Chinese workbook and atomically published scan package."""
from datetime import datetime
from hashlib import file_digest
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .link import ANTENNA_BY_KIND, configured_antenna_input, value
from .link_cases import save_case
from .station_weather import SETTING_FIELDS, comparison_at_site, comparison_freezing_level, edit_label, has_station_observations, prepare_case_inputs, rain_notice, setting_input
from .atmosphere_reference import REFERENCE_NAMES
from .link_labels import ANTENNA_FIELDS, FIELD_LABELS, RF_LABELS, SCAN_COLUMN_LABELS

BUDGET_FIELDS = (
    ('transmit_power_dbm', '发射功率 (dBm)'), ('transmit_feed_loss_db', '发射馈线损耗 (dB)'),
    ('transmit_gain_dbi', '发射天线增益 (dBi)'), ('transmit_eirp_dbm', '等效全向辐射功率 EIRP (dBm)'), ('fspl_db', '自由空间路径损耗 (dB)'),
    ('gas_loss_db', '气体吸收 (dB)'), ('rain_loss_db', '雨衰 (dB)'), ('fog_loss_db', '雾衰 (dB)'),
    ('total_path_loss_db', '总路径损耗 (dB)'), ('extra_loss_db', '额外衰减 (dB)'), ('beam_gain_loss_db', '波束损耗 (dB)'),
    ('tx_pointing_loss_db', '发射指向损耗 (dB)'), ('rx_pointing_loss_db', '接收指向损耗 (dB)'),
    ('receive_gain_dbi', '接收天线增益 (dBi)'), ('received_power_dbm', '天线口面接收功率 (dBm)'),
    ('receiving_feed_loss_db', '接收馈线损耗 (dB)'), ('received_power_at_receiver_input_dbm', '接收机输入功率 (dBm)'),
    ('bandwidth_hz', '接收带宽 (MHz)'), ('atmospheric_brightness_k', '天线背景亮温 (K)'),
    ('system_noise_temperature_k', '系统噪声温度 (K)'), ('noise_power_dbm', '噪声功率 (dBm)'),
    ('actual_snr_db', '实际信噪比 SNR (dB)'), ('required_snr_db', '所需信噪比 SNR (dB)'),
    ('receiver_threshold_dbm', '规格表门限 (dBm)'), ('link_margin_db', '余量 (dB)'),
    ('cno_dbhz', 'C/N0 (dBHz)'), ('gt_dbk', 'G/T (dB/K)'), ('eirp_plus_gt', 'EIRP+G/T (dBm/K)'),
    ('guide_detectable', '导引可检测'),
)
STATUS_LABELS = dict(historical='历史值', initial='初始假设', derived='推导', vendor_pending='厂家待定',
                     field_measured='实测', synthetic='合成', typical='典型值')


def assumption_labels(row, multi):
    groups = {}
    for budget in row['budgets']:
        for kind, keys in budget['assumptions'].items():
            groups.setdefault(kind, set()).update(keys)
    for kind, keys in groups.items():
        if kind == '按单值假设' and multi:
            kind = '按频率平坦假设'
        yield kind + '：' + '、'.join(label for key,label in RF_LABELS.items() if key in keys)


def notes(row, multi):
    return ' / '.join((*dict.fromkeys(row['warnings']), *assumption_labels(row, multi)))


def _table(book, title, headers, rows):
    ws = book.create_sheet(title)
    ws.append(list(headers))
    for row in rows:
        ws.append([json.dumps(item, ensure_ascii=False) if isinstance(item, (dict, list, tuple)) else item for item in row])
    # Treat imported provenance strings as text even when they begin with '='.
    for row in ws:
        for cell in row:
            if cell.data_type == 'f':
                cell.data_type = 's'
            if isinstance(cell.value, float):
                cell.number_format = '0.000E+00' if 0 < abs(cell.value) < 0.001 else '0.######'
    for cell in ws[1]:
        cell.fill = PatternFill('solid', fgColor='193343')
        cell.font = Font(color='FFFFFF', bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical='center')
        ws.column_dimensions[get_column_letter(cell.column)].width = max(15, min(50, 2+len(str(cell.value))*2))
    ws.row_dimensions[1].height = 31
    ws.freeze_panes = 'A2'
    ws.auto_filter.ref = ws.dimensions
    return ws


def solution_name(case):
    if case.objective == 'device':
        name, unit = {'power': ('发射功率', 'dBm'), 'eirp': ('EIRP', 'dBm'),
                      'diameter_m': ('反射面口径', 'm'), 'element_count': ('阵元数', '个')}[case.device_field]
        return f'{case.ends[case.device_end].name}{name}', unit
    if case.objective == 'distance':
        return ('最大斜距' if case.environment.distance_mode == 'slant' else '最大地表距离'), 'km'
    if case.objective == 'rate':
        return '可用速率', 'Mbps'
    return ('A→B 余量' if len(case.directions) == 1 else '较差侧余量'), 'dB'


def budget_value(budget, key):
    number = budget.get(key)
    if key == 'bandwidth_hz' and number is not None:
        return number / 1e6
    if key == 'guide_detectable' and number is not None:
        return '是' if number else '否'
    return number


def _provenance(case, result):
    labels = {**FIELD_LABELS, **RF_LABELS}
    directions = ('A→B', 'B→A')

    def item_row(scope, label, item):
        units = {'text': '', 'deg': '°', '-': '', 'g/m3': 'g/m³'}
        return (scope, label, '单值', item.value, units.get(item.unit, item.unit), item.source,
                STATUS_LABELS[item.status], item.uncertainty, None, None, None, edit_label(item.manual_override))

    for i, end in enumerate(case.ends):
        for group, selection in end.device_sources.items():
            manual = selection['manual']
            label = {'antenna':'天线设备', 'tx':'发射设备', 'rx':'接收设备'}[group]
            yield (end.name, label, '设备库', selection['name'], '',
                   f"设备库 · {selection['name']} · 第 {manual['page']} 页 · {manual['filename']}",
                   '推导', None, selection['filename'], selection['sha256'], None)
        tx = i < len(case.directions)
        rx = (1-i) < len(case.directions)
        unknown = case.device_field if case.objective == 'device' and i == case.device_end else ''
        excluded = {'eirp', 'backoff'} if not tx else set()
        if not rx or end.receive_mode != 'noise':
            excluded.update(('feed_temperature', 'antenna_noise'))
        if not rx or end.receive_mode != 'gt':
            excluded.add('gt')
        excluded.add(unknown)
        for key, item in end.values.items():
            if key in labels and key not in excluded and key not in ANTENNA_FIELDS and key not in end.rf:
                yield item_row(end.name, labels[key], item)
        if not end.antenna_gain_points and value(end.values, 'reference_gain') is None:
            for key in ANTENNA_BY_KIND[end.antenna.kind]:
                item = configured_antenna_input(end, key)
                if key not in excluded and item is not None:
                    yield item_row(end.name, labels[key], item)
        for key, item in end.rf.items():
            if (key == 'eirp' and (not tx or end.power_mode != 'eirp') or
                key == 'gt' and (not rx or end.receive_mode != 'gt') or key in {'power', 'tx_feed_loss'} and (not tx or end.power_mode == 'eirp' or unknown == 'eirp') or
                key == 'power' and (unknown == 'power' or end.rate_profiles and end.use_tx_profile) or
                key == 'nf' and (not rx or end.receive_mode != 'noise') or
                key == 'rx_feed_loss' and (not rx or end.receive_mode == 'gt')):
                continue
            if item.single is not None:
                yield item_row(end.name, labels[key], item.single)
            else:
                yield (end.name, labels[key], '曲线', None, item.unit, item.source, STATUS_LABELS[item.status],
                       item.uncertainty, item.filename, item.sha256, None)
        if end.antenna_gain_points:
            yield (end.name, '天线增益曲线', '曲线', None, 'dBi', '导入增益曲线', '推导', None,
                   end.gain_curve_filename, end.gain_curve_sha256, None)
        if end.rate_profiles and (tx and end.use_tx_profile or rx and end.receive_mode == 'threshold'):
            yield (end.name, '设备规格表', '规格表', end.rate_profile_name, '', '设备规格表', '推导', None,
                   end.rate_profile_filename, end.rate_profile_sha256, None)
    env = case.environment
    for key, item in env.inputs.items():
        if key in labels and not (key == 'distance_km' and (case.objective == 'distance' or env.use_coordinates)):
            yield item_row('距离与环境', labels[key], item)
    distance_mode = ('经纬度' if env.use_coordinates and case.objective != 'distance' else
                     '斜距' if env.distance_mode == 'slant' else '地表距离')
    yield ('距离与环境', '距离输入方式', '单值', distance_mode, '', '方案设置', '', None, None, None, None)
    for key, (label, _) in SETTING_FIELDS.items():
        yield item_row('距离与环境', label, setting_input(env, key))
    for i, req in enumerate(case.directions):
        excluded = set()
        if case.objective == 'rate':
            excluded.update(('rate_mbps', 'bandwidth_mhz'))
        if case.ends[1-i].receive_mode == 'threshold':
            excluded.update(('bandwidth_mhz', 'required_snr', 'modulation', 'modulation_template', 'modulation_level',
                             'bits_per_symbol', 'phy_efficiency', 'bandwidth_factor'))
        for key, item in req.values.items():
            if key in labels and key not in excluded:
                yield item_row(directions[i], labels[key], item)
    if case.objective != 'margin':
        label, unit = solution_name(case)
        for row in result.rows:
            if row['solution'] is None:
                continue
            if case.objective == 'rate':
                values = [(b['direction'], b['rate_mbps']) for b in row['budgets']]
            else:
                scope = case.ends[case.device_end].name if case.objective == 'device' else '距离与环境'
                values = [(scope, row['solution'])]
            for scope, number in values:
                yield (scope, label, '单值', number, unit, '反推结果', '推导', None, None, None, row['frequency_ghz'])


def typical_details(result):
    for (scope, key), item in sorted(result.typical_inputs.items()):
        label = RF_LABELS.get(key) or FIELD_LABELS.get(key, key)
        yield scope, label, item


def _source_rows(case, result):
    used = {(scope, label): item for scope, label, item in typical_details(result)}
    for row in _provenance(case, result):
        item = used.get(row[:2])
        counted = item is not None and item.value == row[3] and item.source == row[5]
        if counted:
            del used[row[:2]]
        yield (*row, *(None for _ in range(12 - len(row))), '是' if counted else None)
    # A rate trial can have its own traced parameters in addition to its direction's inputs.
    for (scope, label), item in used.items():
        yield (scope, label, '单值', item.value, item.unit, item.source, STATUS_LABELS[item.status],
               item.uncertainty, None, None, None, edit_label(item.manual_override), '是')


SCAN_AXES = ('distance_km', 'height_b_m', 'diameter_a_m', 'diameter_b_m', 'pointing_a_deg', 'pointing_b_deg')
VALLEY_COLUMNS = (*SCAN_AXES, 'f_min_ghz', 'minimum_loss_db', 'minimum_index', 'f_left_ghz', 'f_right_ghz',
                  'width_ghz', 'edge_clipped', 'no_interior_valley')


def export_excel(case, result, path, scan=None):
    case = prepare_case_inputs(case)
    path = Path(path)
    book = Workbook()
    book.remove(book.active)
    solution, unit = solution_name(case)
    dual = len(case.directions) == 2
    measures = [(f'{solution} ({unit})', 'solution'), ('较差方向' if dual else '方向', 'weaker_direction')]
    if case.objective != 'margin':
        measures.append(('较差侧余量 (dB)' if dual else '余量 (dB)', 'weaker_margin_db'))
    summary = [(r['frequency_ghz'], *(r[key] for _, key in measures), r.get('residual_db'),
                r.get('distance_tolerance_km'), r['minimum_clearance_m'], '是' if r is result.best else '',
                r.get('reason'), notes(r, len(result.rows)>1)) for r in result.rows]
    _table(book, '频率汇总', ('频率 (GHz)', *(title for title, _ in measures), '余量残差 (dB)',
                            '求根容差 (km)', '最低架设高度 (m)', '最佳频点', '说明', '备注'), summary)
    pressure = value(case.environment.inputs, 'total_pressure')
    _table(book, '逐项预算', ('频率 (GHz)', '方向', '路径长度（斜距）(m)', '速率 (Mbps)', '调制方式', '功率参考面',
                            '参考总气压 (hPa)', *(label for _, label in BUDGET_FIELDS), '地表距离 (m)', '最低架设高度 (m)'),
           ((r['frequency_ghz'], b['direction'], b.get('distance_m'), b['rate_mbps'], b['modulation'],
             {'total':'总功率', 'per_element':'单阵元', 'eirp':'直接 EIRP'}[b['power_mode']], pressure,
             *(budget_value(b, key) for key, _ in BUDGET_FIELDS), b.get('surface_distance_m'), r['minimum_clearance_m'])
            for r in result.rows for b in r['budgets']))
    scopes = {'environment': '距离与环境', **{f'end{i}': end.name for i, end in enumerate(case.ends)},
              'direction0': 'A→B', 'direction1': 'B→A'}
    labels = {**FIELD_LABELS, **RF_LABELS}
    missing = sorted({entry for row in result.rows for entry in row['missing']})
    _table(book, '待填输入', ('位置', '字段', '原因'),
           ((scopes.get(scope, '链路要求'), labels.get(field, '链路参数'), reason) for scope, field, reason in missing))
    _table(book, '参数来源', ('位置', '字段', '类型', '值', '单位', '来源', '状态', '不确定度',
                            '文件', 'SHA-256', '频率 (GHz)', '填写方式', '计入典型值'), _source_rows(case, result))
    _table(book, '求解目标', ('项目', '设置'), [('求解量', f'{solution} ({unit})'), ('目标余量 (dB)', case.target_margin_db)])
    _table(book, '曲线点来源', ('端点','字段','频率 (GHz)','数值','点来源','PDF 文件','PDF SHA256','页码','图表号','数值类型','读数误差 (dB)'),
           ((end.name, RF_LABELS[key], p.frequency_ghz, p.value,
             {'spec_table':'规格表', 'plot_digitized':'图形数字化', None:'用户曲线'}[getattr(p, 'point_source', None)],
             *(getattr(p, name, None) for name in ('pdf_filename','pdf_sha256','page','figure_or_table','value_type','reading_error_db')))
            for end in case.ends for key, item in end.rf.items() for p in item.points))
    _table(book, '天气场景', ('类型','强度','层底海拔 (m)','层顶海拔 (m)'),
           (('雨 (mm/h)', case.environment.rain.intensity, case.environment.rain.bottom_m, case.environment.rain.top_m),
            ('雾 (g/m³)', case.environment.fog.intensity, case.environment.fog.bottom_m, case.environment.fog.top_m)))
    if case.environment.reference_comparison:
        try:
            altitude, latitude, reading, source = comparison_at_site(case)
            level, description = comparison_freezing_level(case.environment, latitude)
            row = (REFERENCE_NAMES[case.environment.reference_comparison], altitude, latitude, *reading, source,
                   level, description if level is None else None)
        except ValueError as error:
            row = (REFERENCE_NAMES[case.environment.reference_comparison], None, None, None, None, None, str(error))
        _table(book, '标准大气对照', ('大气', '参考海拔 (m)', '站点纬度 (°)', '温度 (K)',
                                '总气压 (hPa)', '水汽密度 (g/m³)', '依据', '地表以上 0 °C 层海拔 (m)', '备注'), [row])
    assumptions = [('频率排序', result.criterion), ('气体吸收', 'P.676-13 逐谱线吸收'), ('降水和云雾', 'P.838-3 与 P.840-9。200 GHz 以上雨雾为工程外推。'),
                   ('背景亮温', '沿接收视线积分气体、雨雾吸收和热辐射。边界为 100 km 大气顶与 2.73 K 宇宙背景或地表亮温。'),
                   ('传播路径', '分层球面射线。触及地表和余隙下界时限制最大距离。最低架设高度按 4/3 等效地球及 60% 第一菲涅耳区估算。'),
                   ('接收参考面', '接收机输入功率 = 天线口面功率 − 接收馈线损耗。信噪比和余量在接收机输入处计算。'),
                   ('规格表门限', '余量为接收机输入功率减门限。'),
                   ('直接 G/T', '以天线口面为参考，接收馈线损耗在信号与噪声之比中抵消。'),
                   ('G/T 与 C/N0', 'G/T 为接收增益与系统噪声温度之比。C/N0 为载波功率与噪声功率谱密度之比。'),
                   ('导引检测', '导引检测比较天线口面功率与导引门限，单独显示。'),
                   ('器件曲线', '频率范围内按 dB 插值。范围外记待填。数值类型用于溯源。')]
    if case.environment.atmosphere_model == 'p835_7':
        assumptions.append(('大气剖面', 'ITU-R P.835-7 · ' + REFERENCE_NAMES[case.environment.reference_comparison]))
        if has_station_observations(case.environment):
            assumptions.append(('站点订正', '工程近似。温度加上站点温差，气压和水汽密度分别乘以站点观测值与标准值之比。'))
    if notice := rain_notice(case.environment):
        assumptions.append(('液态降水', notice))
    if scan is not None:
        assumptions.extend([('扫描排序', '传播—天线等效损耗最小' if scan.is_equivalent_loss else '沿用频率排序'),
                            ('扫描表范围', f'摘要 {min(len(scan.rows), 2000)}/{len(scan.rows)} 行，'
                             f'低谷 {min(len(scan.valleys), 2000)}/{len(scan.valleys)} 行。')])
    ws = _table(book, '计算假设', ('条目','说明'), assumptions)
    ws.column_dimensions['B'].width = 100
    for i in range(2, ws.max_row+1):
        ws.cell(i, 2).alignment = Alignment(wrap_text=True, vertical='center')
        ws.row_dimensions[i].height = 30
    if scan is not None:
        solution_label = '等效损耗 (dB)' if scan.is_equivalent_loss else f'{solution} ({unit})'
        columns = {**SCAN_COLUMN_LABELS, **scan.axis_labels, 'solution': solution_label}
        extra_keys = tuple(k for k in scan.axis_labels if k not in SCAN_AXES)
        for title, rows, keys in (('扫描摘要', scan.rows, (*SCAN_AXES, 'frequency_ghz', 'solution')),
                                  ('低谷', scan.valleys, VALLEY_COLUMNS)):
            sheet = _table(book, title, (columns[k] for k in (*keys, *extra_keys)),
                           ([r.get(k) for k in (*keys, *extra_keys)] for r in rows[:2000]))
            if title == '低谷' and not rows:
                sheet.append(['无内部低谷'])
    with NamedTemporaryFile(dir=path.parent, suffix='.xlsx', delete=False) as file:
        tmp = Path(file.name)
    try:
        book.save(tmp)
        os.replace(tmp, path)
    finally:
        book.close()
        tmp.unlink(missing_ok=True)
    return path


def _csv(path, rows, keys, labels):
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(labels[key] for key in keys)
        writer.writerows([row.get(key) for key in keys] for row in rows)


def write_bundle_manifest(directory, bundle_name, points):
    directory = Path(directory)
    manifest = directory / 'manifest.json'
    files = []
    for path in sorted(directory.rglob('*')):
        if not path.is_file() or path == manifest:
            continue
        with path.open('rb') as file:
            digest = file_digest(file, 'sha256').hexdigest()
        files.append({'path':path.relative_to(directory).as_posix(), 'bytes':path.stat().st_size, 'sha256':digest})
    manifest.write_text(json.dumps({'bundle_name':bundle_name, 'created_at_local':datetime.now().astimezone().isoformat(),
                                    'points':points, 'file_count_excluding_manifest':len(files), 'files':files},
                                   ensure_ascii=False, indent=2), encoding='utf-8')


def export_scan_bundle(case, result, scan, spec, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('结果包目录已存在。')
    with TemporaryDirectory(prefix='.scan-', dir=destination.parent) as tmp:
        staging = Path(tmp)/'package'
        staging.mkdir()
        export_excel(case, result, staging/'链路预算.xlsx', scan)
        solution, unit = solution_name(case)
        label = '等效损耗 (dB)' if scan.is_equivalent_loss else f'{solution} ({unit})'
        labels = {**SCAN_COLUMN_LABELS, **scan.axis_labels, 'solution': label}
        extra_keys = tuple(k for k in scan.axis_labels if k not in SCAN_AXES)
        _csv(staging/'optima.csv', scan.rows, (*SCAN_AXES, 'frequency_ghz', 'solution', *extra_keys), labels)
        _csv(staging/'valleys.csv', scan.valleys, (*VALLEY_COLUMNS, *extra_keys), labels)
        _csv(staging/'preview.csv', scan.preview, ('frequency_ghz', 'solution'), labels)
        save_case(staging/'case.json', case, spec)
        write_bundle_manifest(staging, destination.name, scan.points)
        if destination.exists():
            raise FileExistsError('结果包目录已存在。')
        staging.rename(destination)
    return destination
