"""Command-line entry for the same versioned case used by the GUI."""
import argparse
from dataclasses import replace
import json
from math import isfinite
from pathlib import Path

from .link import Requirement, calculate
from .link_cases import eband_case, load_case, parse_axis, save_case, synthetic_case, thz_220ghz_case
from .link_export import export_excel, export_scan_bundle
from .link_scan import ScanSpec, scan_case


PRESETS = {'synthetic':synthetic_case, 'thz220':thz_220ghz_case, 'eband':eband_case}


def main(argv=None):
    parser = argparse.ArgumentParser(description='链路预算')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--check-device', type=Path, help='校验设备和适用频段')
    source.add_argument('--check-case', type=Path, help='校验方案输入和扫描轴')
    source.add_argument('--case', type=Path, help='方案 JSON')
    source.add_argument('--preset', choices=PRESETS, help='110 GHz 合成、220 GHz 地面或 E 波段示例')
    parser.add_argument('--objective', '--target', choices=('margin', 'device', 'rate', 'distance'), help='求解目标')
    parser.add_argument('--direction', choices=('single', 'dual'), help='单向或双向')
    parser.add_argument('--frequency', '--frequency-ghz', help='频率 (GHz)：单值、逗号列表或起:止:步长')
    parser.add_argument('--target-margin', '--target-margin-db', type=float, help='目标余量 (dB)')
    parser.add_argument('--unknown', '--device-field', choices=('power','eirp','diameter_m','element_count'), help='待求设备量')
    parser.add_argument('--device-end', choices=('A','B'), type=str.upper, help='待求设备端')
    parser.add_argument('--distance-limit', '--distance-limit-km', type=float, help='搜索距离上限 (km)')
    parser.add_argument('--excel', type=Path, help='导出 Excel')
    parser.add_argument('--save-case', type=Path, help='保存方案 JSON')
    parser.add_argument('--bundle', type=Path, help='导出扫描结果包')
    parser.add_argument('--default-grid', type=Path, help='导出独立默认水平网格结果包')
    args = parser.parse_args(argv)
    try:
        if args.check_device:
            from .device_library import load_device
            from .device_profiles import band_text
            device = load_device(args.check_device)
            print(f'{device.name} · {band_text(device.bands)} · {len(device.profiles)} 档')
            frequencies = parse_axis(args.frequency) if args.frequency is not None else ()
            unsupported = [f for f in frequencies if not any(lo <= f <= hi for lo,hi in device.bands) or
                           device.profiles and not any(row.supports_frequency(f) for row in device.profiles)]
            if unsupported:
                print('无适用档：' + '、'.join(f'{f:g} GHz' for f in unsupported))
                return 1
            return 0
        if args.check_case:
            from .link import required_inputs
            from .link_labels import FIELD_LABELS
            from .link_scan import validate_scan
            checked, scan = load_case(args.check_case, with_scan=True)
            if scan is not None:
                validate_scan(checked, scan)
            missing = required_inputs(checked)
            scopes = dict(end0='A 端', end1='B 端', direction0='A→B', direction1='B→A', environment='距离与环境', requirements='链路要求')
            for scope,key,reason in sorted(missing):
                print(f'{scopes.get(scope, scope)} · {FIELD_LABELS.get(key, key)}' + (f' · {reason}' if reason else ''))
            if not missing:
                print('方案校验通过')
            return 1 if missing else 0
        case, spec = load_case(args.case, with_scan=True) if args.case else (PRESETS[args.preset or 'synthetic'](), None)
        changes = {}
        for arg, field in (('objective','objective'), ('target_margin','target_margin_db'),
                           ('unknown','device_field'), ('distance_limit','distance_limit_km')):
            number = getattr(args, arg)
            if number is not None:
                if isinstance(number, float) and not isfinite(number):
                    raise ValueError(f'{"目标余量" if arg=="target_margin" else "搜索距离上限"}须填写有效数值。')
                changes[field] = number
        if args.device_end:
            changes['device_end'] = 'AB'.index(args.device_end)
        if args.direction == 'single':
            changes['directions'] = case.directions[:1]
        elif args.direction == 'dual' and len(case.directions) == 1:
            changes['directions'] = (*case.directions, Requirement())
        if args.frequency is not None:
            changes['frequencies_ghz'] = parse_axis(args.frequency)
        case = replace(case, **changes)
        if args.default_grid:
            from .frequency_optimization import run_frequency_optimization
            from .optimization_config import load_optimization_config
            from .optimization_exporters import export_optimization_bundle
            export_optimization_bundle(run_frequency_optimization(load_optimization_config()), base_dir=args.default_grid)
            if not any((args.excel, args.save_case, args.bundle)):
                return 0
        result = calculate(case)
        if args.save_case:
            save_case(args.save_case, case, spec)
        scan = None
        if args.bundle or (args.excel and spec is not None):
            spec = spec or ScanSpec(equivalent_loss=False)
            scan = scan_case(case, spec)
        if args.bundle:
            export_scan_bundle(case, result, scan, spec, args.bundle)
        if args.excel:
            export_excel(case, result, args.excel, scan)
        if not any((args.excel, args.save_case, args.bundle, args.default_grid)):
            print(json.dumps({'criterion':result.criterion, 'best':result.best, 'results':result.rows}, ensure_ascii=False))
    except FileNotFoundError:
        parser.exit(2, '找不到方案文件或导出目录。\n')
    except PermissionError:
        parser.exit(2, '无法读取文件或写入导出位置。\n')
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        message = str(error)
        if not any('\u4e00' <= c <= '\u9fff' for c in message):
            message = '请核对方案、参数和导出位置。'
        parser.exit(2, f'{message}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
