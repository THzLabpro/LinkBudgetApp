"""Portable library and idempotent import of legacy AppData template files."""
import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile


FAMILIES = ('weather_templates.json', 'link_templates.json')


def library_dir():
    explicit = os.environ.get('LINK_BUDGET_LIBRARY_DIR')
    if explicit:
        return Path(explicit)
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).parent / '设备库'
    if os.environ.get('LINK_BUDGET_CONFIG_DIR'):
        return Path(os.environ['LINK_BUDGET_CONFIG_DIR']) / '设备库'
    return Path(__file__).resolve().parents[1] / '设备库'


def legacy_dir():
    return Path(os.environ.get('LINK_BUDGET_CONFIG_DIR') or
                Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData/Local') / 'LinkBudgetApp')


def write_bytes(path, data, *, existing_ok=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        tmp = Path(output.name)
    try:
        tmp.write_bytes(data)
        if existing_ok:
            os.replace(tmp, path)
        elif os.name == 'nt':
            os.rename(tmp, path)  # Windows refuses an existing destination.
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, data):
    write_bytes(path, (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode())
    return path


def install_copy(root, name, data, origin):
    digest = hashlib.sha256(data).hexdigest()
    receipt = root / '.迁移记录' / f'{origin}_{Path(name).stem}_{digest}.json'
    if receipt.is_file():
        return
    primary = root / name
    candidate = primary
    serial = 1
    while True:
        try:
            write_bytes(candidate, data, existing_ok=False)
            break
        except FileExistsError:
            if candidate.read_bytes() == data:
                break
            suffix = f'{origin}-{digest[:10]}' + (f'-{serial}' if serial > 1 else '')
            candidate = primary.with_name(f'{primary.stem}.{suffix}{primary.suffix}')
            serial += 1
    write_json(receipt, {'来源': origin, '原文件': name, 'SHA256': digest, '迁入文件': candidate.name})


def initialize_library(root=None, old=None):
    root = Path(root) if root else library_dir()
    old = Path(old) if old else legacy_dir()
    root.mkdir(parents=True, exist_ok=True)
    from .calculations import resource_path
    for name in ('EH-8010FX.json', '录入说明.md'):
        source = resource_path('devices/' + name)
        if source.is_file() and source.resolve() != (root / name).resolve():
            install_copy(root, name, source.read_bytes(), '内置')
    for name in FAMILIES:
        source = old / name
        if source.is_file() and source.resolve() != (root / name).resolve():
            install_copy(root, name, source.read_bytes(), '旧版')
    return root


def template_files(path):
    yield path
    yield from sorted(path.parent.glob(path.stem + '.旧版-*' + path.suffix))


def distinct_templates(path, load):
    """Keep equal-name templates selectable, including alternate AppData files."""
    entries = {}
    for source in template_files(path):
        if not source.is_file():
            continue
        for item in load(source):
            name = item.name
            serial = 1
            while name in entries and entries[name] != replace(item, name=name):
                serial += 1
                name = f'{item.name}（旧版 {serial-1}）'
            entries[name] = replace(item, name=name)
    return list(entries.values())
