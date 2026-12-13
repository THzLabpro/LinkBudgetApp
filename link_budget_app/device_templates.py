from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from .device_profiles import PROFILE_COLUMNS, eh_8010fx_profile, device_profile_rows


def export_user_curve_template(path: Path) -> Path:
    book = Workbook()
    book.active.title = '曲线'
    book.active.append(['频率 (GHz)', '数值'])
    book.active.column_dimensions['A'].width = 19
    book.active.column_dimensions['B'].width = 19
    path = Path(path).with_suffix('.xlsx')
    book.save(path)
    return path


def export_traced_curve_template(path: Path, key: str) -> Path:
    from .airground import POINT_COLUMNS, RF_FIELDS
    unit = RF_FIELDS[key]
    header = 'feed_loss_db' if 'feed' in key else 'value_dBm' if unit == 'dBm' else 'value_dB'
    book = Workbook()
    sheet = book.active
    sheet.title = '数据'
    sheet.append(['frequency_GHz', header, *POINT_COLUMNS])
    sheet.freeze_panes = 'A2'
    notes = book.create_sheet('说明')
    for row in [('点来源', 'spec_table 或 plot_digitized'), ('频率', 'GHz，每个频率一个数值'),
                ('数值', unit), ('原始证据', 'PDF 文件名、SHA256、页码、图表号'),
                ('读数误差', 'dB'), ('数值类型', 'typ / min / max 等'), ('外推', '曲线范围外记为缺项')]:
        notes.append(row)
    notes.column_dimensions['A'].width = 20
    notes.column_dimensions['B'].width = 45
    path = Path(path).with_suffix('.xlsx')
    book.save(path)
    return path


def export_rate_profile_template(path: Path) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        path = path.with_suffix(".xlsx")
    path.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    ws = wb.active
    ws.title = "设备速率参数"
    ws.append(PROFILE_COLUMNS)
    for row in device_profile_rows(eh_8010fx_profile()):
        ws.append([row.get(col, "") for col in PROFILE_COLUMNS])

    header_fill = PatternFill("solid", fgColor="D9EAF7")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center")
    widths = {
        "A": 18,
        "B": 18,
        "C": 18,
        "D": 14,
        "E": 16,
        "F": 24,
        "G": 16,
        "H": 16,
        "I": 16,
        "J": 52,
    }
    for col, width in widths.items():
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "A2"

    note = wb.create_sheet("说明")
    note.append(["字段", "含义"])
    notes = {
        "device_name": "设备名称。同一张表只放一个设备。",
        "channel_bw_GHz": "信道带宽，单位 GHz。",
        "occupied_bw_GHz": "占用带宽，单位 GHz。",
        "modulation": "调制方式，例如 QAM128、QPSK。",
        "tx_power_dBm": "该速率下发射输出功率，单位 dBm。",
        "receiver_threshold_dBm": "该速率下接收门限，单位 dBm。按厂家BER门限填写。",
        "capacity_Gbps": "通信速率，单位 Gbps。",
        "freq_min_GHz": "适用最低频率，单位 GHz。",
        "freq_max_GHz": "适用最高频率，单位 GHz。",
        "notes": "备注，可选。",
    }
    for col in PROFILE_COLUMNS:
        note.append([col, notes.get(col, "")])
    note.append(["导入规则", "保留字段名；数值列必须可转为数字；一个文件只包含一个 device_name。旧版 Mbps/MHz 字段仍可导入。"])
    for cell in note[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
    note.column_dimensions["A"].width = 28
    note.column_dimensions["B"].width = 76
    for row in note.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    wb.save(path)
    return path
