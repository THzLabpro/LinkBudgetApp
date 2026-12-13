from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Literal

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from .airground import trace
from .device_profiles import DeviceProfile, RateProfile, frequency_bands, read_rate_row
from .models import ModulationProfile, default_modulation_profiles
from .library_store import distinct_templates, initialize_library, write_json


TemplateKind = Literal["snr_backoff", "receiver_threshold"]

BASIS_LABELS: dict[TemplateKind, str] = {
    "snr_backoff": "所需SNR + P1dB回退",
    "receiver_threshold": "厂家接收门限",
}


SNR_COLUMNS = [
    "template_name",
    "calculation_basis",
    "modulation",
    "bits_per_symbol",
    "required_snr_dB",
    "p1db_backoff_dB",
    "notes",
    "phy_efficiency",
    "bandwidth_factor",
    "level",
]

RECEIVER_COLUMNS = [
    "template_name",
    "calculation_basis",
    "channel_bw_GHz",
    "occupied_bw_GHz",
    "modulation",
    "tx_power_dBm",
    "receiver_threshold_dBm",
    "capacity_Gbps",
    "freq_min_GHz",
    "freq_max_GHz",
    "notes",
    "bands_ghz",
]

G_UNIT_SCALE = 1000.0


@dataclass
class LinkTemplate:
    name: str
    kind: TemplateKind
    modulation_profiles: list[ModulationProfile] = field(default_factory=list)
    device_profile: DeviceProfile | None = None
    notes: str = ""

    @property
    def basis_label(self) -> str:
        return BASIS_LABELS[self.kind]

    def profile_count(self) -> int:
        if self.kind == "receiver_threshold" and self.device_profile is not None:
            return len(self.device_profile.profiles)
        return len(self.modulation_profiles)


def accepts_modulation_default(item):
    if item is None:
        return True
    if item.status == 'field_measured' or item.manual_override is True:
        return False
    if item.manual_override is False:
        return True
    # Old saved plans identified their automatic modulation values by source alone.
    return item.source == '调制模板' or (item.value is None and item.source == '待填写')


def apply_modulation_values(original, profile, template_name, level, source):
    values = dict(original)
    for key, text in (('modulation_template', template_name), ('modulation_level', level),
                      ('modulation', profile.modulation), ('modulation_notes', profile.notes or None)):
        values[key] = trace(text, 'text', source, 'derived', manual_override=False)
    fields = (('bits_per_symbol', profile.bits_per_symbol, ''), ('required_snr', profile.required_snr_db, 'dB'),
              ('phy_efficiency', profile.phy_efficiency, ''), ('bandwidth_factor', profile.bandwidth_factor, ''))
    for key, number, unit in fields:
        old = values.get(key)
        if not accepts_modulation_default(old):
            continue
        if number is not None:
            values[key] = trace(number, unit, source, 'typical', manual_override=False)
        elif old is not None and (old.source == '调制模板' or old.source.startswith('调制模板 · ')):
            values[key] = trace(None, unit, source, 'vendor_pending', manual_override=False)
    return values


def link_templates_path() -> Path:
    return initialize_library() / "link_templates.json"


def load_saved_link_templates(path: Path | None = None) -> list[LinkTemplate]:
    if path is None:
        return distinct_templates(link_templates_path(), load_saved_link_templates)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return []
    templates = []
    for raw in data.get("templates", []):
        try:
            templates.append(_merge_default_modulations(_template_from_dict(raw)))
        except Exception:
            continue
    return templates


def save_link_template(template: LinkTemplate, path: Path | None = None) -> Path:
    path = path or link_templates_path()
    existing = [item for item in load_saved_link_templates(path) if item.name != template.name]
    existing.insert(0, template)
    payload = {"schema_version": 1, "templates": [_template_to_dict(item) for item in existing[:100]]}
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_json(path, payload)


def load_link_template(path: Path) -> LinkTemplate:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"} else pd.read_csv(path)
    if df.empty:
        raise ValueError("模板没有可用参数。")
    columns = {str(col).strip().lower(): col for col in df.columns}

    def has(name: str) -> bool:
        return name.lower() in columns

    has_receiver_rate = has("capacity_Gbps") or has("capacity_Mbps")
    if has("receiver_threshold_dBm") and has_receiver_rate and has("tx_power_dBm"):
        return _receiver_template_from_frame(df, columns, path.stem)
    if has("required_snr_dB") and has("p1db_backoff_dB"):
        return _snr_template_from_frame(df, columns, path.stem)
    raise ValueError("模板列不完整：需要厂家接收门限列，或所需SNR/P1dB回退列。")


def export_link_template(path: Path, template: LinkTemplate) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        path = path.with_suffix(".xlsx")
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "模板参数"
    if template.kind == "receiver_threshold":
        ws.append(RECEIVER_COLUMNS)
        if template.device_profile is None:
            raise ValueError("厂家接收门限模板缺少设备速率参数。")
        for profile in template.device_profile.profiles:
            ws.append([
                template.name,
                template.basis_label,
                profile.channel_bw_mhz / G_UNIT_SCALE,
                profile.occupied_bw_mhz / G_UNIT_SCALE,
                profile.modulation,
                profile.tx_power_dbm,
                profile.receiver_threshold_dbm,
                profile.capacity_mbps / G_UNIT_SCALE,
                profile.freq_min_ghz,
                profile.freq_max_ghz,
                profile.notes,
                json.dumps(profile.bands_ghz),
            ])
    else:
        ws.append(SNR_COLUMNS)
        for profile in template.modulation_profiles:
            ws.append([
                template.name,
                template.basis_label,
                profile.modulation,
                profile.bits_per_symbol,
                profile.required_snr_db,
                profile.p1db_backoff_db,
                profile.notes,
                profile.phy_efficiency,
                profile.bandwidth_factor,
                profile.level,
            ])

    _style_sheet(ws)
    note = wb.create_sheet("说明")
    note.append(["字段", "含义"])
    if template.kind == "receiver_threshold":
        notes = {
            "template_name": "模板名称。",
            "calculation_basis": "计算依据。厂家接收门限表示使用 Pout 和 Receiver Threshold 直接算链路裕量。",
            "channel_bw_GHz": "信道带宽，单位 GHz。",
            "occupied_bw_GHz": "占用带宽，单位 GHz。",
            "modulation": "调制方式。",
            "tx_power_dBm": "该速率下厂家标称发射输出功率，单位 dBm。",
            "receiver_threshold_dBm": "该速率下厂家接收门限，单位 dBm。",
            "capacity_Gbps": "该行对应通信速率，单位 Gbps。",
            "freq_min_GHz": "适用最低频率，单位 GHz。",
            "freq_max_GHz": "适用最高频率，单位 GHz。",
            "notes": "备注，可选。",
        }
        fields = RECEIVER_COLUMNS
    else:
        notes = {
            "template_name": "模板名称。",
            "calculation_basis": "计算依据。所需SNR + P1dB回退表示按热噪声、NF、SNR 和功放回退估算。",
            "modulation": "调制方式。",
            "bits_per_symbol": "每符号比特数。",
            "required_snr_dB": "解调所需 SNR，单位 dB。",
            "p1db_backoff_dB": "P1dB 回退，单位 dB。",
            "phy_efficiency": "物理层效率，可留空。",
            "bandwidth_factor": "带宽系数，可留空。",
            "level": "档位名称。留空时使用调制名称。",
            "notes": "备注，可选。",
        }
        fields = SNR_COLUMNS
    for field_name in fields:
        note.append([field_name, notes.get(field_name, "")])
    _style_sheet(note)
    wb.save(path)
    return path


def _merge_default_modulations(template: LinkTemplate) -> LinkTemplate:
    if template.name != "自研基带-默认" or template.kind != "snr_backoff":
        return template
    existing = {profile.modulation.upper() for profile in template.modulation_profiles}
    merged = list(template.modulation_profiles)
    for profile in default_modulation_profiles():
        if profile.modulation.upper() not in existing:
            merged.append(profile)
            existing.add(profile.modulation.upper())
    return LinkTemplate(
        name=template.name,
        kind=template.kind,
        modulation_profiles=merged,
        device_profile=template.device_profile,
        notes=template.notes,
    )


def _receiver_template_from_frame(df: pd.DataFrame, columns: dict[str, str], fallback_name: str) -> LinkTemplate:
    def col(*names: str) -> str:
        for name in names:
            key = name.lower()
            if key in columns:
                return columns[key]
        raise ValueError(f"模板缺少列：{names[0]}")

    def mhz_value(raw: pd.Series, ghz_name: str, mhz_name: str) -> float:
        if ghz_name.lower() in columns:
            return float(raw[col(ghz_name)]) * G_UNIT_SCALE
        return float(raw[col(mhz_name)])

    def mbps_value(raw: pd.Series, gbps_name: str, mbps_name: str) -> float:
        if gbps_name.lower() in columns:
            return float(raw[col(gbps_name)]) * G_UNIT_SCALE
        return float(raw[col(mbps_name)])

    name = _first_text(df, columns, "template_name") or _first_text(df, columns, "device_name") or fallback_name
    profiles: list[RateProfile] = []
    for idx, raw in df.iterrows():
        try:
            profile = RateProfile(
                channel_bw_mhz=mhz_value(raw, "channel_bw_GHz", "channel_bw_MHz"),
                occupied_bw_mhz=mhz_value(raw, "occupied_bw_GHz", "occupied_bw_MHz"),
                modulation=str(raw[col("modulation")]).strip(),
                tx_power_dbm=float(raw[col("tx_power_dBm")]),
                receiver_threshold_dbm=float(raw[col("receiver_threshold_dBm")]),
                capacity_mbps=mbps_value(raw, "capacity_Gbps", "capacity_Mbps"),
                freq_min_ghz=float(raw[col("freq_min_GHz")]),
                freq_max_ghz=float(raw[col("freq_max_GHz")]),
                notes=_row_text(raw, columns, "notes"),
                bands_ghz=frequency_bands(_row_text(raw, columns, 'bands_ghz') or '[]'),
            )
        except Exception as exc:
            raise ValueError(f"模板第 {idx + 2} 行有无法识别的数值。") from exc
        _validate_receiver_profile(profile, idx + 2)
        profiles.append(profile)
    if not profiles:
        raise ValueError("模板没有可用速率参数。")
    profiles.sort(key=lambda item: (item.capacity_mbps, item.channel_bw_mhz), reverse=True)
    device = DeviceProfile(name=name, profiles=profiles, notes=f"Imported from {fallback_name}")
    return LinkTemplate(name=name, kind="receiver_threshold", device_profile=device, notes=device.notes)


def _snr_template_from_frame(df: pd.DataFrame, columns: dict[str, str], fallback_name: str) -> LinkTemplate:
    def col(*names: str) -> str:
        for name in names:
            key = name.lower()
            if key in columns:
                return columns[key]
        raise ValueError(f"模板缺少列：{names[0]}")

    name = _first_text(df, columns, "template_name") or fallback_name
    profiles: list[ModulationProfile] = []
    for idx, raw in df.iterrows():
        modulation = _row_text(raw, columns, "modulation")
        if not modulation:
            raise ValueError(f"模板第 {idx + 2} 行缺少调制名称。")
        try:
            bits = float(raw[col("bits_per_symbol", "modulation_bits_per_symbol")])
            if not bits.is_integer():
                raise ValueError("每符号比特数须为整数。")
            profile = ModulationProfile(
                modulation=modulation,
                bits_per_symbol=int(bits),
                required_snr_db=float(raw[col("required_snr_dB", "required_SNR_dB")]),
                p1db_backoff_db=float(raw[col("p1db_backoff_dB")]),
                phy_efficiency=_optional_number(raw, columns, 'phy_efficiency'),
                bandwidth_factor=_optional_number(raw, columns, 'bandwidth_factor'),
                level=_row_text(raw, columns, 'level'),
                notes=_row_text(raw, columns, "notes"),
            )
        except Exception as exc:
            raise ValueError(f"模板第 {idx + 2} 行有无法识别的数值。") from exc
        _validate_snr_profile(profile, idx + 2)
        profiles.append(profile)
    if not profiles:
        raise ValueError("模板没有可用调制参数。")
    return LinkTemplate(name=name, kind="snr_backoff", modulation_profiles=profiles)


def _first_text(df: pd.DataFrame, columns: dict[str, str], column_name: str) -> str:
    col = columns.get(column_name.lower())
    if col is None:
        return ""
    values = [str(value).strip() for value in df[col].dropna().tolist() if str(value).strip()]
    return values[0] if values else ""


def _row_text(raw, columns: dict[str, str], column_name: str) -> str:
    col = columns.get(column_name.lower())
    if col is None or pd.isna(raw[col]):
        return ""
    return str(raw[col]).strip()


def _optional_number(row, columns, key):
    text = _row_text(row, columns, key)
    return float(text) if text else None


def _validate_receiver_profile(profile: RateProfile, row_number: int) -> None:
    if not profile.modulation:
        raise ValueError(f"模板第 {row_number} 行 modulation 不能为空。")
    if profile.channel_bw_mhz <= 0 or profile.occupied_bw_mhz <= 0:
        raise ValueError(f"模板第 {row_number} 行带宽必须大于 0。")
    if profile.capacity_mbps <= 0:
        raise ValueError(f"模板第 {row_number} 行速率必须大于 0。")
    if profile.freq_min_ghz <= 0 or profile.freq_max_ghz <= 0:
        raise ValueError(f"模板第 {row_number} 行频率范围必须大于 0。")
    if profile.freq_min_ghz > profile.freq_max_ghz:
        raise ValueError(f"模板第 {row_number} 行 freq_min_GHz 不能大于 freq_max_GHz。")


def _validate_snr_profile(profile: ModulationProfile, row_number: int) -> None:
    if not profile.modulation:
        raise ValueError(f"模板第 {row_number} 行 modulation 不能为空。")
    if not isinstance(profile.level, str):
        raise ValueError(f"模板第 {row_number} 行档位名称须为文字。")
    if not all(isfinite(v) for v in (profile.required_snr_db, profile.p1db_backoff_db)):
        raise ValueError(f"模板第 {row_number} 行 SNR 和功率回退须是有限数值。")
    if type(profile.bits_per_symbol) is not int or profile.bits_per_symbol <= 0:
        raise ValueError(f"模板第 {row_number} 行 bits_per_symbol 必须大于 0。")
    for label, value, maximum in (('物理层效率', profile.phy_efficiency, 1.), ('带宽系数', profile.bandwidth_factor, 2.)):
        if value is not None and not 0 < value <= maximum:
            raise ValueError(f'模板第 {row_number} 行{label}须大于 0 且不超过 {maximum:g}。')
    if profile.p1db_backoff_db < 0:
        raise ValueError(f"模板第 {row_number} 行 p1db_backoff_dB 不能小于 0。")


def _template_to_dict(template: LinkTemplate) -> dict:
    data = {
        "name": template.name,
        "kind": template.kind,
        "notes": template.notes,
        "modulation_profiles": [profile.__dict__ for profile in template.modulation_profiles],
        "device_profile": None,
    }
    if template.device_profile is not None:
        data["device_profile"] = {
            "name": template.device_profile.name,
            "notes": template.device_profile.notes,
            "profiles": [profile.__dict__ for profile in template.device_profile.profiles],
        }
    return data


def _template_from_dict(data: dict) -> LinkTemplate:
    kind = data.get("kind")
    if kind not in {"snr_backoff", "receiver_threshold"}:
        raise ValueError("未知计算依据。")
    modulation_profiles = [ModulationProfile(**item) for item in data.get("modulation_profiles", [])]
    for index, profile in enumerate(modulation_profiles, 1):
        _validate_snr_profile(profile, index)
    device = None
    raw_device = data.get("device_profile")
    if raw_device:
        device = DeviceProfile(
            name=raw_device.get("name") or data.get("name", ""),
            notes=raw_device.get("notes", ""),
            profiles=[read_rate_row(item, raw_device.get("name")) for item in raw_device.get("profiles", [])],
        )
    return LinkTemplate(
        name=str(data.get("name") or ""),
        kind=kind,
        modulation_profiles=modulation_profiles,
        device_profile=device,
        notes=str(data.get("notes") or ""),
    )


def _style_sheet(ws) -> None:
    header_fill = PatternFill("solid", fgColor="D9EAF7")
    header_font = Font(name="Microsoft YaHei", bold=True)
    normal_font = Font(name="Microsoft YaHei")
    for cell in ws[1]:
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = normal_font
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            if isinstance(cell.value, float):
                cell.number_format = "0.00"
    for col in ws.columns:
        letter = col[0].column_letter
        width = max(len(str(cell.value)) if cell.value is not None else 0 for cell in col)
        ws.column_dimensions[letter].width = min(max(width + 2, 12), 42)
    ws.freeze_panes = "A2"
