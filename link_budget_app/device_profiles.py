from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
import json
from pathlib import Path

import pandas as pd


PROFILE_COLUMNS = [
    "device_name",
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


E_BANDS = ((71., 76.), (81., 86.))


def frequency_bands(raw):
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError as exc:
            raise ValueError('频段须为 [[下限, 上限], …]，单位 GHz。') from exc
    result = []
    if not isinstance(raw, (list, tuple)):
        raise ValueError('频段须为区间列表。')
    for pair in raw:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                any(type(v) not in (float, int) or not isfinite(v) for v in pair) or not 0 < pair[0] <= pair[1]):
            raise ValueError('频段上下限须为正数，且下限不超过上限。')
        result.append(tuple(pair))
    return tuple(sorted(set(result)))


def band_text(bands):
    merged = []
    for low, high in sorted(set(bands)):
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return '、'.join(f'{lo:g}–{hi:g}' for lo, hi in merged) + ' GHz'


@dataclass(frozen=True)
class RateProfile:
    channel_bw_mhz: float
    occupied_bw_mhz: float
    modulation: str
    tx_power_dbm: float
    receiver_threshold_dbm: float
    capacity_mbps: float
    freq_min_ghz: float
    freq_max_ghz: float
    notes: str = ""

    bands_ghz: tuple = ()

    def __post_init__(self):
        bands = frequency_bands(self.bands_ghz) or frequency_bands([(self.freq_min_ghz, self.freq_max_ghz)])
        if any(lo < self.freq_min_ghz or hi > self.freq_max_ghz for lo, hi in bands):
            raise ValueError('档位频段超出频率上下限。')
        object.__setattr__(self, 'bands_ghz', bands)
        for number in (self.capacity_mbps, self.channel_bw_mhz, self.occupied_bw_mhz,
                       self.tx_power_dbm, self.receiver_threshold_dbm, self.freq_min_ghz, self.freq_max_ghz):
            if type(number) not in (int, float) or not isfinite(number):
                raise ValueError('规格档的带宽、速率、功率、频段和门限须为有限数值。')
        if min(self.capacity_mbps, self.channel_bw_mhz, self.occupied_bw_mhz) <= 0 or not self.modulation.strip():
            raise ValueError('规格档须填写调制，带宽和速率须大于零。')

    def supports_frequency(self, freq_ghz: float) -> bool:
        return any(lo <= freq_ghz <= hi for lo, hi in self.bands_ghz)


def read_rate_row(raw, name=''):
    item = RateProfile(**raw)
    if name == 'EH-8010FX' and not raw.get('bands_ghz') and item.bands_ghz == ((71., 86.),):
        return replace(item, bands_ghz=E_BANDS)
    return item


@dataclass(frozen=True)
class DeviceProfile:
    name: str
    profiles: list[RateProfile]
    notes: str = ""


def builtin_device_profiles() -> dict[str, DeviceProfile]:
    return {"EH-8010FX": eh_8010fx_profile()}


def eh_8010fx_profile() -> DeviceProfile:
    from .calculations import resource_path
    raw = json.loads(resource_path('devices/EH-8010FX.json').read_text(encoding='utf-8'))
    return DeviceProfile(raw['name'], [read_rate_row(item, raw['name']) for item in raw['profiles']],
                         'Ceragon E-Band Products for WISPs，第 8 页。各档位页码见备注。')


def load_device_profile(path: Path) -> DeviceProfile:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"} else pd.read_csv(path)
    return profile_from_frame(df, path.name)


def profile_from_frame(df, filename):
    columns = {str(col).strip(): col for col in df.columns}
    missing = [col for col in ("device_name", "modulation", "tx_power_dBm", "receiver_threshold_dBm", "freq_min_GHz", "freq_max_GHz") if col not in columns]
    if "channel_bw_GHz" not in columns and "channel_bw_MHz" not in columns:
        missing.append("channel_bw_GHz")
    if "occupied_bw_GHz" not in columns and "occupied_bw_MHz" not in columns:
        missing.append("occupied_bw_GHz")
    if "capacity_Gbps" not in columns and "capacity_Mbps" not in columns:
        missing.append("capacity_Gbps")
    if missing:
        raise ValueError(f"设备速率参数缺少列：{', '.join(missing)}")

    def mhz_value(raw: pd.Series, ghz_name: str, mhz_name: str) -> float:
        if ghz_name in columns:
            return float(raw[columns[ghz_name]]) * G_UNIT_SCALE
        return float(raw[columns[mhz_name]])

    def mbps_value(raw: pd.Series, gbps_name: str, mbps_name: str) -> float:
        if gbps_name in columns:
            return float(raw[columns[gbps_name]]) * G_UNIT_SCALE
        return float(raw[columns[mbps_name]])

    device_names = [
        str(value).strip()
        for value in df[columns["device_name"]].dropna().unique().tolist()
        if str(value).strip()
    ]
    if not device_names:
        raise ValueError("设备速率参数 device_name 不能为空。")
    if len(set(device_names)) > 1:
        raise ValueError("一个设备速率参数文件只能包含一个 device_name。")

    profiles: list[RateProfile] = []
    for idx, raw in df.iterrows():
        try:
            notes_col = columns.get("notes")
            profile = RateProfile(
                channel_bw_mhz=mhz_value(raw, "channel_bw_GHz", "channel_bw_MHz"),
                occupied_bw_mhz=mhz_value(raw, "occupied_bw_GHz", "occupied_bw_MHz"),
                modulation=str(raw[columns["modulation"]]).strip(),
                tx_power_dbm=float(raw[columns["tx_power_dBm"]]),
                receiver_threshold_dbm=float(raw[columns["receiver_threshold_dBm"]]),
                capacity_mbps=mbps_value(raw, "capacity_Gbps", "capacity_Mbps"),
                freq_min_ghz=float(raw[columns["freq_min_GHz"]]),
                freq_max_ghz=float(raw[columns["freq_max_GHz"]]),
                bands_ghz=(frequency_bands(str(raw[columns["bands_ghz"]])) if "bands_ghz" in columns and pd.notna(raw[columns["bands_ghz"]])
                           else E_BANDS if device_names[0] == "EH-8010FX" and float(raw[columns["freq_min_GHz"]]) == 71. and float(raw[columns["freq_max_GHz"]]) == 86. else ()),
                notes="" if notes_col is None or pd.isna(raw[notes_col]) else str(raw[notes_col]).strip(),
            )
        except Exception as exc:
            raise ValueError(f"设备速率参数第 {idx + 2} 行有无法识别的数值。") from exc
        _validate_rate_profile(profile, idx + 2)
        profiles.append(profile)

    if not profiles:
        raise ValueError("设备速率参数没有可用行。")
    profiles.sort(key=lambda item: (item.capacity_mbps, item.channel_bw_mhz), reverse=True)
    return DeviceProfile(name=device_names[0], profiles=profiles, notes=f"导入自 {filename}")


def _validate_rate_profile(profile: RateProfile, row_number: int) -> None:
    if not profile.modulation:
        raise ValueError(f"设备速率参数第 {row_number} 行 modulation 不能为空。")
    if profile.channel_bw_mhz <= 0 or profile.occupied_bw_mhz <= 0:
        raise ValueError(f"设备速率参数第 {row_number} 行带宽必须大于 0。")
    if profile.capacity_mbps <= 0:
        raise ValueError(f"设备速率参数第 {row_number} 行速率必须大于 0。")
    if profile.freq_min_ghz <= 0 or profile.freq_max_ghz <= 0:
        raise ValueError(f"设备速率参数第 {row_number} 行频率范围必须大于 0。")
    if profile.freq_min_ghz > profile.freq_max_ghz:
        raise ValueError(f"设备速率参数第 {row_number} 行 freq_min_GHz 不能大于 freq_max_GHz。")


def device_profile_rows(profile: DeviceProfile) -> list[dict]:
    return [
        {
            "device_name": profile.name,
            "channel_bw_GHz": item.channel_bw_mhz / G_UNIT_SCALE,
            "occupied_bw_GHz": item.occupied_bw_mhz / G_UNIT_SCALE,
            "modulation": item.modulation,
            "tx_power_dBm": item.tx_power_dbm,
            "receiver_threshold_dBm": item.receiver_threshold_dbm,
            "capacity_Gbps": item.capacity_mbps / G_UNIT_SCALE,
            "freq_min_GHz": item.freq_min_ghz,
            "freq_max_GHz": item.freq_max_ghz,
            "notes": item.notes,
            "bands_ghz": json.dumps(item.bands_ghz),
        }
        for item in profile.profiles
    ]
