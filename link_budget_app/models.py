from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


AntennaKind = Literal["cassegrain", "horn", "phased_array", "other"]


@dataclass
class WeatherTemplate:
    name: str
    temperature_c: float
    relative_humidity_pct: float
    rain_rate_mm_per_h: float
    fog_liquid_water_g_per_m3: float
    pressure_hpa: float = 1013.25


@dataclass
class AntennaConfig:
    kind: AntennaKind = "cassegrain"
    diameter_m: float = 0.30
    aperture_efficiency_pct: float = 40.0
    horn_width_m: float = 0.10
    horn_height_m: float = 0.075
    element_gain_dbi: float = 5.0
    element_count: int = 256
    element_spacing_lambda: float = 0.5
    array_efficiency_pct: float = 70.0
    scan_loss_db: float = 0.0
    fixed_gain_dbi: float = 45.0


@dataclass
class ModulationProfile:
    modulation: str
    bits_per_symbol: int
    required_snr_db: float
    p1db_backoff_db: float
    notes: str = ""
    phy_efficiency: float | None = None
    bandwidth_factor: float | None = None
    level: str = ""


def default_modulation_profiles() -> list[ModulationProfile]:
    return [
        ModulationProfile("BPSK", 1, 9.0, 3.0, "工程默认：低阶调制，线性度要求较低；正式值以实测 EVM/BER 为准。"),
        ModulationProfile("QPSK", 2, 12.0, 4.0, "工程默认：沿用本工具原 QPSK 所需 SNR 口径；正式值以实测 EVM/BER 为准。"),
        ModulationProfile("16QAM", 4, 18.0, 6.0, "工程默认：高阶调制提高 SNR 和功放输出回退；正式值以实测 EVM/BER 为准。"),
        ModulationProfile("32QAM", 5, 21.0, 6.5, "工程默认：正式值以对应基带的实测 EVM/BER、ACPR 和功放线性度为准。"),
        ModulationProfile("64QAM", 6, 24.0, 7.0, "工程默认：高阶 QAM 对 EVM 更敏感；正式值以实测 EVM/BER 为准。"),
        ModulationProfile("128QAM", 7, 27.0, 7.5, "工程默认：正式值以对应基带的实测 EVM/BER、ACPR 和功放线性度为准。"),
        ModulationProfile("256QAM", 8, 30.0, 8.0, "工程默认：256QAM 对线性度要求高；正式值以实测 EVM/BER 为准。"),
    ]
