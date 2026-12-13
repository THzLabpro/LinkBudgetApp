from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

@dataclass
class GainCurve:
    frequency_ghz: np.ndarray
    gain_dbi: np.ndarray
    source: str

def load_gain_curve(path: Path) -> GainCurve:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"} else pd.read_csv(path)
    columns = {str(col).strip(): col for col in df.columns}
    freq_col = columns.get("frequency_GHz") or columns.get("frequency_ghz") or columns.get("频率(GHz)")
    gain_col = (
        columns.get("gain_dBi")
        or columns.get("gain_dbi")
        or columns.get("value_dBi")
        or columns.get("value_dB")
        or columns.get("增益(dBi)")
        or columns.get("值")
    )
    if freq_col is None or gain_col is None:
        raise ValueError("天线增益曲线必须包含 frequency_GHz 和 gain_dBi 两列。")
    frequency = pd.to_numeric(df[freq_col], errors="coerce").to_numpy(dtype=float)
    gain = pd.to_numeric(df[gain_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(frequency) & np.isfinite(gain)
    frequency = frequency[valid]
    gain = gain[valid]
    if frequency.size == 0:
        raise ValueError(f"{path.name} 没有可用的频率和增益。")
    return GainCurve(frequency, gain, path.name)

