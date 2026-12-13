from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calculations import antenna_hpbw_deg
from .models import AntennaConfig


@dataclass
class PointingLossResult:
    hpbw_deg: np.ndarray
    pointing_ratio: np.ndarray
    loss_per_end_db: np.ndarray
    severe_mask: np.ndarray
    model_limit_mask: np.ndarray


def residual_pointing_loss(
    freq_ghz: np.ndarray,
    diameter_m: float,
    pointing_error_deg: float,
    aperture_efficiency_pct: float = 40.0,
) -> PointingLossResult:
    """Return the per-end residual pointing loss using 12(theta/HPBW)^2."""
    freq = np.asarray(freq_ghz, dtype=float)
    if np.any(freq <= 0):
        raise ValueError("频率必须大于 0 GHz。")
    if diameter_m <= 0:
        raise ValueError("天线口径必须大于 0 m。")
    if pointing_error_deg < 0:
        raise ValueError("残余指向误差不能为负。")
    antenna = AntennaConfig(
        kind="cassegrain",
        diameter_m=float(diameter_m),
        aperture_efficiency_pct=float(aperture_efficiency_pct),
    )
    hpbw = np.asarray(antenna_hpbw_deg(freq, antenna), dtype=float)
    return pointing_loss_from_hpbw(hpbw, pointing_error_deg)


def pointing_loss_from_hpbw(hpbw, pointing_error_deg):
    hpbw = np.asarray(hpbw, dtype=float)
    if np.any(~np.isfinite(hpbw)) or np.any(hpbw <= 0) or not np.isfinite(pointing_error_deg) or pointing_error_deg < 0:
        raise ValueError('波束宽度须大于零，指向误差须非负。')
    ratio = pointing_error_deg / hpbw
    loss = 12.0 * ratio**2
    return PointingLossResult(
        hpbw_deg=hpbw,
        pointing_ratio=ratio,
        loss_per_end_db=loss,
        severe_mask=ratio > 0.5,
        model_limit_mask=ratio > 1.0,
    )

