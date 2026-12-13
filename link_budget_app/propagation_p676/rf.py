# Adapted from the 2026-11-23 copy; source SHA256: 3fa2e513ac75e5175875c00bbb84c504ad515ba9543a121f3733b0d0a1d26458
"""Antenna, RF, and non-duplicating noise-temperature calculations."""

from __future__ import annotations

from math import log10, pi


C = 299_792_458.0
K_B = 1.380649e-23
T0 = 290.0


def fspl_db(frequency_hz: float, distance_m: float) -> float:
    return 20 * log10(4 * pi * distance_m * frequency_hz / C)


def receiver_noise_temperature_k(noise_figure_db: float) -> float:
    return (10 ** (noise_figure_db / 10.0) - 1.0) * T0


def formal_noise_power_dbm(
    bandwidth_hz: float | None,
    atmospheric_brightness_k: float | None,
    antenna_other_noise_k: float | None,
    feed_loss_db: float | None,
    feed_physical_temperature_k: float | None,
    receiver_noise_figure_db: float | None,
) -> dict:
    values = {
        "bandwidth_hz": bandwidth_hz,
        "atmospheric_brightness_k": atmospheric_brightness_k,
        "antenna_other_noise_k": antenna_other_noise_k,
        "feed_loss_db": feed_loss_db,
        "feed_physical_temperature_k": feed_physical_temperature_k,
        "receiver_noise_figure_db": receiver_noise_figure_db,
    }
    missing = [key for key, value in values.items() if value is None]
    if missing:
        return {"status": "not_evaluable", "missing_inputs": missing}
    linear_loss = 10 ** (float(feed_loss_db) / 10.0)
    antenna_input = float(atmospheric_brightness_k) + float(antenna_other_noise_k)
    after_feed = antenna_input / linear_loss + float(feed_physical_temperature_k) * (
        1 - 1 / linear_loss
    )
    receiver_equivalent = receiver_noise_temperature_k(float(receiver_noise_figure_db))
    system_temperature = after_feed + receiver_equivalent
    noise_w = K_B * system_temperature * float(bandwidth_hz)
    return {
        "status": "evaluated",
        "system_noise_temperature_k": system_temperature,
        "receiver_noise_temperature_k": receiver_equivalent,
        "noise_power_dbm": 10 * log10(noise_w * 1000.0),
    }
