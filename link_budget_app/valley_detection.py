from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Valley:
    minimum_index: int
    f_min_ghz: float
    minimum_loss_db: float
    f_left_ghz: float
    f_right_ghz: float
    width_ghz: float
    edge_clipped: bool
    no_interior_valley: bool


def _linear_crossing(x0: float, y0: float, x1: float, y1: float, threshold: float) -> float:
    if y1 == y0:
        return (x0 + x1) / 2.0
    fraction = (threshold - y0) / (y1 - y0)
    return float(x0 + np.clip(fraction, 0.0, 1.0) * (x1 - x0))


def _plateau_minima(values: np.ndarray) -> list[int]:
    """Find interior minima, treating an exact-value plateau as one candidate."""
    if not np.any(np.diff(values) == 0):
        mask = (values[1:-1] < values[:-2]) & (values[1:-1] < values[2:])
        return [int(index) for index in np.flatnonzero(mask) + 1]
    candidates: list[int] = []
    n = len(values)
    start = 0
    while start < n:
        end = start
        while end + 1 < n and values[end + 1] == values[start]:
            end += 1
        if start > 0 and end < n - 1:
            level = values[start]
            if level <= values[start - 1] and level <= values[end + 1] and (
                level < values[start - 1] or level < values[end + 1]
            ):
                candidates.append((start + end) // 2)
        start = end + 1
    return candidates


def _interval_for_candidate(
    frequency_ghz: np.ndarray,
    loss_db: np.ndarray,
    minimum_index: int,
    delta_db: float,
    no_interior_valley: bool,
) -> Valley:
    threshold = float(loss_db[minimum_index] + delta_db)
    left_index = minimum_index
    while left_index > 0 and loss_db[left_index - 1] <= threshold:
        left_index -= 1
    if left_index == 0:
        left = float(frequency_ghz[0])
        left_clipped = True
    else:
        left = _linear_crossing(
            float(frequency_ghz[left_index - 1]),
            float(loss_db[left_index - 1]),
            float(frequency_ghz[left_index]),
            float(loss_db[left_index]),
            threshold,
        )
        left_clipped = False

    right_index = minimum_index
    while right_index < len(loss_db) - 1 and loss_db[right_index + 1] <= threshold:
        right_index += 1
    if right_index == len(loss_db) - 1:
        right = float(frequency_ghz[-1])
        right_clipped = True
    else:
        right = _linear_crossing(
            float(frequency_ghz[right_index]),
            float(loss_db[right_index]),
            float(frequency_ghz[right_index + 1]),
            float(loss_db[right_index + 1]),
            threshold,
        )
        right_clipped = False

    return Valley(
        minimum_index=int(minimum_index),
        f_min_ghz=float(frequency_ghz[minimum_index]),
        minimum_loss_db=float(loss_db[minimum_index]),
        f_left_ghz=left,
        f_right_ghz=right,
        width_ghz=float(max(right - left, 0.0)),
        edge_clipped=bool(left_clipped or right_clipped or minimum_index in {0, len(loss_db) - 1}),
        no_interior_valley=no_interior_valley,
    )


def _merge_overlapping(valleys: list[Valley]) -> list[Valley]:
    if not valleys:
        return []
    ordered = sorted(valleys, key=lambda item: (item.f_left_ghz, item.f_right_ghz))
    groups: list[list[Valley]] = [[ordered[0]]]
    for item in ordered[1:]:
        if item.f_left_ghz <= max(member.f_right_ghz for member in groups[-1]) + 1e-12:
            groups[-1].append(item)
        else:
            groups.append([item])

    merged: list[Valley] = []
    for group in groups:
        centre = min(group, key=lambda item: (item.minimum_loss_db, -item.width_ghz, item.f_min_ghz))
        left = min(item.f_left_ghz for item in group)
        right = max(item.f_right_ghz for item in group)
        merged.append(
            Valley(
                minimum_index=centre.minimum_index,
                f_min_ghz=centre.f_min_ghz,
                minimum_loss_db=centre.minimum_loss_db,
                f_left_ghz=left,
                f_right_ghz=right,
                width_ghz=float(right - left),
                edge_clipped=any(item.edge_clipped for item in group),
                no_interior_valley=all(item.no_interior_valley for item in group),
            )
        )
    return merged


def detect_valleys(
    frequency_ghz: np.ndarray,
    loss_db: np.ndarray,
    delta_db: float = 1.0,
    top_n: int | None = None,
) -> list[Valley]:
    frequency = np.asarray(frequency_ghz, dtype=float)
    loss = np.asarray(loss_db, dtype=float)
    if frequency.ndim != 1 or loss.ndim != 1 or len(frequency) != len(loss):
        raise ValueError("频率和损耗必须是一维等长数组。")
    if len(frequency) < 2:
        raise ValueError("谷区识别至少需要两个频点。")
    if not np.all(np.isfinite(frequency)) or not np.all(np.isfinite(loss)):
        raise ValueError("频率和损耗数组不能包含 NaN 或无穷值。")
    if np.any(np.diff(frequency) <= 0):
        raise ValueError("频率数组必须严格递增。")
    if delta_db <= 0:
        raise ValueError("谷区阈值必须大于 0 dB。")
    if top_n is not None and top_n <= 0:
        raise ValueError("top_n 必须为正整数。")

    candidates = _plateau_minima(loss)
    no_interior = len(candidates) == 0
    global_minimum_index = int(np.argmin(loss))
    if global_minimum_index in {0, len(loss) - 1}:
        candidates.append(global_minimum_index)
    elif not candidates:
        candidates.append(global_minimum_index)

    intervals = [
        _interval_for_candidate(frequency, loss, index, delta_db, no_interior)
        for index in sorted(set(candidates))
    ]
    merged = _merge_overlapping(intervals)
    merged.sort(key=lambda item: (item.minimum_loss_db, -item.width_ghz, item.f_min_ghz))
    return merged if top_n is None else merged[:top_n]
