from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

from .models import WeatherTemplate
from .library_store import distinct_templates, initialize_library, write_json


BUILTIN_WEATHER = [
    WeatherTemplate("晴天", 25, 50, 0, 0),
    WeatherTemplate("高湿", 25, 90, 0, 0),
    WeatherTemplate("小雨", 25, 90, 2, 0),
    WeatherTemplate("中雨", 25, 90, 10, 0),
    WeatherTemplate("大雨", 25, 90, 25, 0),
    WeatherTemplate("浓雾", 10, 100, 0, 0.5),
]


def config_dir() -> Path:
    override = os.environ.get("LINK_BUDGET_CONFIG_DIR", "").strip()
    path = Path(override) if override else Path.home() / "AppData" / "Local" / "LinkBudgetApp"
    path.mkdir(parents=True, exist_ok=True)
    return path


def weather_template_path() -> Path:
    return initialize_library() / "weather_templates.json"


def load_custom_weather(path: Path | None = None) -> list[WeatherTemplate]:
    if path is None:
        return distinct_templates(weather_template_path(), load_custom_weather)
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return [WeatherTemplate(**item) for item in data]


def save_custom_weather(templates: list[WeatherTemplate], path: Path | None = None) -> Path:
    path = path or weather_template_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(item) for item in templates]
    return write_json(path, payload)


def all_weather_templates() -> list[WeatherTemplate]:
    names = {item.name for item in BUILTIN_WEATHER}
    merged = list(BUILTIN_WEATHER)
    for item in load_custom_weather():
        if item.name not in names:
            merged.append(item)
            names.add(item.name)
    return merged
