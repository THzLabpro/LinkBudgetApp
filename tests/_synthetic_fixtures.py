"""Synthetic test fixtures for incomplete and air-ground coordinate scenarios."""
from dataclasses import replace

from link_budget_app.airground import trace
from link_budget_app.link_cases import synthetic_case


def incomplete_airground_case():
    """Synthetic bidirectional ground-to-air case with missing RF fields and coordinates."""
    base = synthetic_case()
    a, b = base.ends
    a = replace(
        a,
        platform='ground',
        values={
            **a.values,
            'height_msl': trace(500., 'm', '合成测试输入', 'synthetic'),
            'latitude': trace(30.0, '°', '合成测试输入', 'synthetic'),
            'longitude': trace(104.0, '°', '合成测试输入', 'synthetic'),
        },
        rf={k: v for k, v in a.rf.items() if k not in ('power', 'rx_feed_loss')},
    )
    b = replace(
        b,
        platform='air',
        values={
            **b.values,
            'height_msl': trace(5000., 'm', '合成测试输入', 'synthetic'),
            'latitude': trace(30.1, '°', '合成测试输入', 'synthetic'),
            'longitude': trace(104.0, '°', '合成测试输入', 'synthetic'),
        },
        rf={k: v for k, v in b.rf.items() if k != 'rx_feed_loss'},
    )
    env = replace(base.environment, use_coordinates=True, distance_mode='slant')
    return replace(base, ends=(a, b), environment=env)
