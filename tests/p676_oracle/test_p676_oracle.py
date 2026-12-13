# Copied: 2026-11-23; original SHA256: c9a557b51cced8a883bf50346eccc65589b6462e4b63237dc9c6cef4a0353f44
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from link_budget_app.propagation_p676.p676 import P676Model
from .p67613_reference import specific as independent_specific


FIELDS = (
    "oxygen_db_per_km",
    "water_db_per_km",
    "phase_dispersion_deg_per_km",
    "molecular_dispersion_group_delay_ps_per_km",
)


def _fixture(project_root):
    return json.loads(
        (Path(__file__).with_name("p676_13_independent_oracle.json")).read_text(
            encoding="utf-8"
        )
    )


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_official_p676_sources_and_extracted_tables_match_hashes(project_root, frozen_reference) -> None:
    fixture = _fixture(project_root)
    reference = project_root / "link_budget_app/data/p676"
    assert _sha256(frozen_reference / "itu/R-REC-P.676-13-202208-I-MSW-E.docx") == fixture["official_docx_sha256"]
    assert _sha256(frozen_reference / "itu/R-REC-P.676-13-202208-I-PDF-E.pdf") == fixture["official_pdf_sha256"]
    assert _sha256(reference / "p676_13_oxygen_lines.csv") == fixture["oxygen_table_sha256"]
    assert _sha256(reference / "p676_13_water_vapour_lines.csv") == fixture["water_table_sha256"]


def test_official_tables_first_middle_last_and_near_110ghz(project_root) -> None:
    fixture = _fixture(project_root)
    model = P676Model(project_root / "link_budget_app/data/p676")
    for table_name, array, fields in (
        ("table_1_oxygen", model.oxygen, ("f0", "a1", "a2", "a3", "a4", "a5", "a6")),
        ("table_2_water_vapour", model.water, ("f0", "b1", "b2", "b3", "b4", "b5", "b6")),
    ):
        for sample in fixture["table_samples"][table_name]:
            actual = [float(array[field][sample["zero_based_index"]]) for field in fields]
            assert actual == pytest.approx(sample["values"], rel=0, abs=1e-12), sample["role"]


@pytest.mark.parametrize("case_index", range(5))
def test_production_matches_frozen_independent_p67613_oracle(project_root, case_index) -> None:
    fixture = _fixture(project_root)
    case = fixture["specific_effect_cases"][case_index]
    arguments = (
        case["frequency_ghz"],
        case["total_pressure_hpa"],
        case["water_vapour_density_g_m3"],
        case["temperature_k"],
    )
    independent = independent_specific(project_root / "link_budget_app/data/p676", *arguments)
    production = P676Model(project_root / "link_budget_app/data/p676").specific(*arguments)
    for field in FIELDS:
        expected = case["expected"][field]
        assert independent[field] == pytest.approx(expected, rel=2e-13, abs=2e-13)
        assert getattr(production, field) == pytest.approx(expected, rel=2e-9, abs=5e-10)


def test_itur_p67612_is_only_a_versioned_secondary_attenuation_check(project_root) -> None:
    from itur.models import itu676

    assert itu676.get_version() == 12
    production = P676Model(project_root / "link_budget_app/data/p676").specific(
        110.0, 658.8, 0.8706, 260.75
    )
    p12_oxygen = float(itu676.gamma0_exact(110.0, 658.8, 0.8706, 260.75).value)
    p12_water = float(itu676.gammaw_exact(110.0, 658.8, 0.8706, 260.75).value)
    assert production.oxygen_db_per_km == pytest.approx(p12_oxygen, rel=0.01)
    assert production.water_db_per_km == pytest.approx(p12_water, rel=0.01)
    assert not np.isclose(production.oxygen_db_per_km, p12_oxygen, rtol=0, atol=1e-12)
