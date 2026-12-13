from __future__ import annotations

import math
import unittest

import numpy as np

from link_budget_app.calculations import (
    aperture_gain_dbi,
    fog_loss_db,
    fspl_db,
    gas_loss_db,
    rain_loss_db,
    rain_specific_attenuation,
)
from link_budget_app.frequency_optimization import run_frequency_optimization
from link_budget_app.optimization_config import (
    OptimizationConfig,
    OptimizationWeatherScenario,
    ScanAxis,
)
from link_budget_app.pointing import residual_pointing_loss


def small_config(*, fog: bool = False) -> OptimizationConfig:
    config = OptimizationConfig(
        frequency_ghz=ScanAxis(100.0, 210.0, 5.0),
        distance_km=ScanAxis(1.0, 2.0, 1.0),
        diameter_m=ScanAxis(0.20, 0.30, 0.10),
        pointing_errors_deg=[0.0, 0.05],
        weather_scenarios=[
            OptimizationWeatherScenario(
                "standard_clear",
                "标准晴空",
                15.0,
                50.0,
            ),
            OptimizationWeatherScenario(
                "fog" if fog else "dry",
                "测试雾" if fog else "测试干燥",
                5.0,
                100.0 if fog else 0.0,
                fog_liquid_water_g_per_m3=0.5 if fog else 0.0,
            ),
        ],
        top_n=2,
    )
    config.plots.representative_scenario_ids = ["standard_clear"]
    config.plots.representative_diameter_m = 0.20
    config.plots.representative_pointing_error_deg = 0.0
    config.plots.component_distance_km = 1.0
    config.plots.coverage_distances_km = [1.0]
    return config


class MathematicalChecks(unittest.TestCase):
    def test_doubling_aperture_adds_six_db_per_end(self) -> None:
        frequency = np.array([140.0])
        difference = aperture_gain_dbi(frequency, 0.4, 40.0) - aperture_gain_dbi(frequency, 0.2, 40.0)
        self.assertAlmostEqual(float(difference[0]), 20.0 * math.log10(2.0), places=10)

    def test_doubling_frequency_adds_six_db_per_end(self) -> None:
        gain = aperture_gain_dbi(np.array([100.0, 200.0]), 0.3, 40.0)
        self.assertAlmostEqual(float(gain[1] - gain[0]), 20.0 * math.log10(2.0), places=10)

    def test_no_atmosphere_or_pointing_equivalent_improves_six_db_per_octave(self) -> None:
        frequency = np.array([100.0, 200.0])
        equivalent = fspl_db(frequency, 1.0) - 2.0 * aperture_gain_dbi(frequency, 0.3, 40.0)
        self.assertAlmostEqual(float(equivalent[1] - equivalent[0]), -20.0 * math.log10(2.0), places=10)

    def test_half_hpbw_is_three_db_per_end(self) -> None:
        frequency = np.array([150.0])
        initial = residual_pointing_loss(frequency, 0.3, 0.0)
        error = float(initial.hpbw_deg[0] / 2.0)
        result = residual_pointing_loss(frequency, 0.3, error)
        self.assertAlmostEqual(float(result.loss_per_end_db[0]), 3.0, places=12)
        self.assertAlmostEqual(float(2.0 * result.loss_per_end_db[0]), 6.0, places=12)

    def test_pointing_loss_scales_with_error_squared(self) -> None:
        frequency = np.array([150.0])
        first = residual_pointing_loss(frequency, 0.3, 0.05).loss_per_end_db[0]
        second = residual_pointing_loss(frequency, 0.3, 0.10).loss_per_end_db[0]
        self.assertAlmostEqual(float(second / first), 4.0, places=12)

    def test_zero_rain_and_fog_are_strictly_zero(self) -> None:
        frequency = np.array([100.0, 200.0, 350.0])
        np.testing.assert_array_equal(rain_loss_db(frequency, 10.0, 0.0, 0.0, 0.0), np.zeros(3))
        np.testing.assert_array_equal(fog_loss_db(frequency, 10.0, 0.0, 10.0), np.zeros(3))

    def test_p676_matches_official_validation_examples(self) -> None:
        # ITU SG3 validation workbook P.676-13 SpAtt, row 28. Its p is dry-air
        # pressure; the application API accepts total pressure p+e.
        frequencies = np.array([12.0, 20.0, 60.0, 90.0, 130.0])
        dry_pressure = 1013.25
        water_pressure = 9.97288878634056
        total_pressure = dry_pressure + water_pressure
        temperature_c = 15.0
        enhancement = 1 + 1e-4 * (
            7.2 + total_pressure * (0.032 + 5.9e-6 * temperature_c**2)
        )
        saturation = enhancement * 6.1121 * math.exp(
            (18.678 - temperature_c / 234.5) * temperature_c / (temperature_c + 257.14)
        )
        rh_pct = 100.0 * water_pressure / saturation
        calculated = gas_loss_db(
            frequencies,
            1.0,
            total_pressure,
            temperature_c,
            rh_pct,
        )
        official = np.array(
            [0.0182336522890195, 0.108930855292919, 14.778316637122347, 0.3808431054946045, 0.7933537872456518]
        )
        np.testing.assert_allclose(calculated, official, rtol=0.0, atol=2e-12)

    def test_p838_matches_official_validation_example(self) -> None:
        calculated = rain_specific_attenuation(
            29.0,
            26.48052,
            31.076991235657,
            0.0,
        )
        self.assertAlmostEqual(calculated, 5.02180188909084, places=12)

    def test_p676_absorption_lines_are_visible(self) -> None:
        frequencies = np.array([110.0, 118.750334, 130.0, 170.0, 183.310087, 200.0])
        values = gas_loss_db(
            frequencies,
            1.0,
            1013.25,
            15.0,
            50.0,
        )
        self.assertGreater(values[1], max(values[0], values[2]))
        self.assertGreater(values[4], max(values[3], values[5]))


class OptimizationScanTests(unittest.TestCase):
    def test_shapes_components_and_coverage(self) -> None:
        result = run_frequency_optimization(small_config())
        self.assertEqual(result.best_frequency_ghz.shape, (2, 2, 2, 2))
        self.assertEqual(result.minimum_equivalent_loss_db.shape, (2, 2, 2, 2))
        self.assertEqual(result.coverage_count.shape, (2, 2, 2, 23))
        self.assertEqual(len(result.slice_status_rows), 16)
        self.assertTrue(result.valley_rows)
        self.assertTrue(result.coverage_region_rows)
        self.assertTrue(result.coverage_summary_rows)
        self.assertIn("standard_clear", result.typical_surfaces)
        self.assertLess(max(abs(row["equivalent_loss_reconstruction_error_db"]) for row in result.valley_rows), 1e-10)
        self.assertLessEqual(int(result.coverage_count.max()), 2)

    def test_constant_efficiency_only_shifts_loss_and_preserves_optimum(self) -> None:
        first_config = small_config()
        first_config.pointing_errors_deg = [0.0]
        second_config = small_config()
        second_config.pointing_errors_deg = [0.0]
        second_config.aperture_efficiency_pct = 80.0
        first = run_frequency_optimization(first_config)
        second = run_frequency_optimization(second_config)
        np.testing.assert_array_equal(first.best_frequency_ghz, second.best_frequency_ghz)
        expected_shift = -2.0 * 10.0 * math.log10(80.0 / 40.0)
        np.testing.assert_allclose(
            second.minimum_equivalent_loss_db - first.minimum_equivalent_loss_db,
            expected_shift,
            rtol=0.0,
            atol=2e-12,
        )

    def test_fog_extrapolation_is_flagged_above_200_ghz(self) -> None:
        result = run_frequency_optimization(small_config(fog=True))
        self.assertTrue(any("工程外推" in warning for warning in result.warnings))
        fog_rows = [row for row in result.valley_rows if row["scenario_id"] == "fog"]
        self.assertTrue(fog_rows)
        self.assertTrue(all("fog_engineering_extrapolation" in row for row in fog_rows))

    def test_surface_rms_applies_ruze_loss_at_both_ends(self) -> None:
        config = small_config()
        baseline = run_frequency_optimization(config)
        config.surface_rms_m = 1e-4
        config.apply_surface_rms = True
        result = run_frequency_optimization(config)
        first, unchanged = next(iter(result.typical_surfaces.values())), next(iter(baseline.typical_surfaces.values()))
        expected = 20 / np.log(10) * (4*np.pi*1e-4*result.frequency_ghz*1e9/299792458.)**2
        np.testing.assert_allclose(first.equivalent_loss_db-unchanged.equivalent_loss_db,
                                   np.broadcast_to(expected[:,None], first.equivalent_loss_db.shape), atol=1e-10)


if __name__ == "__main__":
    unittest.main()
