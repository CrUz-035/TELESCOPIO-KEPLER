import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import lightkurve as lk

from src.neos.neo_analysis import (
    compute_rotational_periodogram,
    download_neo_lightcurve,
    fold_rotational_curve,
)
from src.neos.neo_orbits import (
    classify_neo_orbit,
    fetch_neo_orbit,
    summarize_sbdb_response,
)
from src.neos.neo_spectra import analyze_reflectance_spectrum
from src.neos.neo_tpf import inspect_tpf_motion


class NeoAnalysisTests(unittest.TestCase):
    @patch("src.neos.neo_analysis.lk.search_lightcurve")
    def test_download_neo_lightcurve_returns_mocked_lightcurve(self, mock_search):
        light_curve = lk.LightCurve(time=[1.0, 2.0], flux=[1.0, 0.99])
        search_result = MagicMock()
        search_result.__len__.return_value = 1
        search_result.download.return_value = light_curve
        mock_search.return_value = search_result

        result = download_neo_lightcurve("433", mission="TESS")

        self.assertIs(result, light_curve)
        mock_search.assert_called_once_with("433", mission="TESS")
        search_result.download.assert_called_once_with()

    @patch("src.neos.neo_analysis.lk.search_lightcurve")
    def test_download_neo_lightcurve_raises_when_search_is_empty(self, mock_search):
        search_result = MagicMock()
        search_result.__len__.return_value = 0
        mock_search.return_value = search_result

        with self.assertRaises(LookupError):
            download_neo_lightcurve("unknown-object")

        search_result.download.assert_not_called()

    def test_periodogram_recovers_synthetic_rotation(self):
        time = np.arange(0.0, 12.0, 0.02)
        expected_period = 0.4
        flux = 1.0 + 0.02 * np.sin(2.0 * np.pi * time / expected_period)
        flux[10] = np.nan

        periodogram, summary = compute_rotational_periodogram(
            time, flux, min_period_h=2.0, max_period_d=1.0
        )

        self.assertAlmostEqual(summary["best_period_d"], expected_period, delta=0.02)
        self.assertTrue(np.isfinite(periodogram.max_power.value))

    def test_fold_filters_non_finite_samples(self):
        phase, folded_flux, amplitude = fold_rotational_curve(
            [0.0, 0.25, 0.5, 0.75, np.nan],
            [1.0, 0.9, 1.0, 1.1, 0.0],
            1.0,
        )

        self.assertEqual(len(phase), 4)
        self.assertEqual(len(folded_flux), 4)
        self.assertGreater(amplitude, 0.0)

    def test_periodogram_rejects_mismatched_arrays(self):
        with self.assertRaises(ValueError):
            compute_rotational_periodogram(np.arange(10), np.arange(9))


class NeoOrbitTests(unittest.TestCase):
    def test_classifies_standard_neo_orbit_groups(self):
        self.assertEqual(classify_neo_orbit(0.8, 0.1), "Atira")
        self.assertEqual(classify_neo_orbit(0.9, 0.2), "Aten")
        self.assertEqual(classify_neo_orbit(1.5, 0.4), "Apollo")
        self.assertEqual(classify_neo_orbit(1.5, 0.15), "Amor")
        self.assertEqual(classify_neo_orbit(2.0, 0.1), "Fuera de las clases NEO")

    def test_summarizes_catalog_orbit_without_inventing_impact_probability(self):
        response = {
            "object": {
                "fullname": "99942 Apophis (2004 MN4)",
                "spkid": "2099942",
                "pha": "Y",
                "orbit_class": {"name": "Aten"},
            },
            "orbit": {
                "moid": "0.0001",
                "elements": [
                    {"name": "a", "value": "0.922"},
                    {"name": "e", "value": "0.191"},
                    {"name": "i", "value": "3.34"},
                ],
            },
            "phys_par": [{"name": "H", "value": "19.7"}],
        }

        result = summarize_sbdb_response(response)

        self.assertEqual(result["target"], "99942 Apophis (2004 MN4)")
        self.assertEqual(result["orbital_class_jpl"], "Aten")
        self.assertEqual(result["neo_group"], "Aten")
        self.assertTrue(result["potentially_hazardous"])
        self.assertIn("no una probabilidad", result["hazard_note"])

    def test_derives_pha_screen_only_when_catalog_flag_is_missing(self):
        response = {
            "object": {"fullname": "Example", "orbit_class": {"name": "Apollo"}},
            "orbit": {
                "moid": "0.04",
                "elements": [
                    {"name": "a", "value": "1.1"},
                    {"name": "e", "value": "0.2"},
                ],
            },
            "phys_par": [{"name": "H", "value": "21"}],
        }

        result = summarize_sbdb_response(response)

        self.assertTrue(result["potentially_hazardous"])
        self.assertEqual(result["hazard_flag_source"], "Criterio MOID/H de JPL")

    @patch("src.neos.neo_orbits.urlopen")
    def test_fetch_neo_orbit_parses_jpl_response(self, mock_urlopen):
        response_data = {
            "object": {
                "fullname": "Example NEO",
                "pha": "N",
                "orbit_class": {"name": "Apollo"},
            },
            "orbit": {
                "moid": "0.12",
                "elements": [
                    {"name": "a", "value": "1.2"},
                    {"name": "e", "value": "0.2"},
                ],
            },
            "phys_par": [{"name": "H", "value": "24"}],
        }
        response = io.BytesIO(json.dumps(response_data).encode("utf-8"))
        response.__enter__ = lambda: response
        response.__exit__ = lambda *args: None
        mock_urlopen.return_value = response

        result = fetch_neo_orbit(" Example NEO ")

        self.assertEqual(result["target"], "Example NEO")
        self.assertFalse(result["potentially_hazardous"])
        self.assertIn("sstr=Example+NEO", mock_urlopen.call_args.args[0])


class NeoSpectrumTests(unittest.TestCase):
    def test_normalizes_spectrum_and_measures_known_slope(self):
        wavelength = np.arange(0.4, 0.91, 0.05)
        reflectance = 2.0 + 0.1 * (wavelength - 0.55)

        result = analyze_reflectance_spectrum(wavelength, reflectance)

        self.assertAlmostEqual(result["reflectance_normalized"][3], 1.0)
        self.assertAlmostEqual(
            result["spectral_slope_percent_per_1000nm"], 5.0, places=10
        )

    def test_rejects_reference_outside_spectrum(self):
        with self.assertRaises(ValueError):
            analyze_reflectance_spectrum([0.4, 0.5, 0.6], [1.0, 1.1, 1.2])


class NeoTpfTests(unittest.TestCase):
    def test_centroid_motion_is_ordered_by_observation_time(self):
        tpf = SimpleNamespace(
            time=SimpleNamespace(value=np.array([2.0, 1.0, 3.0])),
            centroid_col=np.array([4.0, 1.0, 7.0]),
            centroid_row=np.array([2.0, 1.0, 4.0]),
        )

        result = inspect_tpf_motion(tpf)

        self.assertEqual(result["desplazamiento_col_px"], 6.0)
        self.assertEqual(result["desplazamiento_row_px"], 3.0)
        self.assertAlmostEqual(result["trayectoria_total_px"], np.sqrt(10) + np.sqrt(13))


if __name__ == "__main__":
    unittest.main()
