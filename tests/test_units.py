"""Tests for pure concentration unit normalisation helpers."""

from __future__ import annotations

import pytest

from src.data.units import CANONICAL_UNITS, MG_M3, UG_M3, normalise
from src.models.schemas import Pollutant


class TestNormaliseIdentityAndSpellings:
    @pytest.mark.parametrize(
        "unit_spelling",
        [
            "µg/m³",  # U+00B5 micro sign
            "μg/m³",  # U+03BC Greek small letter mu
            "ug/m3",
            "µg/m3",
            "μg/m3",
            "UG/M3",
            "  µg/m³  ",
        ],
    )
    def test_ug_m3_identity_spellings_for_pm_and_gases(self, unit_spelling: str):
        for pollutant in (
            Pollutant.PM25,
            Pollutant.PM10,
            Pollutant.NO2,
            Pollutant.O3,
            Pollutant.SO2,
        ):
            res = normalise(25.5, unit_spelling, pollutant)
            assert res is not None
            val, unit = res
            assert val == pytest.approx(25.5)
            assert unit == UG_M3

    @pytest.mark.parametrize("unit_spelling", ["mg/m³", "mg/m3", "MG/M3"])
    def test_co_mg_m3_identity(self, unit_spelling: str):
        res = normalise(1.8, unit_spelling, Pollutant.CO)
        assert res is not None
        val, unit = res
        assert val == pytest.approx(1.8)
        assert unit == MG_M3

    def test_mass_scaling_between_ug_and_mg(self):
        # CO from µg/m³ -> mg/m³
        res_co = normalise(1500.0, "µg/m³", Pollutant.CO)
        assert res_co is not None
        assert res_co[0] == pytest.approx(1.5)
        assert res_co[1] == MG_M3

        # PM2.5 from mg/m³ -> µg/m³
        res_pm = normalise(0.02, "mg/m3", Pollutant.PM25)
        assert res_pm is not None
        assert res_pm[0] == pytest.approx(20.0)
        assert res_pm[1] == UG_M3


class TestGasVolumetricConversions:
    @pytest.mark.parametrize(
        ("pollutant", "mw"),
        [
            (Pollutant.NO2, 46.0055),
            (Pollutant.O3, 47.9982),
            (Pollutant.SO2, 64.066),
        ],
    )
    def test_ppb_to_ug_m3(self, pollutant: Pollutant, mw: float):
        res = normalise(10.0, "ppb", pollutant)
        assert res is not None
        val, unit = res
        assert val == pytest.approx(10.0 * mw / 24.45)
        assert unit == UG_M3

    @pytest.mark.parametrize(
        ("pollutant", "mw"),
        [
            (Pollutant.NO2, 46.0055),
            (Pollutant.O3, 47.9982),
            (Pollutant.SO2, 64.066),
        ],
    )
    def test_ppm_to_ug_m3(self, pollutant: Pollutant, mw: float):
        res = normalise(0.05, "PPM", pollutant)
        assert res is not None
        val, unit = res
        assert val == pytest.approx(0.05 * 1000.0 * mw / 24.45)
        assert unit == UG_M3

    def test_co_ppm_to_mg_m3(self):
        res = normalise(2.0, "ppm", Pollutant.CO)
        assert res is not None
        val, unit = res
        assert val == pytest.approx(2.0 * 28.010 / 24.45)
        assert unit == MG_M3

    def test_co_ppb_to_mg_m3(self):
        res = normalise(500.0, "ppb", Pollutant.CO)
        assert res is not None
        val, unit = res
        assert val == pytest.approx((500.0 * 28.010 / 24.45) / 1000.0)
        assert unit == MG_M3


class TestInvalidUnits:
    @pytest.mark.parametrize("pollutant", [Pollutant.PM25, Pollutant.PM10])
    @pytest.mark.parametrize("bad_unit", ["ppm", "ppb", "PPM", "PPB"])
    def test_pm_volumetric_unit_returns_none(self, pollutant: Pollutant, bad_unit: str):
        assert normalise(10.0, bad_unit, pollutant) is None

    @pytest.mark.parametrize("unknown_unit", ["", "   ", "particles/cm³", "m/s", "ng/m3"])
    def test_unknown_unit_returns_none(self, unknown_unit: str):
        assert normalise(10.0, unknown_unit, Pollutant.NO2) is None

    def test_canonical_units_cover_all_pollutants(self):
        assert set(CANONICAL_UNITS.keys()) == set(Pollutant)
        assert CANONICAL_UNITS[Pollutant.CO] == MG_M3
