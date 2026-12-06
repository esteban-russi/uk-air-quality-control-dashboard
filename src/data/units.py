"""Pure unit normalisation helpers for air quality pollutant concentrations."""

from __future__ import annotations

from src.models.schemas import Pollutant

UG_M3: str = "µg/m³"
MG_M3: str = "mg/m³"

# Canonical reporting unit per pollutant (aligned with WHO 2021 guidelines).
CANONICAL_UNITS: dict[Pollutant, str] = {
    Pollutant.PM25: UG_M3,
    Pollutant.PM10: UG_M3,
    Pollutant.NO2: UG_M3,
    Pollutant.O3: UG_M3,
    Pollutant.SO2: UG_M3,
    Pollutant.CO: MG_M3,
}

# Molecular weights (g/mol) for gas-phase volumetric <-> mass conversions.
_MOLECULAR_WEIGHTS: dict[Pollutant, float] = {
    Pollutant.NO2: 46.0055,
    Pollutant.O3: 47.9982,
    Pollutant.SO2: 64.066,
    Pollutant.CO: 28.010,
}

# Molar volume of an ideal gas at 25 °C and 1 atm (L/mol).
_MOLAR_VOLUME_L: float = 24.45


def _canonicalise_unit_token(unit: str) -> str:
    """Fold case, whitespace, mu glyphs, and superscript 3 into a standard key."""
    return (
        unit.strip()
        .lower()
        .replace("\u00b5", "u")  # micro sign µ
        .replace("\u03bc", "u")  # Greek small letter mu μ
        .replace("\u00b3", "3")  # superscript 3 ³
    )


def normalise(value: float, unit: str, pollutant: Pollutant) -> tuple[float, str] | None:
    """Convert a concentration reading to the pollutant's canonical unit.

    Gas conversions assume 25 °C and 1 atm (µg/m³ = ppb * MW / 24.45; 1 ppm = 1000 ppb).
    Returns None if the unit is unknown or invalid for the pollutant (e.g. ppm/ppb for PM).
    """
    if not isinstance(unit, str):
        return None

    token = _canonicalise_unit_token(unit)
    if token not in {"ug/m3", "mg/m3", "ppm", "ppb"}:
        return None

    # Convert input to µg/m³ first, then to canonical unit.
    if token == "ug/m3":
        ug_m3 = float(value)
    elif token == "mg/m3":
        ug_m3 = float(value) * 1000.0
    else:
        mw = _MOLECULAR_WEIGHTS.get(pollutant)
        if mw is None:
            # Volumetric units (ppm/ppb) are invalid for particulate matter.
            return None
        ppb = float(value) * 1000.0 if token == "ppm" else float(value)
        ug_m3 = ppb * mw / _MOLAR_VOLUME_L

    canonical_unit = CANONICAL_UNITS[pollutant]
    if canonical_unit == MG_M3:
        return ug_m3 / 1000.0, MG_M3
    return ug_m3, UG_M3
