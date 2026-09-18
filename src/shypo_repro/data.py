from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .config import BOOLEAN_COLUMNS, HORIZONS, PREDICTORS, PRIMARY_COVARIATES, SEGMENTS


IDENTIFIER_COLUMNS = ("participant_id", "study", "horizon", "segment")
OUTCOME_COLUMNS = ("sh_any", "sh_day", "sh_night", "sh_unknown_time", "sh_event_count")
DESCRIPTIVE_COLUMNS = ("n_cgm_values", "diabetes_duration")
REQUIRED_COLUMNS = set(
    IDENTIFIER_COLUMNS
    + OUTCOME_COLUMNS
    + DESCRIPTIVE_COLUMNS
    + PRIMARY_COVARIATES
    + PREDICTORS
)

EQUAL_DURATION_REQUIRED_COLUMNS = {
    "participant_id",
    "study",
    "horizon",
    "segment",
    "n_cgm_values",
    "pct_time_below_3_0",
    "sh_any",
    *PRIMARY_COVARIATES,
}
EQUAL_DURATION_SEGMENTS = {
    "night_00_06",
    "day_06_12",
    "day_12_18",
    "day_18_24",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_analysis_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, dtype={"participant_id": str, "study": str, "sex": str})
    missing = sorted(REQUIRED_COLUMNS - set(data.columns))
    if missing:
        raise ValueError(
            f"Analysis data are missing required columns: {', '.join(missing)}"
        )

    unknown_horizons = sorted(set(data["horizon"].dropna()) - set(HORIZONS))
    unknown_segments = sorted(set(data["segment"].dropna()) - set(SEGMENTS))
    if unknown_horizons:
        raise ValueError(f"Unexpected horizon values: {unknown_horizons}")
    if unknown_segments:
        raise ValueError(f"Unexpected segment values: {unknown_segments}")

    for column in BOOLEAN_COLUMNS:
        values = data[column]
        if values.dtype == bool:
            continue
        normalised = values.astype(str).str.lower().map({"true": True, "false": False})
        if normalised.isna().any():
            raise ValueError(f"Column {column} contains values other than True/False")
        data[column] = normalised.astype(bool)

    duplicates = data.duplicated(["participant_id", "horizon", "segment"])
    if duplicates.any():
        raise ValueError(
            "Analysis data contain duplicate participant-horizon-segment rows"
        )
    return data


def load_equal_duration_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, dtype={"participant_id": str, "study": str, "sex": str})
    missing = sorted(EQUAL_DURATION_REQUIRED_COLUMNS - set(data.columns))
    if missing:
        raise ValueError(
            f"Equal-duration data are missing required columns: {', '.join(missing)}"
        )
    unknown_horizons = sorted(set(data["horizon"].dropna()) - set(HORIZONS))
    unknown_segments = sorted(
        set(data["segment"].dropna()) - EQUAL_DURATION_SEGMENTS
    )
    if unknown_horizons:
        raise ValueError(f"Unexpected equal-duration horizon values: {unknown_horizons}")
    if unknown_segments:
        raise ValueError(f"Unexpected equal-duration segment values: {unknown_segments}")
    normalised = data["sh_any"].astype(str).str.lower().map(
        {"true": True, "false": False}
    )
    if normalised.isna().any():
        raise ValueError("Equal-duration sh_any contains values other than True/False")
    data["sh_any"] = normalised.astype(bool)
    if data.duplicated(["participant_id", "horizon", "segment"]).any():
        raise ValueError(
            "Equal-duration data contain duplicate participant-horizon-segment rows"
        )
    return data


def horizon_data(
    data: pd.DataFrame,
    horizon: str,
    segment: str | None = None,
) -> pd.DataFrame:
    selected = data[data["horizon"].eq(horizon)].copy()
    if segment is not None:
        selected = selected[selected["segment"].eq(segment)].copy()
    return selected


def validate_expected_counts(data: pd.DataFrame) -> None:
    expected = {
        "whole_study": (1407, 50),
        "four_week": (1400, 43),
        "two_week": (1395, 38),
        "one_week": (1392, 35),
    }
    for horizon, (expected_n, expected_cases) in expected.items():
        selected = horizon_data(data, horizon, "overall")
        observed = (len(selected), int(selected["sh_any"].sum()))
        if observed != (expected_n, expected_cases):
            raise ValueError(
                f"Unexpected {horizon} sample: observed n/cases={observed}; "
                f"expected {(expected_n, expected_cases)}"
            )
