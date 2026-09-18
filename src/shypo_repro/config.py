from __future__ import annotations


HORIZONS = ("whole_study", "four_week", "two_week", "one_week")
HORIZON_LABELS = {
    "whole_study": "Whole study",
    "four_week": "28-day",
    "two_week": "14-day",
    "one_week": "7-day",
}

SEGMENTS = ("overall", "day", "night")
SEGMENT_LABELS = {
    "overall": "Overall CGM -> any SH",
    "day": "Day CGM -> any SH",
    "night": "Night CGM -> any SH",
}

PRIMARY_COVARIATES = ("age", "sex", "bmi", "baseline_hba1c")

PREDICTORS = (
    "pct_time_below_3_9",
    "pct_time_below_3_0",
    "tir_3_9_10_0",
    "titr_3_9_7_8",
    "cv_glucose",
    "episodes_below_3_9",
    "episodes_below_3_0",
    "distance_below_3_9",
    "distance_below_3_0",
    "lbgi",
    "adrr",
    "gri",
    "data_completeness",
    "data_missingness",
)

PHYSIOLOGICAL_PREDICTORS = tuple(
    predictor
    for predictor in PREDICTORS
    if predictor not in {"data_completeness", "data_missingness"}
)

KEY_SENSITIVITY_METRICS = (
    "pct_time_below_3_9",
    "pct_time_below_3_0",
    "cv_glucose",
    "episodes_below_3_0",
    "distance_below_3_0",
    "lbgi",
)

PREDICTOR_LABELS = {
    "pct_time_below_3_9": "TBR <3.9 mmol/L, %",
    "pct_time_below_3_0": "TBR <3.0 mmol/L, %",
    "tir_3_9_10_0": "TIR 3.9-10.0 mmol/L, %",
    "titr_3_9_7_8": "TITR 3.9-7.8 mmol/L, %",
    "cv_glucose": "CV glucose, %",
    "episodes_below_3_9": "Episodes <3.9 mmol/L, n",
    "episodes_below_3_0": "Episodes <3.0 mmol/L, n",
    "distance_below_3_9": "Distance <3.9 mmol/L, mmol/L x h",
    "distance_below_3_0": "Distance <3.0 mmol/L, mmol/L x h",
    "lbgi": "LBGI",
    "adrr": "ADRR",
    "gri": "GRI",
    "data_completeness": "CGM completeness",
    "data_missingness": "CGM missingness",
}

BOOLEAN_COLUMNS = (
    "sh_any",
    "sh_day",
    "sh_night",
    "sh_unknown_time",
)
