from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from .config import (
    HORIZONS,
    KEY_SENSITIVITY_METRICS,
    PHYSIOLOGICAL_PREDICTORS,
    PREDICTOR_LABELS,
    PRIMARY_COVARIATES,
)
from .data import horizon_data
from .models import (
    coefficient_row,
    fit_day_night_contrasts,
    fit_equal_duration_contrasts,
    fit_model,
    fit_model_comparisons,
    fit_primary_models,
    fit_timed_outcome_models,
)


def p_value_text(value: float) -> str:
    if pd.isna(value):
        return ""
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def scale_tbr3_odds_ratios(primary_models: pd.DataFrame) -> pd.DataFrame:
    increment = 0.5
    rows = primary_models[
        primary_models["status"].eq("ok")
        & primary_models["predictor"].eq("pct_time_below_3_0")
    ].copy()
    for column in ("odds_ratio", "ci_low", "ci_high"):
        rows[f"{column}_per_increment"] = np.exp(np.log(rows[column]) * increment)
    rows["increment_percentage_points"] = increment
    rows["increment_minutes_per_day"] = increment / 100 * 24 * 60
    columns = [
        "horizon",
        "adjustment",
        "segment",
        "predictor",
        "increment_percentage_points",
        "increment_minutes_per_day",
        "n",
        "events",
        "non_events",
        "odds_ratio_per_increment",
        "ci_low_per_increment",
        "ci_high_per_increment",
        "p_value",
        "covariates",
    ]
    return rows[columns].sort_values(["horizon", "adjustment", "segment"])


def fit_completeness_sensitivity(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for horizon in HORIZONS:
        selected = horizon_data(data, horizon, "overall")
        for predictor in KEY_SENSITIVITY_METRICS:
            analyses = [("primary", selected, False)]
            if horizon != "whole_study":
                analyses.extend(
                    [
                        ("adjusted_for_completeness", selected, True),
                        (
                            "restricted_to_at_least_70pct_completeness",
                            selected[selected["data_completeness"] >= 0.70],
                            False,
                        ),
                    ]
                )
            for analysis_name, subset, include_completeness in analyses:
                covariates = list(PRIMARY_COVARIATES)
                if include_completeness:
                    covariates.append("data_completeness")
                try:
                    fitted, model_data = fit_model(
                        subset, (predictor,), covariates=tuple(covariates)
                    )
                    result = {
                        "n": int(fitted.nobs),
                        "events": int(model_data["outcome"].sum()),
                        **coefficient_row(fitted, f"Q('{predictor}')"),
                        "aic": float(fitted.aic),
                        "status": "ok",
                    }
                except Exception as exc:
                    result = {
                        "n": len(subset),
                        "events": int(subset["sh_any"].sum()),
                        "status": f"failed: {type(exc).__name__}: {exc}",
                    }
                rows.append(
                    {
                        "horizon": horizon,
                        "analysis": analysis_name,
                        "predictor": predictor,
                        **result,
                    }
                )
    return pd.DataFrame(rows)


def fit_leave_one_study_out(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for horizon in HORIZONS:
        selected = horizon_data(data, horizon, "overall")
        for omitted_study in sorted(selected["study"].dropna().unique()):
            subset = selected[selected["study"].ne(omitted_study)]
            for predictor in ("pct_time_below_3_0", "distance_below_3_0"):
                try:
                    fitted, model_data = fit_model(subset, (predictor,))
                    result = {
                        "n": int(fitted.nobs),
                        "events": int(model_data["outcome"].sum()),
                        **coefficient_row(fitted, f"Q('{predictor}')"),
                        "aic": float(fitted.aic),
                        "status": "ok",
                    }
                except Exception as exc:
                    result = {
                        "n": len(subset),
                        "events": int(subset["sh_any"].sum()),
                        "status": f"failed: {type(exc).__name__}: {exc}",
                    }
                rows.append(
                    {
                        "horizon": horizon,
                        "omitted_dataset": omitted_study,
                        "predictor": predictor,
                        **result,
                    }
                )
    return pd.DataFrame(rows)


def standardised_effects(
    data: pd.DataFrame, primary_models: pd.DataFrame
) -> pd.DataFrame:
    selected_models = primary_models[
        primary_models["adjustment"].eq("adjusted")
        & primary_models["segment"].eq("overall")
        & primary_models["status"].eq("ok")
        & primary_models["predictor"].isin(KEY_SENSITIVITY_METRICS)
    ]
    rows = []
    for _, result in selected_models.iterrows():
        predictor = result["predictor"]
        selected = horizon_data(data, result["horizon"], "overall")
        model_data = selected[[predictor, *PRIMARY_COVARIATES]].dropna()
        iqr = float(
            model_data[predictor].quantile(0.75) - model_data[predictor].quantile(0.25)
        )
        rows.append(
            {
                "horizon": result["horizon"],
                "predictor": predictor,
                "n": int(result["n"]),
                "events": int(result["events"]),
                "iqr": iqr,
                "odds_ratio_per_iqr": float(np.exp(np.log(result["odds_ratio"]) * iqr)),
                "ci_low_per_iqr": float(np.exp(np.log(result["ci_low"]) * iqr)),
                "ci_high_per_iqr": float(np.exp(np.log(result["ci_high"]) * iqr)),
                "p_value": float(result["p_value"]),
            }
        )
    return pd.DataFrame(rows)


def add_fdr(primary_models: pd.DataFrame) -> pd.DataFrame:
    selected = primary_models[
        primary_models["adjustment"].eq("adjusted")
        & primary_models["segment"].eq("overall")
        & primary_models["status"].eq("ok")
        & primary_models["predictor"].isin(PHYSIOLOGICAL_PREDICTORS)
    ].copy()
    selected["p_value_fdr"] = multipletests(selected["p_value"], method="fdr_bh")[1]
    return selected


def sample_flow(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for horizon in HORIZONS:
        selected = horizon_data(data, horizon, "overall")
        complete_covariates = selected[list(PRIMARY_COVARIATES)].notna().all(axis=1)
        rows.append(
            {
                "horizon": horizon,
                "participants": len(selected),
                "sh_participants": int(selected["sh_any"].sum()),
                "non_sh_participants": int((~selected["sh_any"]).sum()),
                "adjusted_model_participants": int(complete_covariates.sum()),
                "adjusted_model_sh_participants": int(
                    selected.loc[complete_covariates, "sh_any"].sum()
                ),
                "at_least_70pct_complete": int(
                    (selected["data_completeness"] >= 0.70).sum()
                ),
                "sh_at_least_70pct_complete": int(
                    selected.loc[selected["data_completeness"] >= 0.70, "sh_any"].sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def cohort_summary(data: pd.DataFrame) -> pd.DataFrame:
    whole = horizon_data(data, "whole_study", "overall")
    rows = [
        {"measure": "participants", "value": len(whole)},
        {"measure": "participants_with_sh", "value": int(whole["sh_any"].sum())},
        {"measure": "sh_events", "value": int(whole["sh_event_count"].sum())},
        {"measure": "daytime_sh_participants", "value": int(whole["sh_day"].sum())},
        {
            "measure": "night_time_sh_participants",
            "value": int(whole["sh_night"].sum()),
        },
        {
            "measure": "unknown_time_sh_participants",
            "value": int(whole["sh_unknown_time"].sum()),
        },
    ]
    rows.extend(
        {"measure": f"participants_{study}", "value": int(count)}
        for study, count in whole.groupby("study").size().items()
    )
    return pd.DataFrame(rows)


def pre_event_tbr_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Summarise overall TBR <3.0% for the three pre-event horizons."""
    rows = []
    for horizon in ("four_week", "two_week", "one_week"):
        selected = horizon_data(data, horizon, "overall")
        for sh_any, group in selected.groupby("sh_any", sort=False):
            values = group["pct_time_below_3_0"].dropna()
            rows.append(
                {
                    "horizon": horizon,
                    "group": "SH" if sh_any else "no_SH",
                    "n": int(len(values)),
                    "median": float(values.median()),
                    "q1": float(values.quantile(0.25)),
                    "q3": float(values.quantile(0.75)),
                }
            )
    return pd.DataFrame(rows)


def prepare_timed_plot_table(overall_timed: pd.DataFrame) -> pd.DataFrame:
    output = overall_timed.copy()
    output["predictor_label"] = output["predictor"].map(PREDICTOR_LABELS)
    output["p_value_text"] = output["p_value"].map(p_value_text)
    columns = [
        "horizon",
        "outcome",
        "predictor",
        "predictor_label",
        "n",
        "events",
        "non_events",
        "odds_ratio",
        "ci_low",
        "ci_high",
        "p_value",
        "p_value_text",
        "covariates",
        "status",
    ]
    return output[columns]


def run_all_analyses(
    data: pd.DataFrame,
    output_dir: Path,
    equal_duration_data: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    primary = fit_primary_models(data)
    single, combined, cv_models, cv_coefficients = fit_model_comparisons(data)
    contrasts = fit_day_night_contrasts(data)
    overall_timed, matched_timed = fit_timed_outcome_models(data)

    tables = {
        "logistic_horizon_results.csv": primary,
        "pct_time_below_3_0_or_per_0_5pp.csv": scale_tbr3_odds_ratios(primary),
        "single_metric_model_comparison.csv": single,
        "combined_metric_models.csv": combined,
        "cv_independence_model_comparison.csv": cv_models,
        "cv_independence_coefficients.csv": cv_coefficients,
        "day_night_direct_contrasts.csv": contrasts,
        "completeness_sensitivity_models.csv": fit_completeness_sensitivity(data),
        "leave_one_study_out_models.csv": fit_leave_one_study_out(data),
        "adjusted_overall_models_with_fdr.csv": add_fdr(primary),
        "standardized_or_per_iqr.csv": standardised_effects(data, primary),
        "matched_day_night_full_feature_models.csv": matched_timed,
        "overall_cgm_vs_timed_sh_full_feature_models.csv": prepare_timed_plot_table(
            overall_timed
        ),
        "sample_flow.csv": sample_flow(data),
        "cohort_summary.csv": cohort_summary(data),
        "pre_event_tbr_summary.csv": pre_event_tbr_summary(data),
    }
    if equal_duration_data is not None:
        tables["equal_duration_day_night_contrasts.csv"] = (
            fit_equal_duration_contrasts(equal_duration_data)
        )
    for filename, table in tables.items():
        table.to_csv(output_dir / filename, index=False)
    return tables
