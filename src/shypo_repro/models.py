from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from .config import (
    HORIZONS,
    PHYSIOLOGICAL_PREDICTORS,
    PREDICTORS,
    PRIMARY_COVARIATES,
    SEGMENTS,
)
from .data import horizon_data


def _formula(predictors: Sequence[str], covariates: Sequence[str]) -> str:
    terms = [f"Q('{predictor}')" for predictor in predictors]
    terms.extend(f"Q('{covariate}')" for covariate in covariates if covariate != "sex")
    if "sex" in covariates:
        terms.append("C(Q('sex'))")
    return "outcome ~ " + " + ".join(terms)


def fit_model(
    data: pd.DataFrame,
    predictors: Sequence[str],
    *,
    outcome: str = "sh_any",
    covariates: Sequence[str] = PRIMARY_COVARIATES,
):
    columns = [outcome, *predictors, *covariates]
    model_data = data[columns].dropna().copy()
    model_data["outcome"] = model_data[outcome].astype(int)
    fitted = smf.logit(_formula(predictors, covariates), data=model_data).fit(
        disp=False
    )
    return fitted, model_data


def coefficient_row(fitted, term: str) -> dict[str, float]:
    confidence = fitted.conf_int().loc[term]
    return {
        "odds_ratio": float(np.exp(fitted.params[term])),
        "ci_low": float(np.exp(confidence.iloc[0])),
        "ci_high": float(np.exp(confidence.iloc[1])),
        "p_value": float(fitted.pvalues[term]),
    }


def fit_primary_models(data: pd.DataFrame, min_events: int = 5) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for horizon in HORIZONS:
        for adjustment, requested_covariates in (
            ("unadjusted", ()),
            ("adjusted", PRIMARY_COVARIATES),
        ):
            for segment in SEGMENTS:
                segment_data = horizon_data(data, horizon, segment)
                segment_data["outcome"] = segment_data["sh_any"].astype(int)
                for predictor in PREDICTORS:
                    selected_covariates = list(requested_covariates)
                    base_columns = ["outcome", predictor]
                    while True:
                        model_data = segment_data[
                            base_columns + selected_covariates
                        ].dropna()
                        events = int(model_data["outcome"].sum())
                        non_events = int((model_data["outcome"] == 0).sum())
                        if (
                            len(model_data) >= 20
                            and events >= min_events
                            and non_events >= min_events
                        ):
                            break
                        if not selected_covariates:
                            break
                        missing = (
                            segment_data[selected_covariates]
                            .isna()
                            .sum()
                            .sort_values(ascending=False)
                        )
                        selected_covariates.remove(missing.index[0])

                    model_data = (
                        segment_data[base_columns + selected_covariates].dropna().copy()
                    )
                    events = int(model_data["outcome"].sum())
                    non_events = int((model_data["outcome"] == 0).sum())
                    base = {
                        "horizon": horizon,
                        "adjustment": adjustment,
                        "segment": segment,
                        "predictor": predictor,
                        "n": len(model_data),
                        "events": events,
                        "non_events": non_events,
                        "covariates": ",".join(selected_covariates),
                    }
                    if (
                        len(model_data) < 20
                        or events < min_events
                        or non_events < min_events
                    ):
                        rows.append(
                            {
                                **base,
                                "status": "skipped: insufficient events/non-events",
                            }
                        )
                        continue

                    try:
                        fitted = smf.logit(
                            _formula((predictor,), selected_covariates), data=model_data
                        ).fit(disp=False)
                        rows.append(
                            {
                                **base,
                                **coefficient_row(fitted, f"Q('{predictor}')"),
                                "aic": float(fitted.aic),
                                "status": "ok",
                            }
                        )
                    except Exception as exc:
                        rows.append(
                            {**base, "status": f"failed: {type(exc).__name__}: {exc}"}
                        )
    columns = [
        "horizon",
        "adjustment",
        "segment",
        "predictor",
        "n",
        "events",
        "non_events",
        "odds_ratio",
        "ci_low",
        "ci_high",
        "p_value",
        "aic",
        "status",
        "covariates",
    ]
    return pd.DataFrame(rows).reindex(columns=columns)


def model_performance(
    data: pd.DataFrame, predictors: Sequence[str]
) -> dict[str, object]:
    fitted, model_data = fit_model(data, predictors)
    return {
        "n": int(fitted.nobs),
        "events": int(model_data["outcome"].sum()),
        "aic": float(fitted.aic),
        "apparent_auc": float(
            roc_auc_score(model_data["outcome"], fitted.predict(model_data))
        ),
        "status": "ok",
    }


def fit_model_comparisons(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    single_predictors = (
        "pct_time_below_3_0",
        "lbgi",
        "distance_below_3_0",
        "cv_glucose",
    )
    single_rows = []
    for horizon in HORIZONS:
        selected = horizon_data(data, horizon, "overall")
        for predictor in single_predictors:
            result = model_performance(selected, (predictor,))
            single_rows.append({"horizon": horizon, "predictor": predictor, **result})
    single = pd.DataFrame(single_rows).drop(columns="status")

    combined_definitions = (
        ("pct_time_below_3_0_only", ("pct_time_below_3_0",)),
        ("lbgi_only", ("lbgi",)),
        ("pct_time_below_3_0_plus_lbgi", ("pct_time_below_3_0", "lbgi")),
    )
    combined_rows = []
    for horizon in HORIZONS:
        selected = horizon_data(data, horizon, "overall")
        for name, predictors in combined_definitions:
            combined_rows.append(
                {
                    "horizon": horizon,
                    "model": name,
                    "predictors": ",".join(predictors),
                    **model_performance(selected, predictors),
                }
            )
    combined = pd.DataFrame(combined_rows)

    cv_definitions = (
        ("tbr3_only", ("pct_time_below_3_0",)),
        ("distance3_only", ("distance_below_3_0",)),
        ("cv_only", ("cv_glucose",)),
        ("tbr3_plus_cv", ("pct_time_below_3_0", "cv_glucose")),
        ("distance3_plus_cv", ("distance_below_3_0", "cv_glucose")),
        ("tbr3_plus_distance3", ("pct_time_below_3_0", "distance_below_3_0")),
        (
            "tbr3_plus_distance3_plus_cv",
            ("pct_time_below_3_0", "distance_below_3_0", "cv_glucose"),
        ),
    )
    comparison_rows = []
    coefficient_rows = []
    for horizon in HORIZONS:
        selected = horizon_data(data, horizon, "overall")
        for name, predictors in cv_definitions:
            fitted, model_data = fit_model(selected, predictors)
            summary = {
                "n": int(fitted.nobs),
                "events": int(model_data["outcome"].sum()),
                "aic": float(fitted.aic),
                "apparent_auc": float(
                    roc_auc_score(model_data["outcome"], fitted.predict(model_data))
                ),
                "status": "ok",
            }
            comparison_rows.append(
                {
                    "horizon": horizon,
                    "model": name,
                    "predictors": ",".join(predictors),
                    **summary,
                }
            )
            for predictor in predictors:
                coefficient_rows.append(
                    {
                        "horizon": horizon,
                        "model": name,
                        "predictor": predictor,
                        **coefficient_row(fitted, f"Q('{predictor}')"),
                        **summary,
                    }
                )
    return (
        single,
        combined,
        pd.DataFrame(comparison_rows),
        pd.DataFrame(coefficient_rows),
    )


def fit_day_night_contrasts(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for horizon in HORIZONS:
        selected = horizon_data(data, horizon)
        for predictor in ("pct_time_below_3_0", "episodes_below_3_0"):
            wide = (
                selected.pivot_table(
                    index="participant_id",
                    columns="segment",
                    values=predictor,
                    aggfunc="first",
                )
                .reset_index()
                .rename(columns={"day": "day_value", "night": "night_value"})
            )
            base = selected[selected["segment"].eq("overall")][
                ["participant_id", "sh_any", *PRIMARY_COVARIATES]
            ].drop_duplicates("participant_id")
            model_data = base.merge(wide, on="participant_id", how="inner")
            model_data["outcome"] = model_data["sh_any"].astype(int)
            model_data = model_data[
                ["outcome", "day_value", "night_value", *PRIMARY_COVARIATES]
            ].dropna()
            fitted = smf.logit(
                "outcome ~ day_value + night_value + age + bmi + baseline_hba1c + C(sex)",
                data=model_data,
            ).fit(disp=False)
            contrast = fitted.params["day_value"] - fitted.params["night_value"]
            covariance = fitted.cov_params()
            variance = (
                covariance.loc["day_value", "day_value"]
                + covariance.loc["night_value", "night_value"]
                - 2 * covariance.loc["day_value", "night_value"]
            )
            rows.append(
                {
                    "horizon": horizon,
                    "predictor": predictor,
                    "n": int(fitted.nobs),
                    "events": int(model_data["outcome"].sum()),
                    "or_day_adjusted_together": float(
                        np.exp(fitted.params["day_value"])
                    ),
                    "or_night_adjusted_together": float(
                        np.exp(fitted.params["night_value"])
                    ),
                    "or_day_vs_night_ratio": float(np.exp(contrast)),
                    "contrast_p": float(2 * norm.sf(abs(contrast / np.sqrt(variance)))),
                    "day_p": float(fitted.pvalues["day_value"]),
                    "night_p": float(fitted.pvalues["night_value"]),
                    "day_night_corr": float(
                        model_data[["day_value", "night_value"]].corr().iloc[0, 1]
                    ),
                }
            )
    return pd.DataFrame(rows)


def fit_equal_duration_contrasts(data: pd.DataFrame) -> pd.DataFrame:
    """Compare three six-hour daytime TBR blocks with midnight-06:00."""
    rows = []
    day_blocks = ("day_06_12", "day_12_18", "day_18_24")
    for horizon in HORIZONS:
        selected = data[data["horizon"].eq(horizon)]
        wide = selected.pivot(
            index="participant_id",
            columns="segment",
            values="pct_time_below_3_0",
        ).reset_index()
        base = selected[
            ["participant_id", "sh_any", *PRIMARY_COVARIATES]
        ].drop_duplicates("participant_id")
        for day_block in day_blocks:
            model_data = base.merge(wide, on="participant_id", how="inner")
            model_data = model_data[
                ["sh_any", day_block, "night_00_06", *PRIMARY_COVARIATES]
            ].dropna()
            model_data["outcome"] = model_data["sh_any"].astype(int)
            fitted = smf.logit(
                _formula((day_block, "night_00_06"), PRIMARY_COVARIATES),
                data=model_data,
            ).fit(disp=False)
            day_term = f"Q('{day_block}')"
            night_term = "Q('night_00_06')"
            contrast = fitted.params[day_term] - fitted.params[night_term]
            covariance = fitted.cov_params()
            variance = (
                covariance.loc[day_term, day_term]
                + covariance.loc[night_term, night_term]
                - 2 * covariance.loc[day_term, night_term]
            )
            rows.append(
                {
                    "horizon": horizon,
                    "day_block": day_block,
                    "night_block": "night_00_06",
                    "n": int(fitted.nobs),
                    "events": int(model_data["outcome"].sum()),
                    "or_day_adjusted_together": float(
                        np.exp(fitted.params[day_term])
                    ),
                    "or_night_adjusted_together": float(
                        np.exp(fitted.params[night_term])
                    ),
                    "or_day_vs_night_ratio": float(np.exp(contrast)),
                    "contrast_p": float(
                        2 * norm.sf(abs(contrast / np.sqrt(variance)))
                    ),
                    "day_p": float(fitted.pvalues[day_term]),
                    "night_p": float(fitted.pvalues[night_term]),
                    "day_night_corr": float(
                        model_data[[day_block, "night_00_06"]].corr().iloc[0, 1]
                    ),
                }
            )
    return pd.DataFrame(rows)


def fit_timed_outcome_models(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall_rows = []
    matched_rows = []
    for horizon in HORIZONS:
        overall = horizon_data(data, horizon, "overall")
        for outcome_name, outcome_column in (
            ("overall_sh", "sh_any"),
            ("day_sh", "sh_day"),
            ("night_sh", "sh_night"),
        ):
            outcome_data = overall.copy()
            if outcome_name in {"day_sh", "night_sh"}:
                outcome_data = outcome_data[~outcome_data["sh_unknown_time"]].copy()
            for predictor in PHYSIOLOGICAL_PREDICTORS:
                fitted, model_data = fit_model(
                    outcome_data, (predictor,), outcome=outcome_column
                )
                overall_rows.append(
                    {
                        "horizon": horizon,
                        "outcome": outcome_name,
                        "predictor": predictor,
                        "n": int(fitted.nobs),
                        "events": int(model_data["outcome"].sum()),
                        "non_events": int((model_data["outcome"] == 0).sum()),
                        "covariates": ",".join(PRIMARY_COVARIATES),
                        **coefficient_row(fitted, f"Q('{predictor}')"),
                        "aic": float(fitted.aic),
                        "status": "ok",
                    }
                )

        timed = horizon_data(data, horizon)
        timed = timed[~timed["sh_unknown_time"]].copy()
        for matched_group, segment, outcome_column in (
            ("day_cgm_day_sh", "day", "sh_day"),
            ("night_cgm_night_sh", "night", "sh_night"),
        ):
            segment_data = timed[timed["segment"].eq(segment)].copy()
            for predictor in PHYSIOLOGICAL_PREDICTORS:
                fitted, model_data = fit_model(
                    segment_data, (predictor,), outcome=outcome_column
                )
                matched_rows.append(
                    {
                        "horizon": horizon,
                        "matched_group": matched_group,
                        "segment": segment,
                        "outcome": (
                            "severe_hypo_day_any"
                            if outcome_column == "sh_day"
                            else "severe_hypo_night_any"
                        ),
                        "predictor": predictor,
                        "n": int(fitted.nobs),
                        "events": int(model_data["outcome"].sum()),
                        "non_events": int((model_data["outcome"] == 0).sum()),
                        "covariates": ",".join(PRIMARY_COVARIATES),
                        **coefficient_row(fitted, f"Q('{predictor}')"),
                        "aic": float(fitted.aic),
                        "status": "ok",
                    }
                )
    return pd.DataFrame(overall_rows), pd.DataFrame(matched_rows)
