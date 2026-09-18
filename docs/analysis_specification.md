# Analysis specification

## Study population and outcome

The pooled analysis uses participants with eligible CGM data from CITY, FLAIR, WISDM, IOBP2, REPLACE-BG, DCLP3 and DCLP5.

Severe hypoglycaemia is defined as an episode requiring assistance from another person for active treatment. The primary binary outcome is at least one SH event during the relevant study follow-up. Event timing is also classified as daytime, night-time or unknown where the source record allows this.

## Prediction horizons

Four CGM horizons are analysed:

| Code | Definition |
|---|---|
| `whole_study` | All eligible CGM during study follow-up |
| `four_week` | Up to 28 days before SH or the end of observed CGM |
| `two_week` | Up to 14 days before SH or the end of observed CGM |
| `one_week` | Up to 7 days before SH or the end of observed CGM |

For a participant with SH, the pre-event window is anchored to the earliest SH event that has usable CGM at that horizon. That anchor can be a different event at different horizons, because an earlier event may have no CGM nearby. Participants without SH contribute their final observed window of the same length. Nothing is imputed, so a participant may appear at one horizon and be absent from another — which is why the sample shrinks as the window shortens.

## Day and night

Daytime is 06:00 to midnight and night-time is midnight to 06:00. Overall, daytime and night-time CGM summaries are calculated separately. The primary day/night analyses use each CGM segment to predict any SH event. Exploratory matched analyses use daytime CGM to predict daytime SH and night-time CGM to predict night-time SH.

## CGM processing

Glucose values were analysed at their available numerical precision and expressed in mmol/L. Exact duplicate timestamps were removed. Overlapping DCLP5 streams were consolidated into 5-minute bins. Time gaps longer than 10 minutes were not bridged: they terminated hypoglycaemic episodes and contributed no trapezoid to distance-below-threshold calculations.

LBGI is the mean Kovatchev low-risk contribution across all valid readings. Readings with a non-negative transformed glucose value contribute zero to that mean. A segment with no valid CGM is coded missing for every physiological metric, including episode counts and distance below threshold; a measured segment with no qualifying event is coded zero.

Episodes below 3.9 or 3.0 mmol/L require at least 15 minutes of consecutive eligible observations. Distance below a threshold is the trapezoidal time integral of the glucose deficit:

```text
distance below threshold = integral max(threshold - glucose(t), 0) dt
```

It is reported in mmol/L x hours, and it picks up depth as well as duration — a long shallow excursion and a brief deep one can give the same value. CGM completeness is the proportion of expected observations actually present over the period, and missingness is `1 - completeness`.

## CGM predictors

- percentage time below 3.9 mmol/L
- percentage time below 3.0 mmol/L
- percentage time in range 3.9-10.0 mmol/L
- percentage time in tight range 3.9-7.8 mmol/L
- glucose coefficient of variation, expressed as a percentage
- number of episodes below 3.9 mmol/L lasting at least 15 minutes
- number of episodes below 3.0 mmol/L lasting at least 15 minutes
- distance below 3.9 mmol/L
- distance below 3.0 mmol/L
- low blood glucose index (LBGI)
- average daily risk range (ADRR)
- glycaemia risk index (GRI)
- CGM completeness and missingness

Odds ratios use one unit of the original metric: one percentage point for percentage metrics and glucose CV, one episode for counts, one mmol/L x hour for distance, and one index point for LBGI, ADRR and GRI. Time below 3.0 mmol/L is also reported per 0.5 percentage-point increase for clinical interpretation.

## Statistical models

Each CGM predictor is fitted separately in a logistic regression model:

```text
logit[P(SH)] = intercept + beta * CGM metric
```

The adjusted model is:

```text
logit[P(SH)] = intercept + beta * CGM metric
               + age + sex + BMI + baseline HbA1c
```

Complete-case adjustment is used; the physiological CGM metrics are not entered together in the primary model. If a covariate is constant in the available model sample it is omitted from that fit. Reported estimates include odds ratios, Wald 95% confidence intervals, two-sided Wald p values, sample size, number of SH cases and Akaike information criterion.

Direct day/night contrast models enter the daytime and night-time versions of the same metric together. The reported ratio is `OR_day / OR_night`, with its Wald confidence interval and p value testing equality of the two coefficients.

Because the main daytime period is three times as long as the night-time period, an equal-duration sensitivity analysis divides the day into 06:00–12:00, 12:00–18:00 and 18:00–midnight blocks. Each six-hour daytime TBR <3.0% block is entered with the midnight–06:00 block in an adjusted model, and the two coefficients are contrasted. Across the four horizons and three daytime blocks, the contrast p values range from 0.087 to 0.887.

Apparent AUC is calculated from predictions in the fitted sample. These estimates do not use cross-validation or external validation and should not be interpreted as validated predictive performance.

## Sensitivity analyses

Two of these address CGM data quality: adding completeness as a covariate, and restricting to participants with at least 70% completeness. Leave-one-study-out models drop each contributing study in turn. Benjamini-Hochberg correction is applied across the primary adjusted models, and odds ratios are additionally reported per within-analysis interquartile range so that metrics on different scales can be compared.

The remaining analyses separate glucose variability from hypoglycaemia exposure (CV-only, hypoglycaemia-metric-only and combined models), and examine event timing: overall CGM against daytime or night-time SH, then daytime CGM against daytime SH and night-time CGM against night-time SH. The equal-duration comparison described above checks that differing clock-period lengths do not explain the day/night findings.

All of these inherit the same constraints as the primary models. With so few SH cases, complete-case adjustment, and no external validation, the multivariable estimates and the apparent AUCs should be read as descriptive rather than as predictive performance.
