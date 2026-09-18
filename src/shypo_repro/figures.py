from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .config import HORIZON_LABELS, HORIZONS, PHYSIOLOGICAL_PREDICTORS, PREDICTOR_LABELS


COLORS = {"overall": "#F3CDA5", "day": "#E63B12", "night": "#8C2D04"}


def _forest_grid(
    data: pd.DataFrame,
    *,
    grouping_column: str,
    groups: tuple[str, ...],
    labels: dict[str, str],
    colors: dict[str, str],
    output_path: Path,
) -> None:
    selected = data[
        data["status"].eq("ok") & data["predictor"].isin(PHYSIOLOGICAL_PREDICTORS)
    ].copy()
    selected = selected.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["odds_ratio", "ci_low", "ci_high"]
    )
    upper = selected["ci_high"].dropna()
    xmax = max(2.5, float(np.ceil(upper.max() * 10) / 10))
    y_positions = np.arange(len(PHYSIOLOGICAL_PREDICTORS))[::-1]
    y_lookup = dict(zip(PHYSIOLOGICAL_PREDICTORS, y_positions, strict=True))
    offsets = dict(zip(groups, np.linspace(0.24, -0.24, len(groups)), strict=True))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    figure, axes_grid = plt.subplots(2, 2, figsize=(7.1, 6.8), sharey=True)
    for axis, horizon in zip(axes_grid.ravel(), HORIZONS, strict=True):
        horizon_data = selected[selected["horizon"].eq(horizon)]
        for y in y_positions:
            axis.axhline(y, color="#C8C8C8", linestyle=(0, (5, 5)), linewidth=0.8)
        for _, row in horizon_data.iterrows():
            group = row[grouping_column]
            if group not in groups:
                continue
            y = y_lookup[row["predictor"]] + offsets[group]
            axis.hlines(
                y, max(0.0, row["ci_low"]), row["ci_high"], color="black", linewidth=1
            )
            axis.scatter(
                max(0.0, row["odds_ratio"]),
                y,
                s=24,
                color=colors[group],
                edgecolor="black",
                linewidth=0.45,
                zorder=3,
            )
        axis.axvline(1, color="#555555", linestyle=(0, (5, 4)), linewidth=1)
        axis.set_title(HORIZON_LABELS[horizon], fontweight="bold", fontsize=9)
        axis.set_xlim(0, xmax)
        axis.set_xlabel("Odds ratio")
        axis.spines[["top", "right"]].set_visible(False)

    for axis in (axes_grid[0, 0], axes_grid[1, 0]):
        axis.set_yticks(y_positions)
        axis.set_yticklabels(
            [PREDICTOR_LABELS[predictor] for predictor in PHYSIOLOGICAL_PREDICTORS],
            fontsize=7.3,
        )
        axis.set_ylabel("CGM-derived metric")

    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=5.5,
            markerfacecolor=colors[group],
            markeredgecolor="black",
            label=labels[group],
        )
        for group in groups
    ]
    figure.legend(handles=legend, loc="lower center", ncol=len(groups), frameon=False)
    figure.tight_layout(rect=(0, 0.055, 1, 1), h_pad=1.2, w_pad=0.8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def make_main_figures(tables: dict[str, pd.DataFrame], output_dir: Path) -> None:
    primary = tables["logistic_horizon_results.csv"]
    segments = primary[
        primary["adjustment"].eq("adjusted") & primary["segment"].isin(COLORS)
    ].copy()
    _forest_grid(
        segments,
        grouping_column="segment",
        groups=("overall", "day", "night"),
        labels={
            "overall": "Overall CGM -> any SH",
            "day": "Day CGM -> any SH",
            "night": "Night CGM -> any SH",
        },
        colors=COLORS,
        output_path=output_dir / "figure_1_cgm_segment_vs_any_sh.png",
    )

    matched = tables["matched_day_night_full_feature_models.csv"].copy()
    matched["plot_group"] = matched["matched_group"]
    _forest_grid(
        matched,
        grouping_column="plot_group",
        groups=("day_cgm_day_sh", "night_cgm_night_sh"),
        labels={
            "day_cgm_day_sh": "Day CGM -> day SH",
            "night_cgm_night_sh": "Night CGM -> night SH",
        },
        colors={"day_cgm_day_sh": COLORS["day"], "night_cgm_night_sh": COLORS["night"]},
        output_path=output_dir / "figure_2_matched_day_night.png",
    )


def make_sample_flow_figure(sample_flow: pd.DataFrame, output_path: Path) -> None:
    labels = [HORIZON_LABELS[value] for value in sample_flow["horizon"]]
    x = np.arange(len(labels))
    width = 0.34
    figure, axis = plt.subplots(figsize=(7.0, 4.2))
    axis.bar(
        x - width / 2,
        sample_flow["participants"],
        width,
        label="Analysis sample",
        color="#4C78A8",
    )
    axis.bar(
        x + width / 2,
        sample_flow["adjusted_model_participants"],
        width,
        label="Adjusted complete-case sample",
        color="#F58518",
    )
    axis.set_xticks(x, labels)
    axis.set_ylabel("Participants")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)
