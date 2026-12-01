#!/usr/bin/env python3
"""Plot held-out insulin predictions from a detailed carb-input run log."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

cache_root = Path(tempfile.gettempdir()) / "aztid-plot-cache"
cache_root.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(cache_root))
os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


WITH = "#1769aa"
WITHOUT = "#db6b36"
LINEAR = "#41865e"
CLOCK = "#8b739d"
ACTUAL = "#222222"


def values(day: dict, key: str) -> np.ndarray:
    return np.asarray(day[key], dtype=float)


def rmse(prediction: np.ndarray, actual: np.ndarray) -> float:
    valid = np.isfinite(actual)
    return float(np.sqrt(np.mean((prediction[valid] - actual[valid]) ** 2)))


def plot_day(day: dict, summary: dict, output: Path) -> None:
    hours_cgm = np.arange(288) / 12
    hours_bin = np.arange(48) / 2
    hours_mid = hours_bin + 0.25
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True,
                             gridspec_kw={"height_ratios": [1.1, 0.7, 1.2, 1.1]})
    fig.suptitle(f"Subject {summary['patient']} · held-out {day['date']} · seed {summary['seed']}",
                 fontsize=15, fontweight="bold")

    axes[0].plot(hours_cgm, values(day, "cgm_mg_dl_5min"), color=ACTUAL, lw=1.4)
    axes[0].set_ylabel("CGM\nmg/dL")
    axes[0].set_ylim(bottom=0)

    axes[1].bar(hours_bin, values(day, "carbs_g_30min"), width=0.46,
                align="edge", color=LINEAR, alpha=0.85)
    axes[1].set_ylabel("Logged carbs\ng / 30 min")

    axes[2].bar(hours_bin, values(day, "bolus_actual_u_30min"), width=0.46,
                align="edge", color=ACTUAL, alpha=0.55, label="Recorded bolus")
    axes[2].plot(hours_mid, values(day, "bolus_with_carbs_u_30min"),
                 color=WITH, lw=1.8, label="CGM + carbs network")
    axes[2].plot(hours_mid, values(day, "bolus_without_carbs_u_30min"),
                 color=WITHOUT, lw=1.4, label="CGM-only ablation")
    axes[2].set_ylabel("Bolus\nU / 30 min")
    axes[2].legend(loc="upper left", ncol=3, fontsize=9, frameon=False)

    for key, label, color, width in (
        ("basal_actual_u_per_hour", "Recorded basal", ACTUAL, 2.0),
        ("basal_with_carbs_u_per_hour", "CGM + carbs network", WITH, 1.8),
        ("basal_without_carbs_u_per_hour", "CGM-only ablation", WITHOUT, 1.4),
    ):
        rate = values(day, key)
        axes[3].step(np.arange(49) / 2, np.r_[rate, rate[-1]], where="post",
                     label=label, color=color, lw=width)
    axes[3].set_ylabel("Basal rate\nU/hour")
    axes[3].set_xlabel("Local clock hour")
    axes[3].legend(loc="upper right", ncol=3, fontsize=9, frameon=False)

    for ax in axes:
        ax.set_xlim(0, 24)
        ax.grid(axis="y", color="#dddddd", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xticks(np.arange(0, 25, 2))
    fig.text(0.5, 0.012, "Predictions can use the whole day's CGM and logged carbs; retrospective analysis.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.025, 1, 0.96))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_test_days(days: list[dict], summary: dict, output: Path) -> None:
    labels = [day["date"][5:] for day in days]
    bolus_methods = [
        ("CGM + carbs", "bolus_with_carbs_u_30min", WITH),
        ("CGM only", "bolus_without_carbs_u_30min", WITHOUT),
        ("Carb linear", "bolus_linear_u_30min", LINEAR),
        ("Clock profile", "bolus_clock_u_30min", CLOCK),
    ]
    basal_methods = [
        ("CGM + carbs", "basal_with_carbs_u_per_hour", WITH),
        ("CGM only", "basal_without_carbs_u_per_hour", WITHOUT),
        ("Clock profile", "basal_clock_u_per_hour", CLOCK),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(f"Subject {summary['patient']} · error on each held-out day · seed {summary['seed']}",
                 fontsize=15, fontweight="bold")
    x = np.arange(len(days))
    for ax, methods, actual_key, ylabel in (
        (axes[0], bolus_methods, "bolus_actual_u_30min", "Bolus RMSE (U / 30 min)"),
        (axes[1], basal_methods, "basal_actual_u_per_hour", "Basal RMSE (U/hour)"),
    ):
        width = 0.18 if len(methods) == 4 else 0.23
        for index, (name, key, color) in enumerate(methods):
            errors = [rmse(values(day, key), values(day, actual_key)) for day in days]
            offset = (index - (len(methods) - 1) / 2) * width
            ax.bar(x + offset, errors, width=width, color=color, label=name)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#dddddd", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=len(bolus_methods), fontsize=10, frameon=False)
    axes[-1].set_xticks(x, labels)
    axes[-1].set_xlabel(f"Test day ({days[0]['date'][:4]})")
    fig.text(0.5, 0.012, "RMSE is computed from 48 half-hour bins per day; missing basal labels are excluded.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.025, 1, 0.89))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-log", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    parser.add_argument("--day", default=None, help="Held-out YYYY-MM-DD; defaults to middle test day")
    args = parser.parse_args()
    log = json.loads(args.run_log.read_text())
    summary, days = log["summary"], log["test_days"]
    if summary.get("schema_version") != 1 or not days:
        raise ValueError("Expected a schema-version-1 run log with test_days")
    day = next((item for item in days if item["date"] == args.day), None) if args.day else days[len(days) // 2]
    if day is None:
        raise ValueError(f"{args.day} is not a held-out day in the run log")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    day_path = args.output_dir / f"subject{summary['patient']}_cgm_carbs_{day['date']}.png"
    test_path = args.output_dir / f"subject{summary['patient']}_cgm_carbs_test_rmse.png"
    plot_day(day, summary, day_path)
    plot_test_days(days, summary, test_path)
    print(day_path)
    print(test_path)


if __name__ == "__main__":
    main()
