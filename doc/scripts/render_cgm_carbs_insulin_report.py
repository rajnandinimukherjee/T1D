#!/usr/bin/env python3
"""Refresh the generated results section of the subject 8 Markdown report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


BEGIN = "<!-- BEGIN GENERATED SUBJECT 8 RESULTS -->"
END = "<!-- END GENERATED SUBJECT 8 RESULTS -->"


def render_results(summary: dict) -> str:
    if summary.get("patient") != 8 or summary.get("schema_version") != 1:
        raise ValueError("Expected a schema-version-1 subject 8 summary")
    splits = summary["split"]
    with_carbs = summary["with_carbs"]
    without = summary["without_carbs"]
    clock = summary["clock_profile_baseline"]
    linear = summary["carb_linear_bolus_baseline"]["test"]
    test = with_carbs["test"]
    bolus = "bolus_u_per_30min"
    basal = "basal_u_per_hour"
    bolus_reduction = 100 * (1 - test[bolus]["rmse"] / without["test"][bolus]["rmse"])
    change_description = (
        f"{bolus_reduction:.1f}% reduction" if bolus_reduction >= 0
        else f"{-bolus_reduction:.1f}% increase"
    )
    middle_day = splits["test"][len(splits["test"]) // 2]

    def row(label: str, scores: dict) -> str:
        return (
            f"| {label} | {scores[bolus]['rmse']:.3f} | "
            f"{scores[basal]['rmse']:.3f} | {scores[bolus]['event_f1']:.3f} |"
        )

    lines = [
        f"Latest run: **{summary['created_utc']}**, seed **{summary['seed']}**. "
        "The [run log](results/subject8_cgm_carbs_run_log.json) records the split, "
        "settings, and full metrics without patient time series.",
        "",
        "| Set | Dates | Days |",
        "|---|---|---:|",
    ]
    for name, dates in splits.items():
        lines.append(f"| {name.title()} | {dates[0]} to {dates[-1]} | {len(dates)} |")
    lines += [
        "",
        f"The best validation checkpoints were epoch **{with_carbs['best_epoch']}** "
        f"with carbs and epoch **{without['best_epoch']}** without carbs.",
        "",
        "### Held-out test metrics",
        "",
        "RMSE uses valid half-hour bins. Bolus event F1 requires at least "
        "0.5 U in the same bin, with no timing tolerance.",
        "",
        "| Method | Bolus RMSE (U/30 min) | Basal RMSE (U/hour) | Bolus event F1 |",
        "|---|---:|---:|---:|",
        row("CGM + logged carbs network", test),
        row("Same network, carbs set to zero", without["test"]),
        row("Clock profile", clock),
        row("Linear carbs to bolus¹", linear),
        "",
        "¹ The linear comparator uses the clock profile for basal rate.",
        "",
        f"Adding logged carbs changed bolus RMSE from "
        f"**{without['test'][bolus]['rmse']:.3f}** to **{test[bolus]['rmse']:.3f}** "
        f"U/30 min ({change_description}). Basal RMSE changed "
        f"from **{without['test'][basal]['rmse']:.3f}** to "
        f"**{test[basal]['rmse']:.3f}** U/hour. The linear carb fit reached "
        f"**{linear[bolus]['rmse']:.3f}** U/30 min bolus RMSE.",
        "",
        f"On the {test[bolus]['actual_event_bins']} recorded bolus event bins, "
        f"the carb-input network had precision **{test[bolus]['event_precision']:.3f}**, "
        f"recall **{test[bolus]['event_recall']:.3f}**, and "
        f"F1 **{test[bolus]['event_f1']:.3f}**. Its daily bolus total MAE "
        f"was **{test[bolus]['daily_total_mae']:.2f} U**, versus "
        f"**{linear[bolus]['daily_total_mae']:.2f} U** for the linear fit.",
        "",
        "| Split | Carb-input bolus RMSE (U/30 min) | Carb-input basal RMSE (U/hour) |",
        "|---|---:|---:|",
    ]
    for name in ("train", "validation", "test"):
        scores = with_carbs[name]
        lines.append(f"| {name.title()} | {scores[bolus]['rmse']:.3f} | {scores[basal]['rmse']:.3f} |")
    lines += [
        "",
        "### Figures from this run",
        "",
        f"The first figure shows the middle held-out day (**{middle_day}**): "
        "measured CGM, logged carbs, and recorded versus predicted insulin. "
        "The second shows RMSE for every held-out day.",
        "",
        "![Subject 8 held-out day: CGM, logged carbs, bolus and basal predictions]"
        "(figures/subject8_cgm_carbs_heldout_day.png)",
        "",
        "![Subject 8 bolus and basal RMSE for each held-out day]"
        "(figures/subject8_cgm_carbs_test_rmse.png)",
    ]
    return "\n".join(lines)


def update_report(report_path: Path, summary: dict) -> None:
    document = report_path.read_text()
    if document.count(BEGIN) != 1 or document.count(END) != 1:
        raise ValueError(f"{report_path} needs exactly one generated-results marker pair")
    start = document.index(BEGIN) + len(BEGIN)
    end = document.index(END)
    if end <= start:
        raise ValueError("Generated-results markers are out of order")
    updated = document[:start] + "\n\n" + render_results(summary) + "\n\n" + document[end:]
    report_path.write_text(updated)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=root / "doc/results/subject8_cgm_carbs_run_log.json")
    parser.add_argument("--report", type=Path, default=root / "doc/cgm_carbs_to_insulin_subject8.md")
    args = parser.parse_args()
    update_report(args.report, json.loads(args.summary.read_text()))
    print(args.report)


if __name__ == "__main__":
    main()
