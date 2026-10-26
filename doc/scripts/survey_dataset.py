"""Dataset-level survey feeding the numbers quoted in the LaTeX write-up.

Run from the repository root:

    python3 doc/scripts/survey_dataset.py

Writes ``doc/figures/survey.json`` so the prose and the figures quote the same
numbers, and prints a human-readable summary.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cbg_model_analysis import WindowSelection, extract_windows  # noqa: E402
from patient_data import load_patient_data  # noqa: E402

N_SUBJECTS = 25


def summarise_subject(patient: int) -> dict | None:
    try:
        data = load_patient_data(ROOT, patient)
    except (FileNotFoundError, ValueError) as error:
        print(f"  Subject {patient}: skipped ({error})")
        return None

    times = data["EventDateTime"]
    gaps = times.diff().dt.total_seconds().div(60.0).dropna()
    carbs = pd.to_numeric(data.get("CarbSize"), errors="coerce")
    bolus = pd.to_numeric(data.get("TotalBolusInsulinDelivered"), errors="coerce")
    is_auto = data["bolus_is_automatic"].to_numpy(dtype=bool)

    meal_mask = carbs.notna() & (carbs > 0)
    bolus_mask = bolus.notna() & (bolus > 0)
    user_bolus_mask = bolus_mask & ~is_auto
    auto_bolus_mask = bolus_mask & is_auto

    # Carb/bolus correlation over meal rows: how collinear the two inputs are.
    paired = pd.DataFrame(
        {"carbs": carbs[meal_mask], "bolus": bolus[meal_mask].fillna(0.0)}
    ).dropna()
    correlation = (
        float(paired["carbs"].corr(paired["bolus"]))
        if len(paired) > 2 and paired["bolus"].std() > 0
        else float("nan")
    )

    windows = extract_windows(data, WindowSelection())
    meal_windows = [w for w in windows if w.anchor_kind == "meal"]
    correction_windows = [w for w in windows if w.anchor_kind == "correction"]
    quiet_windows = [w for w in windows if w.anchor_kind == "quiet"]

    days = data["date"].nunique()
    basal_rate = data["basal_rate_units_per_hour"]

    return {
        "patient": patient,
        "n_rows": int(len(data)),
        "n_days": int(days),
        "first_day": str(times.min().date()),
        "last_day": str(times.max().date()),
        "median_gap_minutes": float(gaps.median()) if len(gaps) else float("nan"),
        "frac_gaps_at_5min": float(np.mean(np.abs(gaps - 5.0) < 1.0)) if len(gaps) else float("nan"),
        "cgm_mean": float(data["CGM"].mean()),
        "cgm_sd": float(data["CGM"].std()),
        "cgm_min": float(data["CGM"].min()),
        "cgm_max": float(data["CGM"].max()),
        "time_in_range": float(np.mean((data["CGM"] >= 70) & (data["CGM"] <= 180))),
        "time_above_180": float(np.mean(data["CGM"] > 180)),
        "time_below_70": float(np.mean(data["CGM"] < 70)),
        "n_carb_entries": int(meal_mask.sum()),
        "carb_median_g": float(carbs[meal_mask].median()) if meal_mask.any() else float("nan"),
        "carb_iqr_g": (
            [float(carbs[meal_mask].quantile(0.25)), float(carbs[meal_mask].quantile(0.75))]
            if meal_mask.any()
            else [float("nan"), float("nan")]
        ),
        "carbs_per_day": float(meal_mask.sum() / days) if days else float("nan"),
        "n_user_boluses": int(user_bolus_mask.sum()),
        "n_auto_boluses": int(auto_bolus_mask.sum()),
        "user_bolus_median_u": (
            float(bolus[user_bolus_mask].median()) if user_bolus_mask.any() else float("nan")
        ),
        "total_user_bolus_u": float(bolus[user_bolus_mask].sum()),
        "total_auto_bolus_u": float(bolus[auto_bolus_mask].sum()),
        "total_basal_u": float(data["basal_units_delivered"].sum()),
        "tdd_u_per_day": float(
            (bolus[bolus_mask].sum() + data["basal_units_delivered"].sum()) / days
        )
        if days
        else float("nan"),
        "basal_rate_recorded_frac": float(basal_rate.notna().mean()),
        "basal_rate_median": float(basal_rate.median(skipna=True)),
        "carb_bolus_corr": correlation,
        "n_windows": len(windows),
        "n_meal_windows": len(meal_windows),
        "n_correction_windows": len(correction_windows),
        "n_quiet_windows": len(quiet_windows),
        "n_window_points": int(sum(w.n_points for w in windows)),
    }


def main() -> None:
    print("Surveying AZT1D subjects...")
    rows = [s for p in range(1, N_SUBJECTS + 1) if (s := summarise_subject(p))]
    frame = pd.DataFrame(rows)

    def span(column: str, fmt: str = "{:.1f}") -> str:
        values = frame[column].dropna()
        return f"{fmt.format(values.min())}--{fmt.format(values.max())}"

    totals = {
        "n_subjects": int(len(frame)),
        "total_rows": int(frame["n_rows"].sum()),
        "total_days": int(frame["n_days"].sum()),
        "days_range": [int(frame["n_days"].min()), int(frame["n_days"].max())],
        "days_median": float(frame["n_days"].median()),
        "total_carb_entries": int(frame["n_carb_entries"].sum()),
        "total_user_boluses": int(frame["n_user_boluses"].sum()),
        "total_auto_boluses": int(frame["n_auto_boluses"].sum()),
        "total_windows": int(frame["n_windows"].sum()),
        "total_meal_windows": int(frame["n_meal_windows"].sum()),
        "total_correction_windows": int(frame["n_correction_windows"].sum()),
        "total_quiet_windows": int(frame["n_quiet_windows"].sum()),
        "quiet_range": [int(frame["n_quiet_windows"].min()), int(frame["n_quiet_windows"].max())],
        "total_window_points": int(frame["n_window_points"].sum()),
        "cgm_mean_range": [float(frame["cgm_mean"].min()), float(frame["cgm_mean"].max())],
        "tir_range": [float(frame["time_in_range"].min()), float(frame["time_in_range"].max())],
        "tir_median": float(frame["time_in_range"].median()),
        "corr_range": [
            float(frame["carb_bolus_corr"].min()),
            float(frame["carb_bolus_corr"].max()),
        ],
        "corr_median": float(frame["carb_bolus_corr"].median()),
        "basal_recorded_range": [
            float(frame["basal_rate_recorded_frac"].min()),
            float(frame["basal_rate_recorded_frac"].max()),
        ],
        "tdd_range": [float(frame["tdd_u_per_day"].min()), float(frame["tdd_u_per_day"].max())],
        "frac_gaps_at_5min_median": float(frame["frac_gaps_at_5min"].median()),
        "subjects_without_carbs": sorted(
            frame.loc[frame["n_carb_entries"] == 0, "patient"].astype(int).tolist()
        ),
        "subjects_without_windows": sorted(
            frame.loc[frame["n_windows"] == 0, "patient"].astype(int).tolist()
        ),
    }

    out_dir = ROOT / "doc" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "survey.json").write_text(
        json.dumps({"per_subject": rows, "totals": totals}, indent=2)
    )
    frame.to_csv(out_dir / "survey_per_subject.csv", index=False)

    print("\n=== Totals ===")
    for key, value in totals.items():
        print(f"  {key}: {value}")
    print("\n=== Spans across subjects ===")
    print(f"  days per subject      : {span('n_days', '{:.0f}')}")
    print(f"  mean CGM (mg/dL)      : {span('cgm_mean')}")
    print(f"  time in range 70-180  : {span('time_in_range', '{:.2f}')}")
    print(f"  carb entries per day  : {span('carbs_per_day', '{:.2f}')}")
    print(f"  TDD (U/day)           : {span('tdd_u_per_day')}")
    print(f"  corr(carbs, bolus)    : {span('carb_bolus_corr', '{:.2f}')}")
    print(f"  meal windows          : {span('n_meal_windows', '{:.0f}')}")
    print(f"  correction windows    : {span('n_correction_windows', '{:.0f}')}")
    print(f"  quiet windows         : {span('n_quiet_windows', '{:.0f}')}")
    print(f"\nWrote {out_dir / 'survey.json'}")


if __name__ == "__main__":
    main()
