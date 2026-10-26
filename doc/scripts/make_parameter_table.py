"""Emit the per-subject parameter table as a LaTeX fragment.

Generated rather than hand-written so the table cannot drift from the shipped
fit.  Writes ``doc/figures/parameter_table.tex``, which the document includes.

Run from the repository root, after the 25-subject fit:

    python3 doc/scripts/make_parameter_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "doc" / "figures"
STORE = ROOT / "Optimized CBG Model Parameters"
sys.path.insert(0, str(ROOT))

from cbg_parameter_fitting import FIT_SCHEMA_VERSION  # noqa: E402

# Imported rather than restated, so the check cannot drift from the writer.
REQUIRED_SCHEMA = FIT_SCHEMA_VERSION


def subject_record(patient: int) -> dict | None:
    """Per-subject JSON from the tracked parameter store.

    A record at the wrong schema version is treated as absent rather than
    read: the fields this table needs were added in schema 2 and their
    meaning changed in schema 3, and a silent partial read is worse than a
    dash.
    """
    path = STORE / f"Subject {patient}.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    return record if record.get("schema_version") == REQUIRED_SCHEMA else None


def fmt(value: float | None, places: int = 2, dash: str = "--") -> str:
    if value is None:
        return dash
    return f"{value:.{places}f}"


def gain_cell(value: float | None, error: float | None) -> str:
    """A gain with its standard error, so precision is visible at a glance."""
    if value is None:
        return "--"
    if error is None:
        return f"{value:.2f}"
    return f"{value:.2f}\\,\\tiny$\\pm${error:.2f}"


def main() -> None:
    summary = json.loads((STORE / "fit_summary.json").read_text())
    lines: list[str] = []
    missing_detail: list[int] = []

    # Read off the run that produced the store rather than hard-coded, so the
    # caption cannot claim shapes the table's gains were not fitted under.
    shapes = (summary.get("settings") or {}).get("response_shapes") or {}
    carb_peak = f"{shapes.get('food_peak_minutes', float('nan')):.0f}"
    insulin_peak = f"{shapes.get('insulin_peak_minutes', float('nan')):.0f}"
    if shapes.get("source") != "literature":
        raise SystemExit(
            "the store was produced with --fit-shapes, so the peak times vary "
            "by subject and the caption this script writes would be wrong; "
            "re-run fit_cbg_model_parameters.py without it."
        )

    for entry in summary["subjects"]:
        patient = entry["patient"]
        detail = subject_record(patient)
        identifiability = entry.get("identifiability") or {}
        errors = identifiability.get("gain_standard_errors") or {}
        unidentified = set()
        parameters: dict = {}
        if detail is not None:
            parameters = detail.get("parameters") or {}
            unidentified = set(detail.get("unidentified_parameters") or [])
        else:
            missing_detail.append(patient)

        at_bounds_names = set(identifiability.get("parameters_at_bounds") or [])
        # ``sign_reversed_gains`` distinguishes a gain clipped at zero whose
        # unconstrained estimate is negative from one merely resting on a
        # bound -- a stronger statement, and a different one. It appears only
        # in later parameter stores; fall back to the plain bound marker.
        reversed_names = set(
            (detail or {}).get("identifiability", {}).get("sign_reversed_gains")
            or identifiability.get("sign_reversed_gains")
            or []
        )

        def gain(name: str) -> str:
            # A parameter the fit could not identify gets a dash, never a
            # number: a printed 0.00 would read as a measured zero.
            if name in unidentified:
                return "--"
            value = entry.get(name, parameters.get(name))
            cell = gain_cell(value, errors.get(name))
            if cell == "--":
                return cell
            # A gain resting on its bound is a constraint, not a measurement;
            # one clipped from a negative estimate is a sign reversal, which
            # says the data disagree with the model's sign convention.
            if name in reversed_names:
                cell += r"$^{\ddagger}$"
            elif name in at_bounds_names:
                cell += r"$^{\ast}$"
            return cell

        in_sample = (entry.get("metrics_after") or {}).get("skill_vs_flat")
        held_out = (entry.get("holdout_test") or {}).get("skill_vs_flat")
        at_bounds = len(identifiability.get("parameters_at_bounds") or [])
        flag = "$\\dagger$" if entry["fit_status"] != "success" else ""

        lines.append(
            " & ".join(
                [
                    f"{patient}{flag}",
                    str((detail or {}).get("n_meal_windows", "--")),
                    str((detail or {}).get("n_correction_windows", "--")),
                    gain("carb_sensitivity"),
                    gain("insulin_sensitivity"),
                    gain("insulin_sensitivity_auto"),
                    # The two peak times are hyperparameters and identical for
                    # every subject, so a per-subject column would be 25 copies
                    # of one number. They are stated once in the caption.
                    fmt(None if in_sample is None else in_sample * 100, 1),
                    fmt(None if held_out is None else held_out * 100, 1),
                    fmt(identifiability.get("design_condition_number"), 1),
                    fmt(identifiability.get("carb_insulin_estimate_correlation"), 2),
                    str(at_bounds),
                ]
            )
            + r" \\"
        )

    body = "\n".join(lines)
    table = rf"""% Generated by doc/scripts/make_parameter_table.py -- do not edit by hand.
\begin{{table}}[htbp]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{3.2pt}}
\caption{{Fitted parameters and diagnostics for all 25 subjects. Gains carry
their standard errors, so a tightly and a loosely determined value do not look
alike. $\kappa$ is carbohydrate sensitivity (mg/dL per g), $\sigma$ and
$\sigma_{{\mathrm{{a}}}}$ the user and closed-loop insulin sensitivities
(mg/dL per U). The response peak times are hyperparameters rather than fitted
values and are the same for every subject --- $p_c = {carb_peak}$ and
$p_i = {insulin_peak}$ minutes (Section~\ref{{sec:shapes}}) --- so they get no
column here. Skill is the
percentage reduction in RMSE against the flat-line baseline. ``Cond'' is the
design condition number and $r_{{\kappa\sigma}}$ the correlation between the two
gain estimates --- both measure how separable the effects were for that
subject. $\dagger$ subject 23 records no carbohydrate, so $\kappa$ is
undetermined rather than zero and is shown as a dash. $^{{\ast}}$ marks a gain
resting on an optimiser bound: a constraint the fit ran into, not a value the
data determined. $^{{\ddagger}}$ marks a \emph{{sign reversal}} --- a gain clipped
at zero whose unconstrained estimate is negative, meaning the data contradict
the model's sign convention for that subject (Section~\ref{{sec:ident}}).}}
\label{{tab:parameters}}
\begin{{tabular}}{{@{{}}r rr ccc rr rr r@{{}}}}
\toprule
 & \multicolumn{{2}}{{c}}{{windows}} & \multicolumn{{3}}{{c}}{{gains $\pm$ s.e.}}
 & \multicolumn{{2}}{{c}}{{skill (\%)}}
 & \multicolumn{{2}}{{c}}{{identifiability}} & \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-6}}\cmidrule(lr){{7-8}}\cmidrule(lr){{9-10}}
subj & meal & corr & $\kappa$ & $\sigma$ & $\sigma_{{\mathrm{{a}}}}$
 & in & held & cond & $r_{{\kappa\sigma}}$ & bnd \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    destination = FIGURES / "parameter_table.tex"
    destination.write_text(table)
    print(f"  wrote {destination.relative_to(ROOT)} ({len(lines)} subjects)")
    if missing_detail:
        print(f"  WARNING: no per-subject detail for {missing_detail}; "
              "window counts and peak times are dashes for those rows")


if __name__ == "__main__":
    print("Building parameter table...")
    main()
    print("Done.")
