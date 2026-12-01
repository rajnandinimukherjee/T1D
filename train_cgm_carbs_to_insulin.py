#!/usr/bin/env python3
"""Predict one patient's recorded bolus and basal from full-day CGM and carbs.

The script trains two otherwise identical networks, with and without the
logged carb channel, on the same chronological day split. Both are
retrospective: a half-hour prediction can use later data from that day.

Example: python3 train_cgm_carbs_to_insulin.py --patient 8
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from patient_data import load_patient_data
from train_inverse_cgm_inputs import ResidualBlock, make_days


INSULIN_SCALE = np.array([2.0, 0.5], dtype=np.float32)  # bolus U, basal U/hour
CARB_SCALE = 20.0  # grams per half-hour


class CGMCarbInsulinNet(nn.Module):
    """Pool five-minute CGM, append half-hour carbs, then infer insulin."""

    def __init__(self) -> None:
        super().__init__()
        self.cgm_stem = nn.Conv1d(2, 32, kernel_size=5, padding=2)
        self.mix = nn.Conv1d(33, 32, kernel_size=1)
        self.blocks = nn.Sequential(*(ResidualBlock(32, d) for d in (1, 2, 4, 8, 16)))
        self.head = nn.Conv1d(32, 2, kernel_size=1)

    def forward(self, cgm: torch.Tensor, carbs: torch.Tensor) -> torch.Tensor:
        cgm_features = F.avg_pool1d(F.gelu(self.cgm_stem(cgm)), 6)
        features = F.gelu(self.mix(torch.cat((cgm_features, carbs[:, None, :]), dim=1)))
        return F.softplus(self.head(self.blocks(features)))


def masked_channel_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    valid = torch.isfinite(target)
    squared_error = (prediction - torch.nan_to_num(target, nan=0.0)).square()
    return ((squared_error * valid).sum(dim=(0, 2)) / valid.sum(dim=(0, 2))).mean()


def scaled_rmse_score(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean([
        np.sqrt(np.nanmean((prediction[:, c] - target[:, c]) ** 2)) / INSULIN_SCALE[c]
        for c in range(2)
    ]))


def evaluate(prediction: np.ndarray, target: np.ndarray) -> dict:
    bolus, bolus_prediction = target[:, 0], prediction[:, 0]
    basal, basal_prediction = target[:, 1], prediction[:, 1]
    known_basal = np.isfinite(basal)
    active_bolus = bolus > 0
    actual_event = bolus >= 0.5
    predicted_event = bolus_prediction >= 0.5
    tp = int(np.sum(actual_event & predicted_event))
    fp = int(np.sum(~actual_event & predicted_event))
    fn = int(np.sum(actual_event & ~predicted_event))
    return {
        "bolus_u_per_30min": {
            "rmse": float(np.sqrt(np.mean((bolus_prediction - bolus) ** 2))),
            "mae": float(np.mean(np.abs(bolus_prediction - bolus))),
            "active_bin_rmse": float(np.sqrt(np.mean((bolus_prediction[active_bolus] - bolus[active_bolus]) ** 2))),
            "daily_total_mae": float(np.mean(np.abs(bolus_prediction.sum(axis=1) - bolus.sum(axis=1)))),
            "actual_event_bins": int(actual_event.sum()),
            "predicted_event_bins": int(predicted_event.sum()),
            "event_precision": tp / (tp + fp) if tp + fp else 0.0,
            "event_recall": tp / (tp + fn) if tp + fn else 0.0,
            "event_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        },
        "basal_u_per_hour": {
            "rmse": float(np.sqrt(np.mean((basal_prediction[known_basal] - basal[known_basal]) ** 2))),
            "mae": float(np.mean(np.abs(basal_prediction[known_basal] - basal[known_basal]))),
        },
        "scaled_rmse_score": scaled_rmse_score(prediction, target),
    }


def train_one(
    cgm: np.ndarray,
    carbs: np.ndarray,
    insulin: np.ndarray,
    train_end: int,
    val_end: int,
    args: argparse.Namespace,
) -> tuple[dict, np.ndarray]:
    # Reset before each ablation so the initialization and batch order match.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = CGMCarbInsulinNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-3)
    scaled_target = insulin / INSULIN_SCALE[None, :, None]
    train_cgm = torch.from_numpy(cgm[:train_end])
    train_carbs = torch.from_numpy(carbs[:train_end])
    train_target = torch.from_numpy(scaled_target[:train_end])
    validation_cgm = torch.from_numpy(cgm[train_end:val_end])
    validation_carbs = torch.from_numpy(carbs[train_end:val_end])
    best_score, best_epoch, best_state = float("inf"), 0, None
    patience_left = args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in torch.randperm(train_end).split(args.batch_size):
            optimizer.zero_grad()
            loss = masked_channel_mse(model(train_cgm[indices], train_carbs[indices]), train_target[indices])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_prediction = model(validation_cgm, validation_carbs).numpy() * INSULIN_SCALE[None, :, None]
        score = scaled_rmse_score(validation_prediction, insulin[train_end:val_end])
        if score < best_score - 1e-5:
            best_score, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left == 0:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        train_prediction = model(train_cgm, train_carbs).numpy() * INSULIN_SCALE[None, :, None]
        validation_prediction = model(validation_cgm, validation_carbs).numpy() * INSULIN_SCALE[None, :, None]
        test_prediction = (
            model(torch.from_numpy(cgm[val_end:]), torch.from_numpy(carbs[val_end:])).numpy()
            * INSULIN_SCALE[None, :, None]
        )
    metrics = {
        "best_epoch": best_epoch, "validation_scaled_rmse_score": best_score,
        "train": evaluate(train_prediction, insulin[:train_end]),
        "validation": evaluate(validation_prediction, insulin[train_end:val_end]),
        "test": evaluate(test_prediction, insulin[val_end:]),
    }
    return metrics, test_prediction


def json_series(values: np.ndarray) -> list[float | None]:
    """Keep unknown basal rates as JSON null instead of nonstandard NaN."""
    return [float(value) if np.isfinite(value) else None for value in values]


def run(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    torch.set_num_threads(1)
    dates, cgm, all_targets = make_days(load_patient_data(args.data_dir, args.patient))
    n_days = len(dates)
    n_test = n_val = max(3, round(n_days * 0.18))
    train_end, val_end = n_days - n_val - n_test, n_days - n_test
    observed_training = cgm[:train_end, 0][cgm[:train_end, 1] > 0]
    glucose_mean, glucose_std = float(observed_training.mean()), float(observed_training.std())
    glucose_for_log = cgm[:, 0].copy()
    cgm[:, 0] = np.clip((cgm[:, 0] - glucose_mean) / max(glucose_std, 1.0), -5, 5)
    carbs = (all_targets[:, 0] / CARB_SCALE).astype(np.float32)
    insulin = all_targets[:, 1:]
    without_carbs, without_prediction = train_one(cgm, np.zeros_like(carbs), insulin, train_end, val_end, args)
    with_carbs, with_prediction = train_one(cgm, carbs, insulin, train_end, val_end, args)

    clock_profile = np.nanmean(insulin[:train_end], axis=0)
    clock_prediction = np.broadcast_to(clock_profile[None, :, :], insulin[val_end:].shape)
    # A deliberately simple carb-aware comparator, fitted only on training bins.
    train_design = np.column_stack([
        np.ones(train_end * all_targets.shape[-1]), all_targets[:train_end, 0].reshape(-1)
    ])
    train_bolus = insulin[:train_end, 0].reshape(-1)
    intercept, slope = np.linalg.lstsq(train_design, train_bolus, rcond=None)[0]
    carb_linear_prediction = clock_prediction.copy()
    carb_linear_prediction[:, 0] = np.maximum(
        0, intercept + slope * all_targets[val_end:, 0]
    )
    summary = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training": {
            "epochs_max": args.epochs, "patience": args.patience,
            "batch_size_days": args.batch_size, "learning_rate": args.learning_rate,
            "weight_decay": 1e-3, "carb_scale_g": CARB_SCALE,
            "insulin_scales": {"bolus_u": 2.0, "basal_u_per_hour": 0.5},
        },
        "patient": args.patient, "seed": args.seed,
        "split": {"train": dates[:train_end], "validation": dates[train_end:val_end], "test": dates[val_end:]},
        "inputs_with_carbs": ["five-minute CGM", "CGM observation mask", "logged carb grams per 30 minutes"],
        "outputs": ["bolus units per 30 minutes", "mean basal units per hour"],
        "glucose_training_mean": glucose_mean, "glucose_training_sd": glucose_std,
        "with_carbs": with_carbs,
        "without_carbs": without_carbs,
        "clock_profile_baseline": evaluate(clock_prediction, insulin[val_end:]),
        "carb_linear_bolus_baseline": {
            "intercept_u": float(intercept), "slope_u_per_g": float(slope),
            "test": evaluate(carb_linear_prediction, insulin[val_end:]),
        },
    }
    test_days: list[dict] = []
    for offset, day in enumerate(dates[val_end:]):
        index = val_end + offset
        test_days.append({
            "date": day,
            "cgm_mg_dl_5min": json_series(glucose_for_log[index]),
            "cgm_observed_5min": cgm[index, 1].astype(int).tolist(),
            "carbs_g_30min": json_series(all_targets[index, 0]),
            "bolus_actual_u_30min": json_series(insulin[index, 0]),
            "bolus_with_carbs_u_30min": json_series(with_prediction[offset, 0]),
            "bolus_without_carbs_u_30min": json_series(without_prediction[offset, 0]),
            "bolus_clock_u_30min": json_series(clock_prediction[offset, 0]),
            "bolus_linear_u_30min": json_series(carb_linear_prediction[offset, 0]),
            "basal_actual_u_per_hour": json_series(insulin[index, 1]),
            "basal_with_carbs_u_per_hour": json_series(with_prediction[offset, 1]),
            "basal_without_carbs_u_per_hour": json_series(without_prediction[offset, 1]),
            "basal_clock_u_per_hour": json_series(clock_prediction[offset, 1]),
        })
    return summary, test_days


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", type=int, default=8)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, default=None, help="Optional additional summary JSON path")
    parser.add_argument("--run-log", type=Path, default=None, help="Optional additional detailed trace JSON path")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()
    result, test_days = run(args)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    detailed = json.dumps({"summary": result, "test_days": test_days}, indent=2, allow_nan=False)

    def write_json(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content + "\n")

    if args.patient == 8:
        # Subject 8 is the documented experiment. A normal rerun refreshes its
        # canonical log, figures, and report, regardless of optional copies.
        root = Path(__file__).resolve().parent
        summary_path = root / "doc/results/subject8_cgm_carbs_run_log.json"
        trace_path = root / "Generated ML Forecasts/Subject 8/CGM Carbs to Insulin/run_log.json"
        report_path = root / "doc/cgm_carbs_to_insulin_subject8.md"
        write_json(trace_path, detailed)
        subprocess.run([
            sys.executable, str(root / "doc/scripts/plot_cgm_carbs_insulin_run.py"),
            "--run-log", str(trace_path), "--output-dir", str(root / "doc/figures"),
        ], check=True, stdout=subprocess.DEVNULL)
        write_json(summary_path, encoded)
        subprocess.run([
            sys.executable, str(root / "doc/scripts/render_cgm_carbs_insulin_report.py"),
            "--summary", str(summary_path), "--report", str(report_path),
        ], check=True, stdout=subprocess.DEVNULL)
        if args.output and args.output.resolve() != summary_path:
            write_json(args.output, encoded)
        if args.run_log and args.run_log.resolve() != trace_path:
            write_json(args.run_log, detailed)
    else:
        if args.output:
            write_json(args.output, encoded)
        if args.run_log:
            write_json(args.run_log, detailed)
    print(encoded)


if __name__ == "__main__":
    main()
