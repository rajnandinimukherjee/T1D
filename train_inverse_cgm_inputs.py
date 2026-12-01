#!/usr/bin/env python3
"""Infer one subject's recorded meals and insulin from complete CGM days.

Each example is one calendar day: 288 five-minute CGM values and an observation
mask. Targets are carb grams, bolus units, and mean basal U/h in 48 half-hour
bins. The noncausal network can use the whole day's glucose trace, including
readings after an event. This is a retrospective inverse problem, not a dosing
or real-time prediction model.

Example: python3 train_inverse_cgm_inputs.py --patient 8
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from patient_data import load_patient_data


SAMPLES_PER_DAY = 288
BINS_PER_DAY = 48
TARGET_NAMES = ("carbs_g_per_30min", "bolus_u_per_30min", "basal_u_per_hour")
TARGET_SCALE = np.array([20.0, 2.0, 0.5], dtype=np.float32)


def make_days(records: pd.DataFrame, min_cgm_fraction: float = 0.90) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Build complete daily examples, retaining basal unknowns as NaN."""
    data = records.copy()
    data["slot"] = data.EventDateTime.dt.floor("5min")

    def numeric_column(name: str) -> pd.Series:
        return pd.to_numeric(data.get(name, pd.Series(np.nan, index=data.index)), errors="coerce")

    # CarbSize is grams; FoodDelivered is insulin units.
    data["carbs"] = numeric_column("CarbSize").fillna(0).clip(lower=0)
    bolus = numeric_column("TotalBolusInsulinDelivered")
    correction = numeric_column("CorrectionDelivered")
    data["bolus"] = bolus.fillna(correction).fillna(0).clip(lower=0)
    grouped = data.groupby("slot", sort=True).agg(
        cgm=("CGM", "mean"), carbs=("carbs", "sum"), bolus=("bolus", "sum"),
        basal=("basal_rate_units_per_hour", "last"),
    )
    dates: list[str] = []
    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for day in pd.date_range(grouped.index.min().normalize(), grouped.index.max().normalize(), freq="D"):
        index = pd.date_range(day, periods=SAMPLES_PER_DAY, freq="5min")
        frame = grouped.reindex(index)
        observed = frame.cgm.notna().to_numpy(dtype=np.float32)
        if observed.mean() < min_cgm_fraction or frame.basal.notna().mean() < 0.90:
            continue
        glucose = frame.cgm.interpolate(limit_direction="both").to_numpy(dtype=np.float32)
        # Six five-minute samples make one half-hour target interval.
        carbs = frame.carbs.fillna(0).to_numpy(dtype=np.float32).reshape(BINS_PER_DAY, 6).sum(axis=1)
        boluses = frame.bolus.fillna(0).to_numpy(dtype=np.float32).reshape(BINS_PER_DAY, 6).sum(axis=1)
        basal = frame.basal.to_numpy(dtype=np.float32).reshape(BINS_PER_DAY, 6)
        basal_count = np.isfinite(basal).sum(axis=1)
        basal_mean = np.nansum(basal, axis=1) / np.maximum(basal_count, 1)
        basal_mean[basal_count < 5] = np.nan
        dates.append(day.date().isoformat())
        inputs.append(np.stack([glucose, observed], axis=0))
        targets.append(np.stack([carbs, boluses, basal_mean], axis=0))
    if len(dates) < 12:
        raise ValueError(f"Only {len(dates)} complete, labelled days; at least 12 are required")
    return dates, np.stack(inputs), np.stack(targets)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.dropout = nn.Dropout(0.10)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return F.gelu(value + self.dropout(self.conv(value)))


class InverseCGMNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv1d(2, 32, 5, padding=2)
        self.blocks = nn.Sequential(*(ResidualBlock(32, dilation) for dilation in (1, 2, 4, 8, 16)))
        self.head = nn.Conv1d(32, 3, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = F.gelu(self.stem(value))
        value = F.avg_pool1d(value, 6)  # 288 CGM samples -> 48 output bins
        return F.softplus(self.head(self.blocks(value)))


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, event_weight: float) -> torch.Tensor:
    valid = torch.isfinite(target)
    expected = torch.nan_to_num(target, nan=0.0)
    weights = torch.ones_like(expected)
    weights[:, :2] = torch.where(expected[:, :2] > 0, event_weight, 1.0)
    channel_losses = (
        ((prediction - expected).square() * weights * valid).sum(dim=(0, 2))
        / (weights * valid).sum(dim=(0, 2))
    )
    return channel_losses.mean()


def rmse_score(prediction: np.ndarray, target: np.ndarray) -> float:
    """Mean channel RMSE in fixed physical scales, for validation selection."""
    return float(np.mean([np.sqrt(np.nanmean((prediction[:, c] - target[:, c]) ** 2)) / TARGET_SCALE[c] for c in range(3)]))


def evaluate(prediction: np.ndarray, target: np.ndarray) -> dict:
    result: dict = {}
    for c, name in enumerate(TARGET_NAMES):
        actual = target[:, c]
        predicted = prediction[:, c]
        valid = np.isfinite(actual)
        active = valid & (actual > 0)
        entry = {
            "rmse": float(np.sqrt(np.mean((predicted[valid] - actual[valid]) ** 2))),
            "mae": float(np.mean(np.abs(predicted[valid] - actual[valid]))),
            "actual_mean": float(np.mean(actual[valid])),
            "predicted_mean": float(np.mean(predicted[valid])),
        }
        if c < 2:
            threshold = (5.0, 0.5)[c]
            actual_event = (actual >= threshold) & valid
            predicted_event = (predicted >= threshold) & valid
            tp = int(np.sum(actual_event & predicted_event))
            fp = int(np.sum(~actual_event & predicted_event))
            fn = int(np.sum(actual_event & ~predicted_event))
            entry.update({
                "active_bin_rmse": float(np.sqrt(np.mean((predicted[active] - actual[active]) ** 2))) if active.any() else None,
                "actual_event_bins": int(actual_event.sum()),
                "predicted_event_bins": int(predicted_event.sum()),
                "event_precision": tp / (tp + fp) if tp + fp else 0.0,
                "event_recall": tp / (tp + fn) if tp + fn else 0.0,
                "event_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                "daily_total_mae": float(np.mean(np.abs(predicted.sum(axis=1) - actual.sum(axis=1)))),
            })
        result[name] = entry
    result["scaled_rmse_score"] = rmse_score(prediction, target)
    return result


def run(args: argparse.Namespace) -> dict:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    dates, inputs, targets = make_days(load_patient_data(args.data_dir, args.patient))
    n_days = len(dates)
    n_test = max(3, round(n_days * 0.18))
    n_val = max(3, round(n_days * 0.18))
    train_end, val_end = n_days - n_val - n_test, n_days - n_test
    # Normalisation and constant baselines use training days only.
    observed_train = inputs[:train_end, 0][inputs[:train_end, 1] > 0]
    glucose_mean, glucose_std = float(observed_train.mean()), float(observed_train.std())
    inputs[:, 0] = np.clip((inputs[:, 0] - glucose_mean) / max(glucose_std, 1.0), -5, 5)
    scaled_targets = targets / TARGET_SCALE[None, :, None]
    train_x = torch.from_numpy(inputs[:train_end])
    train_y = torch.from_numpy(scaled_targets[:train_end])
    model = InverseCGMNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-3)
    best_score, best_state, best_epoch = float("inf"), None, 0
    patience_left = args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in torch.randperm(train_end).split(args.batch_size):
            optimizer.zero_grad()
            loss = masked_mse(model(train_x[indices]), train_y[indices], args.event_weight)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_prediction = model(torch.from_numpy(inputs[train_end:val_end])).numpy() * TARGET_SCALE[None, :, None]
        score = rmse_score(val_prediction, targets[train_end:val_end])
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
        prediction = model(torch.from_numpy(inputs[val_end:])).numpy() * TARGET_SCALE[None, :, None]
    test_target = targets[val_end:]
    # A no-CGM baseline is the mean target in each clock bin of training days.
    clock_profile = np.nanmean(targets[:train_end], axis=0)
    baseline = np.broadcast_to(clock_profile[None, :, :], test_target.shape).copy()
    return {
        "patient": args.patient, "seed": args.seed,
        "bin_minutes": 30, "input_samples_per_day": SAMPLES_PER_DAY,
        "split": {"train": dates[:train_end], "validation": dates[train_end:val_end], "test": dates[val_end:]},
        "glucose_training_mean": glucose_mean, "glucose_training_sd": glucose_std,
        "event_weight": args.event_weight, "best_epoch": best_epoch,
        "validation_scaled_rmse_score": best_score,
        "test_model": evaluate(prediction, test_target),
        "test_clock_profile_baseline": evaluate(baseline, test_target),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", type=int, default=8)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON summary path")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--event-weight", type=float, default=1.0)
    args = parser.parse_args()
    result = run(args)
    encoded = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    main()
