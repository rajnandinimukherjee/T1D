#!/usr/bin/env python3
"""Train a patient-specific CGM forecaster and plot a held-out day.

The model is deliberately a *forecasting* model, not an insulin-dosing or
clinical decision system.  It learns from the history available *before* the
requested date, then recursively forecasts that entire date without looking at
that day's CGM values.  The known event schedule for the forecast date
(carbohydrates, insulin/basal and device modes) remains available as input.

Example
-------
    python3 train_cgm_tcn_forecaster.py --patient 14 --date 26-02-2024

The result is written to::

    Generated ML Forecasts/Subject 14/Readings_2024-02-26.png

Architecture
------------
This is a causal Temporal Convolutional Network (TCN), rather than a recurrent
network.  Eight residual blocks with kernel size 3 and dilations 1, 2, ... 128
give a receptive field of 511 five-minute samples (over 42 hours), comfortably
including the required 24-hour glucose cycle.  Causal convolutions ensure a
prediction at time t can use only previous glucose measurements and event
history.  TCNs are a good fit for the small, patient-specific AZT1D series:
they train stably in parallel, retain long daily context, and are considerably
less data-hungry than a transformer.

Inputs per five-minute bin are glucose and a measurement indicator, carbohydrate
and bolus events, basal rate, sleep/exercise flags, and cyclic local clock
features.  The optimisation objective is RMSE in standardized glucose units;
reported RMSE is converted back to mg/dL.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:  # Support both ``python AZTID/...`` and ``python -m AZTID...``.
    from .patient_data import load_patient_data
    from .visualization_plots import draw_daily_plot
except ImportError:  # pragma: no cover - exercised when run as a file.
    from patient_data import load_patient_data
    from visualization_plots import draw_daily_plot


SAMPLE_MINUTES = 5
HYPERGLYCEMIA = 180
HYPOGLYCEMIA = 70
FEATURE_NAMES = (
    "glucose", "glucose_observed", "carbs", "bolus", "basal", "sleep", "exercise",
    "time_sin", "time_cos",
)


@dataclass
class ScaleParameters:
    """Training-only scaling constants, serializable with the model."""

    glucose_mean: float
    glucose_std: float
    carbs_mean: float
    carbs_std: float
    bolus_mean: float
    bolus_std: float
    basal_mean: float
    basal_std: float


def positive_number(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a causal TCN CGM forecaster and plot a held-out daily forecast."
    )
    parser.add_argument("--patient", required=True, type=int, metavar="1-25")
    parser.add_argument(
        "--date", required=True, metavar="DD-MM-YYYY",
        help="Day to forecast. Training uses only records before this day.",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).resolve().parent,
        help="AZTID data directory (defaults to this script's directory).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output root (default: <data-dir>/Generated ML Forecasts).",
    )
    parser.add_argument("--lookback-hours", type=positive_number, default=24)
    parser.add_argument("--epochs", type=positive_number, default=20)
    parser.add_argument("--batch-size", type=positive_number, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto",
        help="Training device (default: auto).",
    )
    return parser.parse_args()


def parse_date(value: str) -> pd.Timestamp:
    try:
        return pd.to_datetime(value, format="%d-%m-%Y", errors="raise").normalize()
    except (TypeError, ValueError) as error:
        raise SystemExit(f"Invalid --date {value!r}; use DD-MM-YYYY (for example, 26-02-2024).") from error


def numeric_or_zero(frame: pd.DataFrame, name: str) -> pd.Series:
    """Get a numeric column, retaining missingness for event fallback logic."""
    if name not in frame:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[name], errors="coerce")


def build_regular_grid(records: pd.DataFrame) -> pd.DataFrame:
    """Bin irregular records on a five-minute grid without inventing events.

    CGM readings are averaged within each bin.  Event totals are summed, basal
    rates use the latest value and are forward-filled, while a non-recorded
    device mode means normal operation rather than a persistent mode.
    """
    raw = records.copy().sort_values("EventDateTime")
    raw["bin"] = raw["EventDateTime"].dt.floor(f"{SAMPLE_MINUTES}min")
    glucose = pd.to_numeric(raw["CGM"], errors="coerce")

    # Do not double-count columns that represent the same delivered meal/bolus.
    carb_size = numeric_or_zero(raw, "CarbSize")
    food_delivered = numeric_or_zero(raw, "FoodDelivered")
    raw["carbs"] = carb_size.where(carb_size.notna(), food_delivered).fillna(0).clip(lower=0)
    total_bolus = numeric_or_zero(raw, "TotalBolusInsulinDelivered")
    correction = numeric_or_zero(raw, "CorrectionDelivered")
    raw["bolus"] = total_bolus.where(total_bolus.notna(), correction).fillna(0).clip(lower=0)
    raw["basal_value"] = numeric_or_zero(raw, "Basal")
    mode = raw.get("DeviceMode", pd.Series("", index=raw.index)).fillna("").astype(str).str.lower()
    raw["sleep"] = mode.str.contains("sleep", regex=False).astype(float)
    raw["exercise"] = mode.str.contains("exercise", regex=False).astype(float)
    raw["glucose_value"] = glucose

    grouped = raw.groupby("bin", sort=True)
    start = raw["bin"].min()
    end = raw["bin"].max()
    grid = pd.DataFrame(index=pd.date_range(start, end, freq=f"{SAMPLE_MINUTES}min"))
    grid.index.name = "EventDateTime"
    grid["cgm"] = grouped["glucose_value"].mean().reindex(grid.index)
    grid["carbs"] = grouped["carbs"].sum().reindex(grid.index, fill_value=0.0)
    grid["bolus"] = grouped["bolus"].sum().reindex(grid.index, fill_value=0.0)
    grid["basal"] = grouped["basal_value"].last().reindex(grid.index).ffill()
    grid["sleep"] = grouped["sleep"].max().reindex(grid.index, fill_value=0.0)
    grid["exercise"] = grouped["exercise"].max().reindex(grid.index, fill_value=0.0)
    # A stable fallback basal value is fitted only from values seen in the data.
    grid["basal"] = grid["basal"].fillna(grid["basal"].median()).fillna(0.0)
    return grid.reset_index()


def fill_history_glucose(cgm: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Fill only a known historical segment, retaining a measurement mask."""
    observed = cgm.notna().to_numpy(dtype=np.float32)
    if not observed.any():
        raise ValueError("No CGM values are available for training.")
    values = cgm.astype(float).interpolate(limit_direction="both").to_numpy()
    # If a very sparse input cannot interpolate an edge, use the observed mean.
    values = np.where(np.isfinite(values), values, np.nanmean(values))
    return values.astype(np.float32), observed


def scale_from_training(train: pd.DataFrame) -> ScaleParameters:
    glucose = train["cgm"].dropna().to_numpy(dtype=float)
    if len(glucose) < 100:
        raise ValueError("Fewer than 100 observed training CGM values are available.")

    def mean_std(values: Iterable[float]) -> tuple[float, float]:
        array = np.asarray(list(values), dtype=float)
        return float(np.nanmean(array)), max(float(np.nanstd(array)), 1e-3)

    glucose_mean, glucose_std = mean_std(glucose)
    carbs_mean, carbs_std = mean_std(train["carbs"])
    bolus_mean, bolus_std = mean_std(train["bolus"])
    basal_mean, basal_std = mean_std(train["basal"])
    return ScaleParameters(
        glucose_mean, glucose_std, carbs_mean, carbs_std, bolus_mean, bolus_std, basal_mean, basal_std
    )


def exogenous_features(grid: pd.DataFrame, scale: ScaleParameters) -> np.ndarray:
    """Return features known at forecast time (including local 24-hour phase)."""
    clock_minutes = grid["EventDateTime"].dt.hour * 60 + grid["EventDateTime"].dt.minute
    radians = 2 * np.pi * clock_minutes.to_numpy(dtype=float) / (24 * 60)
    columns = (
        ((grid["carbs"].to_numpy(dtype=float) - scale.carbs_mean) / scale.carbs_std),
        ((grid["bolus"].to_numpy(dtype=float) - scale.bolus_mean) / scale.bolus_std),
        ((grid["basal"].to_numpy(dtype=float) - scale.basal_mean) / scale.basal_std),
        grid["sleep"].to_numpy(dtype=float),
        grid["exercise"].to_numpy(dtype=float),
        np.sin(radians),
        np.cos(radians),
    )
    return np.column_stack(columns).astype(np.float32)


def all_features(glucose: np.ndarray, observed: np.ndarray, exogenous: np.ndarray, scale: ScaleParameters) -> np.ndarray:
    """Combine autoregressive glucose state and future-known covariates."""
    glucose_feature = (glucose - scale.glucose_mean) / scale.glucose_std
    return np.column_stack((glucose_feature, observed, exogenous)).astype(np.float32)


class CausalConv1d(nn.Module):
    """A convolution which never reads values after the current time step."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.convolution = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)

    def forward(self, value: Tensor) -> Tensor:
        return self.convolution(F.pad(value, (self.left_padding, 0)))


class ResidualTCNBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dilation: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.convolution = CausalConv1d(in_channels, out_channels, kernel_size=3, dilation=dilation)
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, value: Tensor) -> Tensor:
        hidden = self.dropout(F.gelu(self.convolution(value)))
        return F.gelu(hidden + self.residual(value))


class CGMForecaster(nn.Module):
    """Residual causal TCN with a 511-step receptive field."""

    def __init__(self, n_features: int, channels: int = 16) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = n_features
        for dilation in (1, 2, 4, 8, 16, 32, 64, 128):
            layers.append(ResidualTCNBlock(in_channels, channels, dilation))
            in_channels = channels
        self.network = nn.Sequential(*layers)
        self.output = nn.Linear(channels, 1)

    def forward(self, windows: Tensor) -> Tensor:
        # [batch, time, features] -> [batch, features, time]
        encoded = self.network(windows.transpose(1, 2))
        return self.output(encoded[:, :, -1]).squeeze(-1)


def make_supervised_windows(features: np.ndarray, glucose: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    """Use rows [t-lookback, t) to predict CGM at t."""
    if len(features) <= lookback:
        raise ValueError("Training history is shorter than the requested lookback window.")
    ends = np.arange(lookback, len(features))
    windows = np.stack([features[end - lookback:end] for end in ends])
    return windows, glucose[ends]


def rmse_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """The requested RMS objective (with epsilon only for a finite derivative)."""
    return torch.sqrt(torch.mean((prediction - target) ** 2) + 1e-8)


def evaluate(model: nn.Module, features: np.ndarray, targets: np.ndarray, device: torch.device) -> float:
    model.eval()
    with torch.no_grad():
        predicted = model(torch.from_numpy(features).to(device)).cpu().numpy()
    return float(np.sqrt(np.mean((predicted - targets) ** 2)))


def train_model(
    model: CGMForecaster,
    features: np.ndarray,
    targets: np.ndarray,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, Tensor], dict[str, float]]:
    """Chronologically validate on the final 10% of pre-forecast samples."""
    split = max(1, int(len(features) * 0.9))
    if split >= len(features):
        split = len(features) - 1
    train_x, validation_x = features[:split], features[split:]
    train_y, validation_y = targets[:split], targets[split:]
    generator = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    best_state: dict[str, Tensor] | None = None
    best_validation = float("inf")
    patience = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = generator.permutation(len(train_x))
        losses: list[float] = []
        for begin in range(0, len(order), batch_size):
            indexes = order[begin:begin + batch_size]
            batch_x = torch.from_numpy(train_x[indexes]).to(device)
            batch_y = torch.from_numpy(train_y[indexes]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = rmse_loss(model(batch_x), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        validation = evaluate(model, validation_x, validation_y, device)
        print(f"epoch {epoch:02d}/{epochs}: train RMSE={np.mean(losses):.4f}, validation RMSE={validation:.4f}")
        if validation < best_validation - 1e-5:
            best_validation = validation
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 8:
                print("Early stopping after 8 epochs without validation improvement.")
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    metrics = {
        "train_rmse_standardized": evaluate(model, train_x, train_y, device),
        "validation_rmse_standardized": evaluate(model, validation_x, validation_y, device),
        "n_train_windows": float(len(train_x)),
        "n_validation_windows": float(len(validation_x)),
    }
    return best_state, metrics


def rollout_day(
    model: CGMForecaster,
    grid: pd.DataFrame,
    day_start: pd.Timestamp,
    lookback: int,
    scale: ScaleParameters,
    device: torch.device,
) -> pd.DataFrame:
    """Recursively forecast one day; held-out CGM values are never fed in."""
    starts = np.flatnonzero(grid["EventDateTime"].eq(day_start).to_numpy())
    if not len(starts):
        raise ValueError("The requested date has no five-minute grid positions.")
    start = int(starts[0])
    day_end = day_start + pd.Timedelta(days=1)
    end = int(np.searchsorted(grid["EventDateTime"].to_numpy(dtype="datetime64[ns]"), np.datetime64(day_end), side="left"))
    if start < lookback:
        raise ValueError(
            f"Only {start * SAMPLE_MINUTES / 60:.1f} hours precede the requested day; "
            f"{lookback * SAMPLE_MINUTES / 60:.1f} hours are required."
        )
    historic_glucose, historic_observed = fill_history_glucose(grid.loc[:start - 1, "cgm"])
    glucose = np.full(len(grid), scale.glucose_mean, dtype=np.float32)
    observed = np.zeros(len(grid), dtype=np.float32)
    glucose[:start] = historic_glucose
    observed[:start] = historic_observed
    exogenous = exogenous_features(grid, scale)
    model.eval()
    with torch.no_grad():
        for position in range(start, end):
            features = all_features(glucose, observed, exogenous, scale)
            window = torch.from_numpy(features[position - lookback:position]).unsqueeze(0).to(device)
            glucose[position] = model(window).item() * scale.glucose_std + scale.glucose_mean
    result = grid.iloc[start:end][["EventDateTime", "cgm", "carbs", "bolus", "sleep", "exercise"]].copy()
    result["prediction"] = glucose[start:end]
    return result


def main() -> None:
    args = parse_args()
    if not 1 <= args.patient <= 25:
        raise SystemExit("--patient must be an integer from 1 to 25.")
    if args.learning_rate <= 0:
        raise SystemExit("--learning-rate must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested but CUDA is not available.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    day_start = parse_date(args.date)
    lookback = args.lookback_hours * 60 // SAMPLE_MINUTES
    data_dir = args.data_dir.resolve()
    records = load_patient_data(data_dir, args.patient)
    grid = build_regular_grid(records)
    if not (grid["EventDateTime"].dt.normalize() == day_start).any():
        available = f"{grid['EventDateTime'].min():%d-%m-%Y} through {grid['EventDateTime'].max():%d-%m-%Y}"
        raise SystemExit(f"No readings on {args.date}; available dates are {available}.")
    training_grid = grid[grid["EventDateTime"] < day_start].copy()
    if len(training_grid) <= lookback + 20:
        raise SystemExit("Not enough pre-forecast history to train and validate this model.")
    scale = scale_from_training(training_grid)
    train_glucose, train_observed = fill_history_glucose(training_grid["cgm"])
    train_features = all_features(train_glucose, train_observed, exogenous_features(training_grid, scale), scale)
    standardized_target = (train_glucose - scale.glucose_mean) / scale.glucose_std
    windows, targets = make_supervised_windows(train_features, standardized_target, lookback)
    print(
        f"Training Subject {args.patient} on {len(training_grid)} five-minute bins before {day_start:%Y-%m-%d}; "
        f"lookback={args.lookback_hours} h, device={device}."
    )
    model = CGMForecaster(n_features=len(FEATURE_NAMES)).to(device)
    state, metrics = train_model(model, windows, targets, args.batch_size, args.epochs, args.learning_rate, device, args.seed)
    forecast = rollout_day(model, grid, day_start, lookback, scale, device)
    valid = forecast["cgm"].notna()
    if not valid.any():
        raise SystemExit("The requested date has no observed CGM values for scoring the forecast.")
    day_rmse = float(np.sqrt(np.mean((forecast.loc[valid, "prediction"] - forecast.loc[valid, "cgm"]) ** 2)))
    day_mae = float(np.mean(np.abs(forecast.loc[valid, "prediction"] - forecast.loc[valid, "cgm"])))
    metrics["train_rmse_mg_dl"] = metrics["train_rmse_standardized"] * scale.glucose_std
    metrics["validation_rmse_mg_dl"] = metrics["validation_rmse_standardized"] * scale.glucose_std
    metrics["forecast_day_rmse_mg_dl"] = day_rmse
    metrics["forecast_day_mae_mg_dl"] = day_mae

    output_root = args.output_dir or data_dir / "Generated ML Forecasts"
    output_dir = output_root.resolve() / f"Subject {args.patient}"
    output_dir.mkdir(parents=True, exist_ok=True)
    date_label = day_start.strftime("%Y-%m-%d")
    csv_path = output_dir / f"Forecast_{date_label}.csv"
    model_path = output_dir / f"TCN_{date_label}.pt"
    summary_path = output_dir / f"Forecast_{date_label}_metrics.json"
    # Reuse the shared daily-reading visualisation, including its glucose
    # zones, thresholds, event annotations, device-mode shading and summary.
    day_records = records[records["date"].eq(day_start)].copy()
    forecast_for_plot = forecast.rename(columns={"cgm": "observed_cgm"})
    plot_path = draw_daily_plot(
        day_records,
        output_dir,
        include_model=False,
        forecast_predictions=forecast_for_plot,
        forecast_label="TCN CBG forecast",
    )
    forecast.to_csv(csv_path, index=False)
    torch.save({
        "architecture": "causal_residual_tcn",
        "feature_names": FEATURE_NAMES,
        "lookback_steps": lookback,
        "scale": asdict(scale),
        "model_state_dict": state,
    }, model_path)
    summary_path.write_text(json.dumps({
        "patient": args.patient,
        "forecast_date": date_label,
        "architecture": "causal residual TCN; 8 dilation blocks (1..128), receptive field 511 five-minute samples",
        "features": list(FEATURE_NAMES),
        "metrics": metrics,
        "forecast_protocol": "recursive held-out-day forecast; same-day CGM is not an input",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Held-out daily forecast: RMSE={day_rmse:.2f} mg/dL, MAE={day_mae:.2f} mg/dL")
    print(f"Plot: {plot_path}\nForecast data: {csv_path}\nModel: {model_path}\nMetrics: {summary_path}")


if __name__ == "__main__":
    main()
