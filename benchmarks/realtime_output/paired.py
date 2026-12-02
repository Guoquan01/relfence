"""Summarize the real-output vintage experiment on its original quarterly calendar."""

import argparse
import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
MODELS = {
    "snapshot_snapshot": "2025Q4 snapshot / snapshot",
    "snapshot_history": "2025Q4 snapshot / historical",
    "history_snapshot": "Row-origin history / snapshot",
    "history_history": "Row-origin history / historical",
    "current_history": "Forecast-origin refit / historical",
    "history_mean": "Expanding mean of mature labels",
    "history_persistence": "Persistence of the available lag",
}
PAIRS = {
    "End to end": ("history_history", "snapshot_snapshot"),
    "Refitting at historical inputs": ("history_history", "snapshot_history"),
    "Input repair at snapshot-fitted weights": ("snapshot_history", "snapshot_snapshot"),
    "Row-origin minus forecast-origin refit": ("history_history", "current_history"),
}
ORIGINS = [f"{year}Q{q}" for year in range(1990, 2025) for q in range(1, 5)]


def block_intervals(differences, length):
    """Sample calendar blocks jointly, excluding unavailable losses within each draw."""
    n = len(differences)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(100):
        start = rng.integers(n, size=(100, (n + length - 1) // length, 1))
        calendar = ((start + np.arange(length)) % n).reshape(100, -1)[:, :n]
        draws.append(np.nanmean(differences[calendar], axis=1))
    return np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)


def summarize(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    dates = [r["origin"] for r in rows]
    if not rows or dates != sorted(set(dates)) or not set(dates) <= set(ORIGINS):
        raise ValueError("Expected unique, ordered forecast origins inside the evaluation calendar")
    target = np.array([float(r["label"]) for r in rows])
    scores = {}
    losses = {}
    for model in MODELS:
        residual = np.array([float(r[model]) for r in rows]) - target
        if not np.isfinite(residual).all():
            raise ValueError(f"Nonfinite error for {model}")
        losses[model] = np.abs(residual)
        scores[model] = (float(losses[model].mean()), float(np.sqrt(np.mean(residual ** 2))))
    diff = np.column_stack([losses[left] - losses[right] for left, right in PAIRS.values()])
    calendar = np.full((len(ORIGINS), len(PAIRS)), np.nan)
    calendar[[ORIGINS.index(day) for day in dates]] = diff
    intervals = {k: block_intervals(calendar, k) for k in (4, 8, 12)}
    sensitivity = {}
    for name, mask in (("Outside calendar 2020", [not date.startswith("2020") for date in dates]),
                       ("Chain-weight era origins (1996Q1 onward)", [date >= "1996Q1" for date in dates])):
        sensitivity[name] = (sum(mask), diff[mask].mean(axis=0))
    return dates, scores, diff, intervals, sensitivity


def markdown(path):
    dates, scores, diff, intervals, sensitivity = summarize(path)
    lines = [
        "| Training / nowcast inputs | Origins | MAE | RMSE |",
        "| --- | ---: | ---: | ---: |",
    ]
    for model, label in MODELS.items():
        mae, rmse = scores[model]
        lines.append(f"| {label} | {len(dates)} | {mae:.4f} | {rmse:.4f} |")
    lines.extend(["", "| Paired contrast | MAE difference | 95% interval (8-quarter blocks) |",
                  "| --- | ---: | ---: |"])
    for i, label in enumerate(PAIRS):
        lo, hi = intervals[8][:, i]
        lines.append(f"| {label} | {diff[:, i].mean():+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=ROOT / "forecast_results.csv")
    parser.add_argument("--sensitivity", action="store_true")
    args = parser.parse_args()
    if args.sensitivity:
        dates, _, diff, intervals, sensitivity = summarize(args.rows)
        for k, bounds in intervals.items():
            print(f"End-to-end 95% interval, block {k}: [{bounds[0, 0]:+.6f}, {bounds[1, 0]:+.6f}]")
        for name, (n, estimates) in sensitivity.items():
            print(f"{name}, {n} origins, end-to-end MAE difference {estimates[0]:+.6f}")
    else:
        print(markdown(args.rows))
