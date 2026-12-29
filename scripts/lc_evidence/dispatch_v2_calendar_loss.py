"""Compare one #819 calendar quote leg on the original 22 scoring months."""
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "references" / "lc_evidence_dispatch_v2_calendar_book_20261229.json"
FILES = [REG, Path(__file__).resolve()]
DATES = (
    "2024-08", "2024-09", "2024-10", "2024-11", "2024-12",
    "2025-01", "2025-02", "2025-03", "2025-05", "2025-06", "2025-07",
    "2025-08", "2025-09", "2025-10", "2025-11", "2025-12",
    "2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06",
)
FIRST = 8


def _omission_range(values):
    means = (values.sum() - values) / (len(values) - 1)
    return [float(means.min()), float(means.max())]


def _rule(prediction, observed, dates, model_abs_error):
    residual = prediction - observed
    absolute = np.abs(residual)
    squared = residual**2
    gain = squared - model_abs_error**2
    direction = np.sign(prediction) == np.sign(observed)
    wins = model_abs_error < absolute
    centered_p = prediction - prediction.mean()
    centered_o = observed - observed.mean()
    return {
        "mse": float(squared.mean()),
        "mae": float(absolute.mean()),
        "direction_hits": int(direction.sum()),
        "model_wins": int(wins.sum()),
        "model_ties": int(np.count_nonzero(model_abs_error == absolute)),
        "model_mse_gain": float(gain.mean()),
        "centered": {
            "squared_mean_error": float(residual.mean()**2),
            "prediction_variance": float(np.mean(centered_p**2)),
            "observed_variance": float(np.mean(centered_o**2)),
            "covariance": float(np.mean(centered_p * centered_o)),
            "centered_mse": float(np.mean((centered_p - centered_o)**2)),
        },
        "leave_one": {
            "mse": _omission_range(squared),
            "mae": _omission_range(absolute),
            "direction_hit_rate": _omission_range(direction),
            "model_win_rate": _omission_range(wins),
            "model_mse_gain": _omission_range(gain),
        },
        "worst_error_month": dates[int(np.argmax(absolute))],
        "most_influential_model_gain_month": (
            dates[int(np.argmax(np.abs(gain - gain.mean())))]
            if np.any(gain != gain[0]) else None
        ),
    }


def _panel(dates, observed, rules):
    model_abs_error = np.abs(rules["model"] - observed)
    return {
        "n": len(dates),
        "rules": {
            name: _rule(prediction, observed, dates, model_abs_error)
            for name, prediction in rules.items()
        },
    }


def compare(predicted, observed):
    """Aggregate model and benchmark log-spread losses for close or settlement."""
    predicted, observed = (np.asarray(value, dtype=float) for value in (predicted, observed))
    if predicted.shape != (len(DATES),) or observed.shape != (len(DATES),):
        raise ValueError("#819 requires one prediction and one outcome for each original month")
    if not (np.isfinite(predicted).all() and np.isfinite(observed).all()):
        raise ValueError("#819 log spreads must be finite")

    zero = np.zeros_like(observed)
    leave_one_out = (observed.sum() - observed) / (len(observed) - 1)
    full = {"model": predicted, "flat": zero, "leave_one_out_mean": leave_one_out}
    later = {
        "model": predicted[FIRST:],
        "flat": zero[FIRST:],
        "first_eight_mean": np.full(len(DATES) - FIRST, observed[:FIRST].mean()),
        "expanding_mean": np.cumsum(observed)[FIRST - 1:-1] / np.arange(FIRST, len(DATES)),
        "previous_scored_month": observed[FIRST - 1:-1],
    }
    return {
        "retrospective": True,
        "leave_one_out_mean_descriptive": True,
        "previous_scored_month_gap": {
            "target": "2025-05", "previous_scored": "2025-03", "unscored": "2025-04",
        },
        "leave_one_forecasts_held_fixed": True,
        "all_22": _panel(DATES, observed, full),
        "last_14": _panel(DATES[FIRST:], observed[FIRST:], later),
    }
