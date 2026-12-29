"""#803. Pure market comparison, conditional on a complete upstream pilot audit."""
from pathlib import Path

import numpy as np

from . import dispatch_forecast_score as score
from .record import ROOT, require

REG = ROOT / "references/lc_evidence_dispatch_pool_trial_20261229.json"
FILES = [*score.FILES, REG, Path(__file__).resolve()]
DAYS = ("2025-05", "2025-08", "2025-12", "2026-01", "2026-03")
MARKET = ("spot", "output", "stock", "basis")
SIZES = (64, 64, 64, 64, 512)
TOL = 1.e-10


def _array(value, shape):
    require(not np.ma.isMaskedArray(value), "No masked observations or branches")
    a = np.asarray(value)
    require(a.shape == shape and a.dtype.kind in "fiu", "Complete real four-column calendar")
    a = np.asarray(a, dtype=np.float64)
    require(np.isfinite(a).all(), "Only finite values are scoreable")
    return a


def _point(a, y):
    # Same unscaled V-statistic, including diagonal draws, and exact hit rules as #733.
    result = score.metrics(a, y, np.zeros(4))
    mean = a.mean(axis=0)
    error = np.abs(mean-y)
    require(np.isfinite([result[k] for k in ("energy", "distance", "half_spread")]).all()
            and np.isfinite(error).all(), "Finite scores and mean errors")
    return dict(mean=mean.tolist(), absolute_error=error.tolist(), stock_error=float(error[2]),
                direction=result["direction"].tolist(), joint_sign=bool(result["joint_sign"]),
                joint_close=bool(result["joint_close"]), branch_joint_close=float(result["probability"]),
                energy=float(result["energy"]), distance=float(result["distance"]),
                half_spread=float(result["half_spread"]))


def _summary(points):
    return dict(energy=float(np.mean([p["energy"] for p in points])),
                mae=np.mean([p["absolute_error"] for p in points], axis=0).tolist(),
                direction=np.sum([p["direction"] for p in points], axis=0).tolist(),
                joint_sign=sum(p["joint_sign"] for p in points),
                joint_close=sum(p["joint_close"] for p in points))


def _gates(months, change):
    # Differences are pooled minus D. A change exactly at the threshold is not a tie.
    def stock(day):
        return months[day]["change"]["absolute_error"][2]

    def retained(hit):
        return all(not months[day]["d"][hit] or months[day]["pool"][hit] for day in DAYS)

    checks = dict(dec_stock_improved=stock("2025-12") <= -TOL,
                  jan_stock_improved=stock("2026-01") <= -TOL,
                  may_stock_no_worse=stock("2025-05") < TOL,
                  no_joint_direction_lost=retained("joint_sign"),
                  no_joint_close_lost=retained("joint_close"),
                  no_energy_deterioration=change["energy"] < TOL,
                  no_price_deterioration=change["mae"][0] < TOL,
                  no_basis_deterioration=change["mae"][3] < TOL)
    return dict(checks, score_go_forward=all(checks.values()))


def compare(truth, d, pool):
    """Return private JSON-ready results for the five ordered, complete months.

    Each arm has the same #733 address layout. Columns are dlogP, dlogQ,
    dlogS, log(F/P). Weight branches within date, then weight dates equally.
    Callers certify the dates, address identities, positive domains and all
    40 paired solves before calling. score_go_forward covers market tests only.
    """
    y = _array(truth, (len(DAYS), len(MARKET)))
    panels = {}
    for arm, data in (("d", d), ("pool", pool)):
        require(isinstance(data, (tuple, list)) or (isinstance(data, np.ndarray) and data.ndim > 0
                and not np.ma.isMaskedArray(data)),
                "Ordered list of monthly arrays")
        require(len(data) == len(DAYS), "No partial pilot or additional months")
        panels[arm] = [_array(a, (n, len(MARKET))) for a, n in zip(data, SIZES, strict=True)]

    months = {}
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for i, day in enumerate(DAYS):
            old, new = (_point(panels[arm][i], y[i]) for arm in ("d", "pool"))
            delta = dict(energy=new["energy"]-old["energy"],
                         absolute_error=[b-a for a, b in zip(old["absolute_error"], new["absolute_error"],
                                                             strict=True)])
            months[day] = dict(n=SIZES[i], truth=y[i].tolist(), d=old, pool=new, change=delta)
        summary = {arm: _summary([m[arm] for m in months.values()]) for arm in ("d", "pool")}
        change = dict(energy=float(np.mean([m["change"]["energy"] for m in months.values()])),
                      mae=np.mean([m["change"]["absolute_error"] for m in months.values()], axis=0).tolist())
    return dict(dates=list(DAYS), fields=list(MARKET), months=months, summary=summary,
                change=change, gates=_gates(months, change))
