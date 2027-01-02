"""Replay a synthetic benchmark or authorized signed monthly history on local disk.

No licensed input or date-by-date output is shipped. Use python -m to run.
"""

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from .compact_bounds import stock_test
from .compact_market import SIGNS, Policy, Specification


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as fd:
        return list(csv.DictReader(fd))


def calibrate(calendar, opening_file):
    """Use pre-period observations, without projecting target residuals."""
    if (
        fingerprint(calendar)
        != "7dad93515e75478a28f92a05e6896fe597853b660ddaab2faaf25cc018067902"
    ):
        raise ValueError("calendar version")
    if (
        fingerprint(opening_file)
        != "4268b9d7b0992eb1c5ba766cd88f86a7c1d574d2ad9db07c6f4e1713d6cf35d4"
    ):
        raise ValueError("opening version")
    dates = np.arange("2020-01", "2024-08", dtype="datetime64[M]").astype(str)
    pre = [r for r in _rows(calendar) if dates[0] <= r["month"] <= dates[-1]]
    if [r["month"] for r in pre] != list(dates):
        raise ValueError("missing or duplicated pre-period")
    early = [
        r for r in _rows(opening_file) if "2024-01" <= r["opening_month"] <= "2024-05"
    ]
    if [r["opening_month"] for r in early] != list(dates[48:53]):
        raise ValueError("opening coverage")
    if any(
        not r[k] or r[k] >= "2024-08"
        for r in early
        for k in ("inventory_url_day", "q_release")
    ):
        raise ValueError("late pre-period release")

    def col(name):
        return np.array([float(r["inputs_" + name]) for r in pre])

    t = np.arange(len(dates))
    X = np.stack(
        [np.ones(len(t)), (t - 27) / 12, np.sin(t * np.pi / 6), np.cos(t * np.pi / 6)],
        axis=1,
    )

    def residual(level):
        y = np.log(level)
        return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]

    def proxy(level):
        z = residual(level)
        a, b = z[:-1], z[1:]
        r = (a @ b) / (a @ a)
        return r, np.std(b - r * a, ddof=1)

    rho, a = proxy(col("lfp_t") / col("days"))
    alt, _ = proxy(col("battery_install_gwh") / col("days"))
    _, c = proxy(col("sc6_cny_t") / col("cpi"))
    target = float(np.median([float(r["opening"]) for r in early]))
    physical = np.stack(
        [
            residual(col("lc_spot_cny_t") / col("cpi")),
            residual(col("lc_output_total_t")),
        ]
    )
    spec = Specification(rho=rho, demand=a / 4, material=c / 4, target=target)
    return spec, alt, np.cov(np.diff(physical, axis=1))


def observations(previous, current):
    """Two revisions use the same delivery codes across the quotation dates."""
    return np.log(
        current[..., [0, 1, 2, 5, 5, 6]]
        / np.stack(
            (
                previous[..., 0],
                previous[..., 1],
                previous[..., 2],
                current[..., 0],
                previous[..., 6],
                previous[..., 7],
            ),
            axis=-1,
        )
    )


def calendar_data(history, curves):
    if (
        fingerprint(history)
        != "06b655a19b6371f1b9ccfe1f6a999d4678fb5c4910990a365c92efb9268554cd"
    ):
        raise ValueError("history version")
    if (
        fingerprint(curves)
        != "613da48cd4f560ec83a742b5ef5ec4817a7008ca90120ae2920acfadb1f4eace"
    ):
        raise ValueError("curve version")
    with (
        np.load(history, allow_pickle=False) as h,
        np.load(curves, allow_pickle=False) as c,
    ):
        dates, windows = h["dates"], h["sequence2"]
        y = h["m_tar1"][..., [0, 1, 2, 3, 5, 6]]
        raw = c["truth"]
    calendar = np.arange("2024-07", "2026-07", dtype="datetime64[M]").astype(str)
    if list(dates) != [m for m in calendar[1:] if m != "2025-04"]:
        raise ValueError("frozen calendar")
    t = np.searchsorted(calendar, dates)
    if list(windows) != [*range(7), *range(8, 18), 19, 20] or not np.all(
        t[windows + 1] == t[windows] + 1
    ):
        raise ValueError("continuation window")
    if not np.allclose(y, raw[:, :, :6], rtol=0, atol=1e-12):
        raise ValueError("target mismatch")
    basis = np.full((24, 2), np.nan)
    basis[t] = y[:, :, 3]
    for i, prev in zip(t, raw[:, :, 6]):
        if np.isfinite(basis[i - 1]).all() and np.max(abs(basis[i - 1] - prev)) > 1e-12:
            raise ValueError("entry date mismatch")
        basis[i - 1] = prev
    if not np.isfinite(basis).all():
        raise ValueError("basis gap")
    return t, windows, y, basis


def paths(p, t, windows, basis, count=512, seed=270102):
    """Resample only after making the forecast. A window never updates mid-way."""
    rng = np.random.default_rng(seed)
    eps = SIGNS[rng.integers(0, 16, (144, count))]
    x = np.zeros((count, 7))
    for shock in eps[:120]:
        x = p.step(x, shock)
    pre, post = [], []
    for day, shock in enumerate(eps[120:]):
        x = p.step(x, shock)
        pre.append(x)
        now = p.levels(x)
        logw = -0.5 * ((np.log(now[:, 5] / now[:, 0]) - basis[day]) / 0.03) ** 2
        w = np.exp(logw - logw.max())
        idx = np.searchsorted(
            np.cumsum(w / w.sum()), (rng.random() + np.arange(count)) / count
        )
        x = x[idx]
        post.append(x)
    before = p.levels(np.array(post)[t - 1])
    current = np.array(pre)[t]
    first = observations(before, p.levels(current))
    child = p.step(current[windows], eps[121 + t[windows]])
    second = observations(p.levels(current[windows]), p.levels(child))
    return first, np.stack((first[windows], second), axis=2)


def score(samples, observed):
    """Average equally across months. This is a support count, not a hit rate."""
    if len(samples) != len(observed):
        raise ValueError("different number of windows")
    es, any_four, any_all = [], [], []
    for draws, truth in zip(samples, observed):
        err = draws - truth
        core = err[..., :4].reshape(len(draws), -1)
        valid = (np.sign(draws) == np.sign(truth)) & (np.abs(err) <= 0.01)
        any_four.append(valid[..., :4].reshape(len(draws), -1).all(axis=1).any())
        any_all.append(valid.reshape(len(draws), -1).all(axis=1).any())
        es.append(np.linalg.norm(core, axis=1).mean() - 0.5 * cdist(core, core).mean())
    return {
        "periods": len(es),
        "energy": float(np.mean(es)),
        "four": int(sum(any_four)),
        "six": int(sum(any_all)),
    }


def verify(p):
    other = Policy(p.s, "euler")
    distance = max(abs(p.U - other.U).max(), abs(p.F - other.F).max())
    states = p.step(np.zeros(7), SIGNS)
    residual = p.check(states).max()
    if max(distance, residual) > 1e-10:
        raise ArithmeticError("independent solution check")
    return {
        "radius": p.radius,
        "coefficients": float(distance),
        "residual": float(residual),
        "reachable": p.support(),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("calendar", "openings", "history", "curves"):
        cli.add_argument("--" + opt, type=Path)
    args = cli.parse_args()
    if not any(vars(args).values()):
        print(json.dumps(verify(Policy(Specification())), indent=2))
        return
    if not all(vars(args).values()):
        cli.error("provide all four local inputs")
    s, alt, target = calibrate(args.calendar, args.openings)
    t, win, y, basis = calendar_data(args.history, args.curves)
    result = {}
    for label, case in (
        ("base", replace(s, release=0)),
        ("news", s),
        ("alternate_proxy", replace(s, rho=alt)),
    ):
        p = Policy(case)
        result[label] = verify(p)
        for j, name in enumerate(("close", "settle")):
            a, b = paths(p, t, win, basis[:, j])
            result[label][name] = {
                "monthly": score(a, y[:, j]),
                "late": score(a[8:], y[8:, j]),
                "adjacent": score(b, y[np.stack([win, win + 1], axis=1), j]),
            }
    result["adverse_stock_horizon"] = stock_test(Policy(s), target).get(
        "first_exclusion"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
