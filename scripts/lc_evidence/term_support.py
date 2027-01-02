"""Aggregate checks for #1017 with a separately authorized, frozen D input.

This is a tangent-space diagnostic. It never fits a model or exports trade data.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ARCHIVE = "06b655a19b6371f1b9ccfe1f6a999d4678fb5c4910990a365c92efb9268554cd"
BAND = 0.01
EPS = 1e-8
PAD = 1e-11


def check(value, reason):
    if not value:
        raise ValueError(reason)


def verify_roll(x):
    """Rows are dates. Columns contain levels or aligned derivatives."""
    check(np.isfinite(x).all(), "nonfinite reading")
    gap = x[..., 5, :] - x[..., 0, :] - x[..., 3, :] + x[..., 14, :]
    check(np.max(abs(gap)) < 1e-10, "near-leg identity")
    if x.shape[1] == 2:
        first, second = x[:, 0], x[:, 1]
        mid = first[:, 6] + first[:, 15] - first[:, 0]
        check(np.max(abs(mid - second[:, 14])) < 1e-10, "inconsistent middle quote")
        check(np.max(abs(first[:, :, 12:15])) < 1e-10, "anticipation")


def support_rank(blocks):
    """Eliminate window-specific responses before stacking common parameters."""
    check(np.isfinite(blocks).all(), "nonfinite Jacobian")
    n = np.linalg.norm(blocks[:, :, :8].reshape(-1, 8), axis=0)
    scale = np.where(n > 0, n, 1.)
    residuals = []
    for block in blocks:
        hidden = block[:, 8:]
        norm = np.linalg.norm(hidden, axis=0)
        u, s, _ = np.linalg.svd(hidden / np.where(norm > 0, norm, 1.))
        r = np.count_nonzero(s > 1e-11 * max(1., s.max(initial=0.)))
        residuals.append(u[:, r:].T @ (block[:, :8] / scale))
    stacked = np.vstack(residuals)
    vals = np.linalg.svd(stacked, compute_uv=False)
    return {"contrasts": len(stacked), "rank": int(sum(vals > 1e-8))}


def readout(x, legs, fixed):
    """Fixed means a measurement conditional on the two initial relative quotes.

    It neither forces those quotes on the underlying equilibrium nor adds a fit
    to them. For period two, the original intermediate quotation must roll.
    """
    rows = []
    for j, period in enumerate(x.transpose(1, 0, 2, 3)):
        rows.extend(period[:, i] for i in range(4))
        if legs in ("both", "near") and not (fixed and (j == 0 or legs == "both")):
            rows.append(period[:, 5])
        if legs in ("both", "far"):
            rows.append(period[:, 6] + (period[:, 15] if fixed and j == 0 else 0.))
    return np.stack(rows, axis=1)


def separation(x, target, radius):
    """Return one conservative certificate per address and leg.

    Eight core rows A bound eight free nuisance coordinates. For each quote row
    q, v=qV with V an approximate inverse. Bound the contribution of q-vA,
    including near-collinearity. A strictly positive margin proves exclusion.
    Nonpositive or uncertified entries are inconclusive. No probability claim.
    """
    check(x.shape[1:] == (2, 23, 17) and target.shape == (len(x), 2, 7), "layout")
    check(np.isfinite(x).all() and np.isfinite(target).all(), "nonfinite input")
    check(0 <= radius <= .001, "outside the registered local experiment")
    center = target[:, :, :4]
    lo = np.where(center >= 0., np.maximum(center - BAND, 0.), center - BAND)
    hi = np.where(center <= 0., np.minimum(center + BAND, 0.), center + BAND)
    mid = ((lo + hi) / 2 - x[:, :, :4, 0]).reshape(-1, 8, 1)
    half = ((hi - lo) / 2 + EPS).reshape(-1, 8, 1)
    core = x[:, :, :4, 1:].reshape(-1, 8, 16)
    quote = x[:, :, 5:7, 1:].reshape(-1, 4, 16)
    a, q = core[:, :, 8:], quote[:, :, 8:]
    k, kq = core[:, :, :8], quote[:, :, :8]
    v0 = np.linalg.pinv(a, rcond=1e-14)
    eta = (abs(np.eye(8) - v0 @ a) + PAD * (1 + abs(v0) @ abs(a))).sum(2).max(1)
    rhs = abs(mid) + half + radius * abs(k).sum(2, keepdims=True)
    norm = (abs(v0) @ rhs).max(1) * (1 + 8 * PAD) / np.maximum(1 - eta[:, None], PAD)
    v = q @ v0
    wanted = (target[:, :, 5:7] - x[:, :, 5:7, 0]).reshape(-1, 4, 1)
    rem = (abs(q - v @ a) + PAD * (abs(q) + abs(v) @ abs(a))).sum(2)
    effects = (abs(kq - v @ k) + PAD * (abs(kq) + abs(v) @ abs(k))).sum(2)
    width = BAND + EPS + abs(v) @ half
    dot_pad = PAD * (1 + width + abs(wanted) + abs(v) @ abs(mid))
    gap = (abs(wanted - v @ mid) - width - dot_pad)[:, :, 0]
    margin = gap - (1 + PAD) * (rem * norm + radius * effects)
    margin[eta >= 1 - PAD] = np.nan
    return margin


def order_conflict(level, intent, target, idx):
    """One unrestricted order displacement per history, checked before aggregation.

    A quoted pair may move together even when the needed correction does not.
    Hence check the *residual* at each address separately.
    """
    slope = intent[:, 5:7, 0]
    check(np.isfinite(slope).all() and np.isfinite(target).all(), "invalid prices or slopes")
    check(np.isfinite(level).all(), "invalid levels")
    opposed = (slope[:, 0] > EPS) & (slope[:, 1] < -EPS)
    months = np.unique(idx)
    out = {"months": len(months), "opposite_derivative": int(opposed.sum())}
    for j, mark in enumerate(("close", "settle")):
        prices = target[:, j, 5:7]
        diff = prices - level[:, 5:7]
        both_up = (diff > BAND + EPS).all(1)
        both_down = (diff < -BAND - EPS).all(1)
        failed = opposed & (both_up | both_down)
        same = (prices[:, 0] * prices[:, 1]) > 0.
        for i in months:
            check(np.max(np.ptp(prices[idx == i], axis=0)) < 1e-10, "inconsistent targets")
        out[mark] = {
            "same_observed_sign": sum(bool(same[idx == i].all()) for i in months),
            "same_correction_impossible": sum(bool(failed[idx == i].all()) for i in months)
        }
    return out


def summary(path):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == ARCHIVE, "unexpected archive")
    out = {}
    with np.load(path, allow_pickle=False) as f:
        for periods in (1, 2):
            suffix = str(periods)
            seq = f["sequence" + suffix]
            idx = f["idx" + suffix][:, 0] // 8
            check(len(seq) == (22 if periods == 1 else 19), "window count")
            check(len(idx) == (1856 if periods == 1 else 9728), "history count")
            check(np.array_equal(np.unique(idx), seq), "window order")
            level = f["level" + suffix]
            params = f["parameter" + suffix]
            latent = np.concatenate([f["intent" + suffix], f["initial" + suffix]], axis=-1)
            targets = f["tar" + suffix]
            if periods == 1:
                out["order"] = order_conflict(level, latent, targets, idx)
            for step in (0, 1):
                x = np.concatenate([level[..., None], params[..., step, :], latent], axis=-1)
                if periods == 1:
                    x = x[:, None]
                verify_roll(x)
                avg = np.stack([x[idx == j, :, :, 1:].mean(axis=0) for j in seq])
                results = {}
                for legs in ("none", "near", "far", "both"):
                    for fixed in (False, True):
                        mode = "given" if fixed else "endogenous"
                        results[mode + "_" + legs] = support_rank(readout(avg, legs, fixed))
                if periods == 2:
                    for mark, label in enumerate(("close", "settle")):
                        for radius in (0., .0005, .001):
                            margins = separation(x, targets[:, :, mark], radius)
                            fail = (margins > 0).any(1)
                            results[f"{label}_{radius}"] = {
                                "unresolved_rows": int(sum(~np.isfinite(margins).all(1))),
                                "histories_excluded": int(fail.sum()),
                                "windows_excluded": sum(bool(fail[idx == i].all()) for i in seq)
                            }
                out[f"months_{periods}_step_{step}"] = results
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--history", type=Path, required=True)
    print(json.dumps(summary(cli.parse_args().history), indent=2, allow_nan=False))
