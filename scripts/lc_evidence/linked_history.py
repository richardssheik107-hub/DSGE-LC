"""Cutoffs for linked same-code quotes, paid lots and marginal-utility support."""

from contextlib import contextmanager
from dataclasses import replace

import numpy as np


def terminal_price_bound(
    enter, middle, exit_price, branch_weight, log_first, log_second, band=0.01
):
    """Lower bound on a uniform log spot change with a fixed positive kernel.

    One code enters as a three-month quote, rolls to two months and then one.
    Only two lower revaluation limits are used. Prices, carry weights and
    returns must share the same numeraire and the same intermediate history.
    """
    j, h, f, w, a, b = np.broadcast_arrays(
        enter, middle, exit_price, branch_weight, log_first, log_second
    )
    if band < 0 or not np.isfinite(band) or not np.isfinite([j, h, f, w, a, b]).all():
        raise ValueError("finite prices, band and kernel required")
    other = j - w * h
    if np.any((w <= 0) | (w >= 1) | (other <= 0) | (h <= 0) | (f <= 0)):
        raise ValueError("invalid state-price contribution")
    slack = np.exp(band - a) - w
    return np.where(
        slack > 0,
        np.maximum(
            0.0,
            0.5
            * (b - band + np.log(other / f) - np.log(np.where(slack > 0, slack, 1.0))),
        ),
        np.inf,
    )


def locked_from_lots(paid, picked_next):
    """D-only locked inventory. A physical gate total cannot replace picked_next."""
    paid, picked_next = np.broadcast_arrays(paid, picked_next)
    if (
        np.any(paid < 0)
        or np.any(picked_next < 0)
        or not np.isfinite([paid, picked_next]).all()
    ):
        raise ValueError("nonnegative lots required")
    locked = 1285 / 2079 * paid + 200 / 693 * picked_next
    if np.any(locked < paid - 1.0e-12) or np.any(
        picked_next < (8 / 3 + 0.99) * paid - 1.0e-12
    ):
        raise ValueError("inconsistent inherited lots")
    return locked


def utility_rows(c0, children, bond, forward, prices, beta, tol=1.0e-8):
    """Inequalities A u<=0 for one weakly decreasing positive marginal utility.

    Rows use a staircase basis 1{c<=cutoff} at the union of all distinct
    observations. A positive final step is required for strict positivity.
    The forward position must be interior. Bond and price errors use their
    own denominators. Returns (cutoffs, constraints [root, test, step]).
    """
    m = np.asarray(c0, float)
    b, f = [np.asarray(v, float) for v in (bond, forward)]
    c, p = [np.asarray(v, float) for v in (children, prices)]
    if (
        m.ndim != 1
        or not len(m)
        or m.shape != b.shape
        or m.shape != f.shape
        or c.ndim != 2
        or c.shape != p.shape
        or len(c) != len(m)
        or not c.shape[1]
        or not 0 < beta < 1
        or tol < 0
        or not np.isfinite(tol)
        or any(np.min(v) <= 0 or not np.isfinite(v).all() for v in (m, c, b, f, p))
    ):
        raise ValueError("shape or positive domain")
    cuts = np.unique(np.r_[m, c.ravel()])
    parent = (m[:, None] <= cuts).astype(float)
    later = (c[:, :, None] <= cuts).astype(float)
    u = later.mean(1)
    d = beta * u - b[:, None] * parent
    g = ((p - f[:, None])[:, :, None] * later).mean(1)
    return cuts, np.stack(
        [d - tol * parent, -d - tol * parent, g - tol * u, -g - tol * u], axis=1
    )


@contextmanager
def ramp_trial(t, fraction):
    """Move effective service of the two ramp cohorts toward full availability.

    Stored controls and the original terminal rule are not recalibrated.
    The caller must re-solve the tree and audit E12, E14 and the dated book.
    """
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("invalid fraction")
    if "p" in vars(t.m) or "p" not in vars(t.m.base_model):
        raise ValueError("parameter shadowing or unsupported installation")
    owner = t.m.base_model
    prev = owner.p
    if tuple(prev.ramp_weights) != (0.45, 0.8):
        raise ValueError("requires the original two-cohort implementation")
    try:
        owner.p = replace(
            prev, ramp_weights=tuple(v + (1 - v) * fraction for v in prev.ramp_weights)
        )
        if t.m.p is not owner.p:
            raise ValueError("capacity block not linked")
        yield
    finally:
        owner.p = prev
