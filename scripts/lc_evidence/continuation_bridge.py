"""Necessary continuation checks, not a replacement for the 32 model rows."""

from itertools import product

import numpy as np


def admissible_faces():
    """Three traders, common symmetric volume, and zero aggregate holdings.

    A trader at an upper (lower) bound is assigned +1 (-1). An assigned
    interior trader can still end up at equality, requiring an original check.
    """
    return tuple(
        face
        for face in product((-1, 0, 1), repeat=3)
        if max(face.count(1), face.count(-1)) <= 1
    )


def local_rows(gap, position, face, volume, p_ref, q_ref):
    """Smooth extension for a trial direction only. Do not use to accept a step."""
    if tuple(face) not in admissible_faces() or min(volume, p_ref, q_ref) <= 0:
        raise ValueError("invalid active set or normalization")
    f = np.asarray(face)
    return np.where(
        f == 0, np.asarray(gap) / p_ref, (np.asarray(position) - volume * f) / q_ref
    )


def book_error(gap, position, volume, p_ref, q_ref):
    """Independent box KKT and clearing errors, not the live_quota merit rows."""
    h = np.asarray(position, dtype=float) / q_ref
    g = np.asarray(gap, dtype=float) / p_ref
    if h.shape != g.shape or h.shape[-1] != 3 or min(volume, p_ref, q_ref) <= 0:
        raise ValueError("invalid book")
    if not np.isfinite(h).all() or not np.isfinite(g).all():
        raise ValueError("nonfinite book")
    cap = volume / q_ref
    return h - np.clip(h + g, -cap, cap), h.sum(axis=-1)


def debt_intervals(
    worker_mu,
    worker_consumption_band,
    capital_cost,
    normalized_shadow,
    tolerance=1.0e-8,
):
    """Necessary raw E16/E35 intervals at positive investment, both bonds interior.

    worker_mu is beta E[1/c_worker_next]. The worker consumption interval
    already accounts for the tolerance on labour. The producer's normalized
    shadow averages V_B2_next using probabilities times marginal utility,
    dividing by the expected marginal utility. Probabilities appear once.
    With child consumption fixed its value is independent of parent consumption.
    """
    a = np.asarray(worker_mu, dtype=float)
    lo, hi = np.asarray(worker_consumption_band, dtype=float)
    k = np.asarray(capital_cost, dtype=float)
    v = np.asarray(normalized_shadow, dtype=float)
    if (
        not np.isfinite(tolerance)
        or not tolerance > 0
        or np.any(lo > hi)
        or any(not np.isfinite(x).all() or np.any(x <= 0) for x in (a, lo, hi, k, v))
    ):
        raise ValueError("requires strictly positive interior quantities")
    worker = (a * lo - tolerance, a * hi + tolerance)
    # abs(cost - E[M] v) <= tol and abs(q - E[M]) <= tol.
    producer = ((k - tolerance) / v - tolerance, (k + tolerance) / v + tolerance)
    separation = np.maximum(
        0.0, np.maximum(worker[0] - producer[1], producer[0] - worker[1])
    )
    return worker, producer, separation
