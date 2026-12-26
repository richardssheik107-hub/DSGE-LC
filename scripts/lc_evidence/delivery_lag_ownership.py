"""#595. Ownership bounds and delivery floors at fixed gross production."""
from numbers import Real
from pathlib import Path

import numpy as np

from .record import ROOT, read, require

REG = ROOT/'references/lc_evidence_delivery_lag_ownership_20261226.json'
FILES = [REG, Path(__file__).resolve()]
PLAN = read(REG)
EPS = PLAN['tolerance']
KINDS = ('full', 'client', 'free', 'same', 'separate')
TESTS = ('level', 'direction')
FLOORS = ('scheduled_floor', 'flexible_floor')
KEYS = ('feasible', *(f'{k}_{t}' for k in KINDS for t in TESTS), *FLOORS)


def validate(counts, n):
    """Validate a single indicator row or the sums from n dates."""
    require(type(n) is int and n >= 0 and isinstance(counts, dict) and set(counts) == set(KEYS)
            and all(type(v) is int and 0 <= v <= n for v in counts.values()),
            'Registered nonnegative integer counts only')
    feasible = counts['feasible']
    for test in TESTS:
        full, client, free, same, separate = (counts[f'{kind}_{test}'] for kind in KINDS)
        require(max(full, client, free) <= same <= separate <= feasible,
                'Nested ownership supports at fixed production')
    require(all(counts[k] <= feasible for k in FLOORS), 'Delivery floors require feasible production')


def vertices(a, y, data):
    """Common mixtures for all columns. Two linear equalities need at most two rows."""
    exact = data[a == y]
    left, right = a < y, a > y
    if not left.any() or not right.any():
        return exact
    lo, hi = a[left, None], a[None, right]
    weight = (y-lo)/(hi-lo)
    require(np.all((0. <= weight) & (weight <= 1.))
            and np.allclose((1.-weight)*lo+weight*hi, y, atol=1.e-12, rtol=1.e-14),
            'Fixed-output convex weights')
    w = weight[:, :, None]
    mixes = (1.-w)*data[left, None, :]+w*data[None, right, :]
    return np.concatenate((exact, mixes.reshape(-1, data.shape[1])))


def direction(lo, hi, b):
    if b > EPS:
        return hi > EPS
    if b < -EPS:
        return lo < -EPS
    return lo <= EPS and hi >= -EPS


def assess(a, opening, closing, reserved0, reserved1, scheduled, flexible, loss, y, b, tau):
    """Return binary flags only. Inputs are one date's quantities in prior-output units."""
    arrays = (a, opening, closing, reserved0, reserved1, scheduled, flexible, loss)
    require(PLAN['id'] == 595 and EPS == 1.e-8 and
            all(isinstance(z, np.ndarray) and z.dtype.kind == 'f' and z.ndim == 1
                and z.shape == a.shape and z.size and np.isfinite(z).all() for z in arrays),
            'Aligned nonempty finite real floating-point vectors')
    require(all(isinstance(z, Real) and not isinstance(z, bool) and np.isfinite(float(z))
                for z in (y, b, tau)) and y >= 0 and 0 <= tau <= 1,
            'Finite targets and admissible ownership fraction')
    y, b, tau = map(float, (y, b, tau))
    a, opening, closing, reserved0, reserved1, scheduled, flexible, loss = (
        z.astype(float, copy=False) for z in arrays)
    require(all(np.all(z >= 0.) for z in arrays)
            and np.all(reserved0 <= opening+EPS) and np.all(reserved1 <= closing+EPS)
            and np.all(loss <= opening+EPS), 'Physical inventory, custody and loss bounds')
    delta = closing-opening
    require(np.all(np.abs(delta-a+scheduled+flexible+loss) <= EPS),
            'Every branch must satisfy physical flow conservation')
    counts = dict.fromkeys(KEYS, 0)
    if not a.min() <= y <= a.max():
        return counts

    # Keep delivery and spoilage together under exactly the same weights.
    data = np.column_stack((delta, reserved0, reserved1, scheduled+loss, flexible+loss))
    candidates = vertices(a, y, data)
    require(len(candidates) and np.isfinite(candidates).all(), 'Finite production slice')
    full, r0, r1, fixed, spot = candidates.T
    client = full+tau*(r0-r1)
    free = full+(r0-r1)
    # For fixed weights, the common fraction connects full to free. Independent
    # endpoint fractions attain the lower and upper bounds at (0,1) and (1,0).
    # Varying weights and fractions continuously fills the whole interval.
    bounds = {k:(z.min(), z.max()) for k, z in zip(KINDS[:3], (full, client, free), strict=True)}
    bounds['same'] = min(full.min(), free.min()), max(full.max(), free.max())
    bounds['separate'] = (full-r1).min(), (full+r0).max()
    counts['feasible'] = 1
    for kind, (lo, hi) in bounds.items():
        counts[kind+'_level'] = int(lo <= b+EPS and hi >= b-EPS)
        counts[kind+'_direction'] = int(direction(lo, hi, b))
    counts['scheduled_floor'] = int(fixed.min() > y-b+EPS)
    counts['flexible_floor'] = int(spot.min() > y-b+EPS)
    validate(counts, 1)
    return counts
