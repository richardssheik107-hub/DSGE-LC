"""#726. Two-date physical bounds. No re-solution of prices, costs or choices."""
from pathlib import Path
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from .record import require

FILES = [Path(__file__).resolve()]
A, B, EPS = .99, .01, 1.e-9


def box(first, second=None):
    """Shared survey levels, scaled by the printed pre-target output."""
    p, hp, q, hq, s, hs, t, ht = first
    levels = [(p, hp), (q, hq), (s, hs), (t, ht)]
    if second is not None:
        require(tuple(second[:2]) == (q, hq) and tuple(second[4:6]) == (t, ht),
                'One common production and inventory endpoint')
        levels.extend((second[2:4], second[6:8]))
    v, h = np.array(levels).T/p
    require(np.isfinite(v+h).all() and (v > h).all() and (h > 0.).all(),
            'Positive measurements and widths')
    return v, v-h, v+h


def constraints(panel, survey, match, displace=False, dedicated=True):
    """Return affine inequalities for each branch.

    Variables are z, d, then the survey levels from box. In matched mode
    z and d use printed pre-target tonnes as unit and model quantities are
    multiplied by the latent prior Q, so all physical identities stay linear.
    Frozen mode keeps z and d in D prior-Q units. Eliminate survey Q separately
    from each ratio, retaining the *same* intermediate stock for both dates.
    """
    mid, low, high = survey
    paired = len(mid) == 6
    q, stock, free, flex, batch, picked, opening = (panel[k] for k in
        ('q', 'physical', 'free', 'flex', 'batch', 'picked', 'prev_physical'))
    n = len(q)
    basis = np.eye(len(mid)+3)[None, :, :]
    z, d, p, q1, s0, s1, *tail = np.moveaxis(basis, 1, 0)
    one = tail.pop()
    if paired:
        q2, s2 = tail
    unit = p if match else one
    rows = []

    def add(*terms):
        rows.extend(np.broadcast_to(t, (n, len(mid)+3)) for t in terms)

    def amount(x, j):
        return x[:, j:j+1]*unit

    add(-z, z-amount(flex, 0), -d, d-(amount(flex, 1) if paired and displace else 0.))
    carry = amount(opening, 0)
    for j in range(1+int(paired)):
        start, end = (s0, s1) if not j else (s1, s2)
        out = (q1 if not j else q2) if match else amount(q, j)
        pickup = amount(flex, j) + (A*z-d if j else -z)
        change = out-amount(picked, j)-pickup-(1.-A)*carry
        carry = carry+change
        available = carry-amount(stock-free, j)
        add(amount(batch, j)-out, (z if not j and dedicated else 0.)-available)
        if match:
            add(end-start-B*out-change, change-end+start-B*out)
        else:
            a, b, r = (2, 3, 1) if not j else (3, 5, 4)
            require(low[b] > high[a] or high[b] < low[a], 'Known sign across rounded endpoints')
            upper, lower = (high[r], low[r]) if low[b] > high[a] else (low[r], high[r])
            add((end-start)*out[:, -1:]/upper-B*out-change,
                change-(end-start)*out[:, -1:]/lower-B*out)
    return np.stack(rows, axis=1)


def feasibility(rows, survey, rounded):
    """Center by interval intersection, then solve ambiguous rounded cases only.

    After projection of survey coordinates, separately maximizing slack in
    each inequality gives a necessary screen. A screen hit never counts as a
    witness unless all rows are feasible at the same printed levels.
    """
    mid, lo, hi = survey
    matrix, constant = rows[:, :, 2:-1], rows[:, :, -1]
    coeff = np.rint(rows[:, :, :2])
    require(np.max(abs(rows[:, :, :2]-coeff)) < EPS, 'Unit ledger coefficients')
    a, b = coeff.transpose(2, 0, 1)
    require(np.isin(a, (-1., 0., 1.)).all() and np.isin(b, (-1., 0., 1.)).all()
            and np.all((a*b == 0.) | (a*b == -1.)), 'Only z, d and d-z constraints')

    def possible(rhs):
        def bound(i, j):
            return np.where((a == i) & (b == j), rhs, np.inf).min(1)
        zhi, zlo = bound(1, 0), -bound(-1, 0)
        dhi, dlo = bound(0, 1), -bound(0, -1)
        upper, lower = bound(-1, 1), -bound(1, -1)
        return ((zlo <= zhi+EPS) & (dlo <= dhi+EPS) & (bound(0, 0) >= -EPS)
                & (np.maximum(lower, dlo-zhi) <= np.minimum(upper, dhi-zlo)+EPS))

    rhs = -constant-matrix@mid
    result = possible(rhs)
    if not rounded:
        return result
    candidates = possible(rhs+abs(matrix)@(hi-mid)) & ~result
    bounds = [(0., None)]*2+list(zip(lo, hi, strict=True))
    with catch_warnings():
        filterwarnings('ignore', message='Unrecognized options detected.*threads.*', category=OptimizeWarning)
        for i in np.flatnonzero(candidates):
            terms = rows[i, :, :-1]
            ans = linprog(np.zeros(len(bounds)), A_ub=terms, b_ub=-constant[i], bounds=bounds,
                          method='highs-ds', options=dict(threads=1, primal_feasibility_tolerance=1.e-10,
                                                         dual_feasibility_tolerance=1.e-10))
            if ans.status == 2:
                continue
            require(ans.status == 0 and np.isfinite(ans.x).all() and min(ans.x[:2]) >= -EPS
                    and (ans.x[2:] >= lo-EPS).all() and (ans.x[2:] <= hi+EPS).all()
                    and (terms@ans.x+constant[i] <= EPS).all(), 'Joint printed-endpoint witness')
            result[i] = True
    return result


def screen(panel, survey, match, displace=False, dedicated=True):
    raw = constraints(panel, survey, match, displace, dedicated)
    center = (survey[0],)*3
    exact = feasibility(raw if match else constraints(panel, center, match, displace, dedicated), center, False)
    full = feasibility(raw, survey, True)
    require((full >= exact).all(), 'Center contained in rounding set')
    return exact, full
