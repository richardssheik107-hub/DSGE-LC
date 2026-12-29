"""#835. Two observed capacity paths with unrelated opening cohorts.

The fixed-share test constrains only starts dated in the window. It does
not require proportional opening stocks, construction pipelines or output.
Radii are natural logs. No estimation or equilibrium solve is involved.
"""
from math import exp
from pathlib import Path

import numpy as np

from . import dispatch_industry_cohorts as cohorts
from .record import ROOT, require

REG = ROOT/'references/lc_evidence_dispatch_industry_invest_20261229.json'
FILES = list(dict.fromkeys([*cohorts.FILES, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_invest.py']))
MODES = ('fixed', 'independent', 'zero')
parameters = cohorts.parameters
TOL, WIDTH = cohorts.TOL, cohorts.WIDTH


def _matrix(G, lo, hi, radius, mode):
    """A x <= b, x >= 0. For each line stack n lower then n upper rows.

    Columns start with two ordinary cohort vectors, in separate line units.
    For fixed shares append 5+5 scaled initial stocks, common scaled starts,
    then two nonnegative multipliers summing to one. The ordinary vectors
    are necessary even when a multiplier vanishes: without them the missing
    line could have *no* admissible path at all.
    """
    n, k = G.shape
    size = 5 if mode == 'zero' else k
    fixed = mode == 'fixed'
    width = 2*size+(10+k-5+2 if fixed else 0)
    height = 4*n+(4*n+2 if fixed else 0)
    A = np.zeros((height, width))
    b = np.zeros(height)
    low, high = exp(-radius)*lo, exp(radius)*hi
    D = np.vstack((-G, G))
    for i in range(2):
        block = slice(2*n*i, 2*n*(i+1))
        A[block, i*size:(i+1)*size] = D[:, :size]
        b[block] = np.r_[-low[:, i], high[:, i]]
        if fixed:
            extra = slice(4*n+block.start, 4*n+block.stop)
            A[extra, 2*k+5*i:2*k+5*i+5] = D[:, :5]
            A[extra, 2*k+10:-2] = D[:, 5:]
            A[extra, -2+i] = -b[block]
    if fixed:
        A[-2:, -2:] = [[1., 1.], [-1., -1.]]
        b[-2:] = [1., -1.]
    return A, b


def _separator(A, b, weights, n, mode):
    """Make the submitted nonnegative Farkas vector itself separate.

    Upper rows can repair every visible cohort column. Only the multiplier
    columns may then have negative reduced coefficients. Add weight to the
    upper normalization row and check *all* columns and the signed RHS anew.
    """
    if weights.shape != b.shape or not np.isfinite(weights).all():
        return None
    y = np.maximum(weights, 0.)
    if y.sum() <= 0.:
        return None
    y /= y.sum()
    fixed = mode == 'fixed'
    end = A.shape[1] - (2 if fixed else 0)
    upper = np.concatenate([np.arange(start+n, start+2*n)
                            for start in range(0, (8 if fixed else 4)*n, 2*n)])
    cover = A[upper, :end].sum(0)
    active = cover > 0.
    guard = 1.e-13
    needed = guard-y@A[:, :end]
    y[upper] += max(0., float((needed[active]/cover[active]).max()))
    if fixed:
        y[-2] += max(0., guard-float((y@A[:, -2:]).min()))
    y /= y.sum()
    columns = y@A
    separation = float(-y@b)
    dual = float(max(0., -columns.min(), -y.min(), abs(y.sum()-1.)))
    if (not np.isfinite([dual, separation]).all() or dual > TOL or columns.min() < 0.
            or separation <= 1.e-12*max(1., y@abs(b))):
        return None
    return dict(weights=y.tolist(), separation=separation, dual=dual)


def _candidates(x, k, mode):
    """Return normalized cohort vectors with ordinary, unscaled line starts."""
    if mode == 'zero':
        out = np.zeros((2, k))
        out[:, :5] = x.reshape(2, 5)
        yield out
    elif mode == 'independent':
        yield x.reshape(2, k)
    else:
        lam = x[-2:]
        initial = x[2*k:2*k+10].reshape(2, 5)
        joint = x[2*k+10:-2]
        if lam.min() > 0.:
            yield np.column_stack((initial, np.tile(joint, (2, 1))))/lam[:, None]
        # At lambda_i=0, the upper rows of that line imply common starts
        # are zero. The other line must have zero starts, but line i may
        # choose any of its admissible starts. Also try this exact boundary
        # if scaling is ill-conditioned. Each candidate is checked in levels.
        for i in range(2):
            if lam[i] > 0.:
                out = x[:2*k].reshape(2, k).copy()
                out[i, :5] = initial[i]/lam[i]
                out[i, 5:] = 0.
                yield out


def _witness(G, lo, hi, scales, params, radius, A, b, x, mode):
    """Verify the actual two paths, not just their multiplier-weighted boxes."""
    if x.shape != (A.shape[1],) or not np.isfinite(x).all():
        return None
    x = np.maximum(x, 0.)
    error = float(max(0., (A@x-b).max()))
    if error > TOL:
        return None
    n, k = G.shape
    for unit in _candidates(x, k, mode):
        paths = unit*scales[:, None]
        if not np.isfinite(paths).all() or paths.min() < 0.:
            continue
        replay = [cohorts._replay(n, v, params) for v in paths]
        stock = np.column_stack([v[0] for v in replay])
        if stock.min() <= 0. or not np.isfinite(stock).all():
            continue
        recursion = float(abs(stock/scales-G@unit.T).max())
        excess = float(max(np.log(lo/stock).max(), np.log(stock/hi).max())-radius)
        starts = paths[:, 5:]
        share, share_error = None, 0.
        if mode == 'fixed' and starts.sum() > 0.:
            share = float(starts[0].sum()/starts.sum())
            relative = starts.sum(1)/starts.sum()
            # Evaluate each line in its own units, even for very unequal
            # scales. No division by a zero or invisible monthly start.
            split = relative[:, None]*starts.sum(0)
            share_error = float(abs((starts-split)/scales[:, None]).max())
        primal = max(error, recursion, excess, share_error)
        if np.isfinite(primal) and primal <= 1.e-10:
            return dict(x=x.tolist(), cohorts=paths.tolist(), stock=stock.tolist(),
                        states=[v[1].tolist() for v in replay], share=share,
                        share_error=share_error, primal=primal, recursion=recursion)
    return None

def solve(lo, hi, params, mode='fixed'):
    """Return (private certificates, public diagnostics) for one two-line window.

    'independent' permits separate starts at every date. 'zero' prohibits
    both lines' in-window starts, retaining the freely inherited queues.
    The invisible last three starts can always be set to zero on both lines.
    A failed optimization never establishes infeasibility.
    """
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    require(mode in MODES and lo.ndim == 2 and lo.shape == hi.shape and len(lo) > 0
            and lo.shape[1] == 2 and np.isfinite(lo).all() and np.isfinite(hi).all()
            and (lo > 0.).all() and (hi >= lo).all(), 'Two positive ordered line intervals')
    rho, w1, w2 = params
    require(0. < rho <= 1. and 0. < w1 <= w2 <= 1., 'Admissible survival and ramp weights')
    n = len(lo)
    G = cohorts._design(n, params)
    scales = np.median(lo, axis=0)
    low, high = lo/scales, hi/scales
    detail = dict(scales=scales.tolist(), zero=None, feasible=None, separator=None, unresolved=[])
    report = dict(ok=False, mode=mode, months=n, routes=2, variables=None, inequalities=None,
                  lp_calls=0, zero_feasible=None, lower=None, upper=None, gap=None,
                  dual=None, separation=None, primal=None, recursion=None, share_error=None)

    def attempt(radius):
        A, b = _matrix(G, low, high, radius, mode)
        report.update(variables=A.shape[1], inequalities=len(b))
        report['lp_calls'] += 1
        ans = cohorts._phase(A, b)
        if ans.status == 4 and 'HiGHS Status 0' in ans.message:
            # If another task has initialized the scheduler, leave it intact.
            ans = cohorts._phase(A, b, single=False)
        if ans.success:
            proof = _separator(A, b, -ans.ineqlin.marginals, n, mode)
            if proof is not None:
                return dict(radius=radius, feasible=False, **proof)
            witness = _witness(G, lo, hi, scales, params, radius, A, b, ans.x[:-1], mode)
            if witness is not None:
                return dict(radius=radius, feasible=True, **witness)
        detail['unresolved'].append(dict(radius=radius, status=int(ans.status)))
        return None

    left = detail['zero'] = attempt(0.)
    if left is None:
        return detail, report
    report['zero_feasible'] = left['feasible']
    if left['feasible']:
        right = left
        report.update(dual=0.)
    else:
        # The mature-only path works for all three modes at a sufficiently
        # wide radius. Verify its endpoint and every tested midpoint.
        detail['separator'] = left
        mature = G[:, :1]
        start = float(max(np.log(low/mature).max(), np.log(mature/high).max(), 0.)+.001)
        right = attempt(start)
        if right is None or not right['feasible']:
            return detail, report
        for _ in range(80):
            a, b = left['radius'], right['radius']
            if b-a <= WIDTH/4:
                break
            for fraction in (.5, .375, .625):
                middle = attempt(a+fraction*(b-a))
                if middle is not None:
                    if middle['feasible']:
                        right = middle
                    else:
                        left = middle
                    break
            else:
                break
        detail['separator'] = left
        report.update(dual=max(left['dual'], detail['zero']['dual']), separation=left['separation'])
    detail['feasible'] = right
    gap = right['radius']-left['radius']
    report.update(ok=0. <= gap <= WIDTH, lower=left['radius'], upper=right['radius'], gap=gap,
                  primal=right['primal'], recursion=right['recursion'],
                  share_error=right['share_error'])
    return detail, report
