"""#833. Can nonnegative construction cohorts support denominator intervals?

One common K, or invoke separately for each route. No control, shock or
optimality condition is fitted. The returned radii are natural logs.
"""
from math import exp
from pathlib import Path
from threading import Lock
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from model.dsge.parameters import Parameters
from . import dispatch_v2_reference as ref
from .record import ROOT, read, require

REG = ROOT/'references/lc_evidence_dispatch_industry_cohorts_20261229.json'
FILES = list(dict.fromkeys([*ref.FILES, ref.PUBLIC, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_cohorts.py']))
TOL = 1.e-8
WIDTH = 1.e-6
_HIGHSLP = Lock()


def parameters():
    """Verify the public #816 source chain, without loading or solving a tree."""
    reg = read(REG)
    require(reg['id'] == 833 and reg['after'] == [832], 'Registered cohort support')
    ref.verify(read(ref.PUBLIC))
    alt = ref.state.timed.timed.alt
    i, _, family = alt.CASES[1]
    case = alt.sc.CASES[i]
    require(i == 6 and family == 'energy' and case[:2] == (0, 'none') and
            ROOT/'model/dsge/parameters.py' in ref.FILES, 'Signed D technology source')
    # live_scale.model and live_timing.model replace shock scales only.
    p = alt.sc.s.Local(case[0]).core.p
    base = Parameters()
    require((p.construction_lag, p.depreciation, p.ramp_weights) ==
            (base.construction_lag, base.depreciation, base.ramp_weights) ==
            (3, .03, (.45, .80)), 'Two pending stages, two ramp stages')
    return (1.-p.depreciation, *p.ramp_weights)


def _design(n, params):
    """Columns M0, B10, B20, Z10, Z20, then starts J0 through J[n-4]."""
    rho, w1, w2 = params
    t = np.arange(n)
    def service(age):
        weight = np.select([age < 0, age == 0, age == 1], [0., w1, w2], default=1.)
        return weight*rho**np.maximum(age, 0)
    # Z20 has already survived its first transition at the opening.
    return np.column_stack([rho**t, service(t-1), service(t-2), service(t),
                            rho**t*np.where(t == 0, w2, 1.),
                            service(t[:, None]-np.arange(3, n))])


def _replay(n, cohorts, params):
    """Independent transitions. Invisible later starts may be set to zero."""
    rho, w1, w2 = params
    m, b1, b2, z1, z2 = cohorts[:5]
    stock, states = [], []
    for i in range(n):
        states.append([m, b1, b2, z1, z2])
        stock.append(m+w1*z1+w2*z2)
        start = cohorts[5+i] if i+3 < n else 0.
        m, b1, b2, z1, z2 = rho*(m+z2), b2, start, b1, rho*z1
    return np.asarray(stock), np.asarray(states)


def _matrix(G, lo, hi, radius):
    """A x <= b, x >= 0. Stack all t*r lower rows, then all t*r upper rows."""
    n, r = lo.shape
    k = G.shape[1]
    count = n*r
    A = np.zeros((2*count, k+r-1))
    b = np.zeros(2*count)
    A[:count, :k] = -np.repeat(G, r, axis=0)
    A[count:, :k] = -A[:count, :k]
    for j in range(r):
        first = np.arange(j, count, r)
        lower, upper = exp(-radius)*lo[:, j], exp(radius)*hi[:, j]
        if j:
            A[first, k+j-1] = lower
            A[count+first, k+j-1] = -upper
        else:
            b[first], b[count+first] = -lower, upper
    return A, b


def _phase(A, b, single=True):
    """Minimize a common nonnegative slack. Solver status is never a certificate."""
    options = dict(primal_feasibility_tolerance=1.e-10, dual_feasibility_tolerance=1.e-10)
    if single:
        options.update(threads=1)
    with _HIGHSLP, catch_warnings():
        filterwarnings('ignore', message='Unrecognized options detected.*threads.*',
                       category=OptimizeWarning)
        return linprog(np.r_[np.zeros(A.shape[1]), 1.], A_ub=np.c_[A, -np.ones(len(A))],
                       b_ub=b, method='highs-ds', options=options)


def _separator(A, b, weights, r):
    """Verify y>=0, y A>=0 and y b<0. Repair tiny dual noise constructively.

    A nonanchor lower row can raise its own conversion coefficient. Then
    anchor upper rows raise all visible cohort coefficients without moving
    any conversion coefficient. Always recheck the resulting certificate.
    """
    y = np.maximum(weights, 0.)
    if y.shape != b.shape or not np.isfinite(y).all() or y.sum() <= 0.:
        return None
    y /= y.sum()
    k = A.shape[1]-r+1
    guard = 1.e-13
    for col in range(k, A.shape[1]):
        i = int(A[:, col].argmax())
        y[i] += max(0., guard-y@A[:, col])/A[i, col]
    anchors = np.arange(len(b)//2, len(b), r)
    cover = A[anchors, :k].sum(0)
    active = cover > 0.
    gap = guard-y@A[:, :k]
    y[anchors] += max(0., (gap[active]/cover[active]).max())
    y /= y.sum()
    columns = y@A
    separation = float(-y@b)
    dual = float(max(0., -y.min(), -columns.min(), abs(y.sum()-1.)))
    if (not np.isfinite([dual, separation]).all() or dual > TOL or columns.min() < 0.
            or separation <= 1.e-12*max(1., y@abs(b))):
        return None
    return dict(weights=y.tolist(), dual=dual, separation=separation)

def _witness(G, lo, hi, scales, params, radius, A, b, x):
    n, k = G.shape
    if x.shape != (A.shape[1],) or not np.isfinite(x).all():
        return None
    # Never submit a negative start, even one at the optimizer's tolerance.
    x = np.maximum(x, 0.)
    mu = np.r_[1., x[k:]]
    conversion = scales[0]*mu/scales
    cohorts = x[:k]*scales[0]
    stock, states = _replay(n, cohorts, params)
    if min(stock.min(), conversion.min()) <= 0.:
        return None
    recursion = float(np.max(abs(stock/scales[0]-G@x[:k])))
    # Repeat in the unscaled physical units and with log ratios. Conversion
    # coefficients here refer to the submitted intervals, not normalized rows.
    implied = stock[:, None]/conversion
    excess = max(np.log(lo/implied).max(), np.log(implied/hi).max())-radius
    primal = float(max(0., (A@x-b).max(), excess, -states.min()/scales[0],
                       abs(conversion[0]-1.), recursion))
    if not np.isfinite(primal) or primal > 1.e-10:
        return None
    return dict(x=x.tolist(), conversion=conversion.tolist(), cohorts=cohorts.tolist(),
                stock=stock.tolist(), states=states.tolist(), primal=primal, recursion=recursion)


def solve(lo, hi, params):
    """Return private certificates plus aggregate diagnostics in natural log units.

    zero_feasible=None denotes an unresolved zero. An unverified endpoint
    never replaces the last certified one. Bounds apply to this window alone.
    """
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    require(lo.ndim == 2 and lo.shape == hi.shape and len(lo) > 0 and lo.shape[1] in (1,2,3)
            and np.isfinite(lo).all() and np.isfinite(hi).all()
            and (lo > 0.).all() and (hi >= lo).all(), 'Positive ordered denominator intervals')
    rho, w1, w2 = params
    require(0. < rho <= 1. and 0. < w1 <= w2 <= 1., 'Admissible survival and ramp weights')
    n, r = lo.shape
    scales = np.median(lo, axis=0)
    low, high = lo/scales, hi/scales
    G = _design(n, params)
    detail = dict(scales=scales.tolist(), zero=None, feasible=None, separator=None, unresolved=[])
    report = dict(ok=False, months=n, routes=r, variables=G.shape[1]+r-1, inequalities=2*n*r,
                  lp_calls=0, zero_feasible=None, lower=None, upper=None, gap=None,
                  dual=None, separation=None, primal=None, recursion=None)

    def attempt(radius):
        A, b = _matrix(G, low, high, radius)
        report['lp_calls'] += 1
        ans = _phase(A, b)
        # Another task may already have initialized a different HiGHS
        # scheduler. Reuse it on Status 0 without resetting global state.
        if ans.status == 4 and 'HiGHS Status 0' in ans.message:
            # The query is the same phase LP; count each radius once.
            ans = _phase(A, b, single=False)
        if ans.success:
            proof = _separator(A, b, -ans.ineqlin.marginals, r)
            if proof is not None:
                return dict(radius=radius, feasible=False, **proof)
            witness = _witness(G, lo, hi, scales, params, radius, A, b, ans.x[:-1])
            if witness is not None:
                return dict(radius=radius, feasible=True, **witness)
        detail['unresolved'].append(dict(radius=radius, status=int(ans.status)))
        return None

    zero = detail['zero'] = attempt(0.)
    if zero is None:
        return detail, report
    report['zero_feasible'] = zero['feasible']
    if zero['feasible']:
        detail['feasible'] = zero
        report.update(ok=True, lower=0., upper=0., gap=0., dual=0.,
                      primal=zero['primal'], recursion=zero['recursion'])
        return detail, report

    # A pure mature stock with unit normalized initial size and mu=1 gives
    # a finite upper guess. The feasible end is still certified by recursion.
    mature = G[:, :1]
    start = float(max(np.log(low/mature).max(), np.log(mature/high).max(), 0.)+.001)
    left = detail['separator'] = zero
    right = attempt(start)
    if right is None or not right['feasible']:
        return detail, report
    for _ in range(80):
        a, b = left['radius'], right['radius']
        if b-a <= WIDTH/4:
            break
        for f in (.5, .375, .625):
            middle = attempt(a+f*(b-a))
            if middle is not None:
                if middle['feasible']:
                    right = middle
                else:
                    left = middle
                break
        else:
            break
    gap = right['radius']-left['radius']
    detail.update(separator=left, feasible=right)
    report.update(ok=0. <= gap <= WIDTH, lower=left['radius'], upper=right['radius'], gap=gap,
                  dual=max(left['dual'], zero['dual']), separation=left['separation'],
                  primal=right['primal'], recursion=right['recursion'])
    return detail, report
