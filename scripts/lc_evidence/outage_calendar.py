"""Calendar direction tests using only the pre-existing public intervals in 114."""
import os
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from . import outage_news as on, plant_availability as plant
from .record import close, read, require

FILES = list(dict.fromkeys([*on.FILES, *plant.FILES, plant.OUT, Path(__file__).resolve()]))
TIMINGS = [(start, notice) for start in (7, 8) for notice in range(6, start+1)]
COORDS = [f'{k}_{month}-{month+1}' for k in ['mica', 'sc'] for month in (6, 7, 8)]


def observed():
    """Independent bounds enlarge the admissible set if adjacent months share rounding."""
    table = plant.validate(read(plant.OUT))['events']['calendar']
    bounds = [table[k]['2024'][period]['daily_change']
              for k, period in (key.split('_') for key in COORDS)]
    require(all(-1 < a < b < 0 for a, b in bounds), 'Calendar target signs')
    return -np.log1p(bounds)[:, ::-1]


def targets():
    daily = observed()
    # Reconstruct log monthly declines by undoing per-day normalization.
    dates = np.array([30., 31., 31., 30.])
    raw = daily - np.tile(np.diff(np.log(dates)), 2)[:, None]
    require(np.all(raw[:, 0]*raw[:, 1] > 0), 'Monthly direction not robust to rounding')
    return {'daily': daily, 'monthly': raw}


def timing_rows(response, routes, durations):
    """Take 3 consecutive log changes for each route. No news before June."""
    cols = [on.NAMES.index(k) for k in ('q_mica', 'q_sc')]
    rows, keys = [], []
    for route in routes:
        for start, notice in TIMINGS:
            for duration in durations:
                # Column t=0 of each response corresponds to its own notice date.
                g = response[(route, start-notice, duration)]
                levels = np.zeros((4, 2))
                levels[notice-6:] = g[:10-notice, cols]
                rows.append(-np.diff(levels, axis=0).T.ravel())
                keys.append(f'{route}/{start}/{notice}/{duration}')
    return np.array(rows), keys


def weights(result, size):
    w = np.array(result)
    require(w.shape == (size,) and w.min() >= -1.e-10, 'Negative weight')
    close(float(w.sum()), 1., 1.e-10)
    return w


def certificate(X, result, bounds=None):
    """Primal and dual witnesses. A negative gap separates all nonnegative mixtures."""
    n, k = X.shape
    a = weights(result['mixture'], n)
    v = X.T @ a
    if bounds is None:
        w = weights(result['dual'], k)
        primal, dual = float(v.min()), float((X @ w).max())
        require(result['scale'] is None, 'Unexpected observation scale')
    else:
        lo, hi = bounds.T
        u, w = np.split(weights(result['dual'], 2*k), 2)
        b = result['scale']
        require(b >= 0 and float(hi@w-lo@u) <= 1.e-9, 'Dual not feasible')
        primal = float(min((v-b*lo).min(), (b*hi-v).min()))
        dual = float((X @ (u-w)).max())
    close(result['gap'], primal, 1.e-9)
    close(primal, dual, 1.e-9)
    require(result['decision'] == verdict(primal, dual), 'Decision')
    return result


def verdict(primal, dual):
    return 'inside' if primal > 1.e-8 else ('outside' if dual < -1.e-8 else 'unresolved')


def program(*args, **kw):
    # HiGHS accepts threads directly. Some SciPy versions warn before forwarding it.
    if os.environ.get("LC_OUTAGE_SINGLE") == "1":
        kw["options"]["threads"] = 1
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"Unrecognized options detected: .*threads.*HiGHS",
                                    category=OptimizeWarning)
            return linprog(*args, **kw)
    return linprog(*args, **kw)


def solve(X, bounds=None):
    """Maximize minimum inclusion slack at unit total loss intensity.

    A positive gap means strict directional feasibility, not sufficient quantity.
    Near-boundary cases are unresolved. Bounds are for positive log *declines*.
    """
    require(X.ndim == 2 and np.isfinite(X).all(), 'Direction matrix')
    n, k = X.shape
    if bounds is None:
        # D a >= g 1
        A = X.T
    else:
        require(bounds.shape == (k, 2) and np.all(bounds[:, 1] > bounds[:, 0])
                and np.min(bounds) > 0, 'Invalid intervals')
        lo, hi = bounds.T
        A = np.column_stack([np.vstack([X.T, -X.T]), np.r_[-lo, hi]])
    p, m = A.shape
    center = np.r_[np.ones(n), np.zeros(m-n)]
    opt = dict(method='highs', options={'primal_feasibility_tolerance': 1.e-10,
               'dual_feasibility_tolerance': 1.e-10})
    primal = program(np.r_[np.zeros(m), -1.], A_ub=np.column_stack([-A, np.ones(p)]),
                     b_ub=np.zeros(p), A_eq=np.r_[center, 0.][None], b_eq=[1.],
                     bounds=[(0., None)]*m + [(None, None)], **opt)
    dual = program(np.r_[np.zeros(p), 1.], A_ub=np.column_stack([A.T, -center]),
                   b_ub=np.zeros(m), A_eq=np.r_[np.ones(p), 0.][None], b_eq=[1.],
                   bounds=[(0., None)]*p + [(None, None)], **opt)
    require(primal.success and dual.success, 'Direction program')
    return certificate(X, dict(mixture=primal.x[:n].tolist(), dual=dual.x[:p].tolist(),
                       scale=None if bounds is None else float(primal.x[n]),
                       gap=float(-primal.fun), decision=verdict(-primal.fun, dual.fun)), bounds)


SUBSETS = {'mica': ['mica'], 'two_routes': ['mica', 'sc'], 'all': on.ROUTES}


def inputs(table, bounds):
    X = np.array([[r[k] for k in COORDS] for r in table])
    for unit, target in bounds.items():
        sign = np.sign(target[:, 0])
        box = np.sort(target * sign[:, None], axis=1)
        for name, routes in SUBSETS.items():
            idx = [i for i, r in enumerate(table) if r['timing'].split('/')[0] in routes]
            yield unit+'_'+name, X[idx]*sign, box


def evaluate(response, durations, bounds):
    X, keys = timing_rows(response, on.ROUTES, durations)
    table = [dict(timing=k, **dict(zip(COORDS, v, strict=True))) for k, v in zip(keys, X, strict=True)]
    tests = {name: dict(rows=len(Z), signs=solve(Z), proportional=solve(Z, box))
             for name, Z, box in inputs(table, bounds)}
    return dict(table=table, tests=tests)
