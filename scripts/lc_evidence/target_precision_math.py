"""Calendar, overlap and dispersion diagnostics. No new policy or fitted shock."""
from collections import Counter
from itertools import combinations_with_replacement
from math import factorial, prod
from pathlib import Path

import numpy as np

from .record import VERIFY, close, months, read, require

SPEC = VERIFY / "lc_evidence_target_precision_scope_20261223.json"
PLAN = read(SPEC)
PAIRS = {
    "pq": ("price", "route"),
    "lag": ("lag", "route"),
    "rise": ("price", "relative"),
    "output": ("route", "relative"),
    "ps": ("price", "stock"),
    "qs": ("own_q", "stock"),
    "qs_route": ("route", "stock"),
    "now": ("current", "spread"),
    "future": ("spread", "next"),
}
SCALES = ["price", "route", "relative", "spread", "error"]
MASKS = ["positive_pq", "negative_ps", "positive_now", "ordered", "all"]
PANEL = months("2020-01", "2025-09")


def cut_masks(n, width, lag=2):
    """Each excluded level affects every tuple that would use it, including edge months."""
    require(n >= width+lag+4 and width >= 1 and lag in (1, 2), "Short span")
    t = np.arange(n)
    left = np.arange(-lag, n+2-width)
    keep = (t[None, :]+1 < left[:, None]) | (t[None, :]-lag >= (left+width)[:, None])
    require(np.min(keep.sum(1)) >= 3 and np.all(keep.sum(1) < n), "Unused removal")
    return left, keep


def slices(n):
    labels, weights = [(0, 0)], [np.ones(n, dtype=bool)]
    for width in PLAN["delete_levels"]:
        left, keep = cut_masks(n, width)
        labels.extend((width, int(j)) for j in left)
        weights.extend(keep)
    return labels, np.array(weights)


def exact_blocks(n, length):
    """Compress permutations of whole blocks. Returns row frequencies and multiplicity."""
    require(2 <= length <= n and not n % length, "Block size")
    places = n-length+1
    draws = n//length
    require(draws <= 6 and places**draws < 500000, "Enumeration budget")
    blocks = np.array([((np.arange(n)-i >= 0) & (np.arange(n)-i < length)) for i in range(places)])
    counts, mass = [], []
    for b in combinations_with_replacement(range(places), draws):
        counts.append(blocks[list(b)].sum(0))
        mass.append(factorial(draws)//prod(factorial(j) for j in Counter(b).values()))
    a, w = np.array(counts), np.array(mass)
    require(w.sum() == places**draws and np.all(a.sum(1) == n), "Block count")
    close(abs(w@a - blocks.sum(0)*draws*places**(draws-1)).max(), 0.)
    return a, w


def associations(t, weights, pairs=PAIRS):
    """Pearson correlations on intact tuples, preserving degenerate samples as missing."""
    size = np.asarray(weights, float).sum(1)
    need = sorted({key for pair in pairs.values() for key in pair})
    require((size > 1).all() and (weights >= 0).all() and
            all(t[k].shape == (weights.shape[1],) and np.isfinite(t[k]).all() for k in need),
            "Pair alignment")
    def center(k):
        return t[k][None, :] - ((weights@t[k])/size)[:, None]
    z = {k: center(k) for k in need}
    scale = {k: np.sqrt(np.sum(weights*r*r, axis=1)) for k, r in z.items()}
    res = {}
    for metric, (a, b) in pairs.items():
        cross = np.sum(weights*z[a]*z[b], axis=1)
        valid = (scale[a] > 1.e-13) & (scale[b] > 1.e-13)
        res[metric] = np.divide(cross, scale[a]*scale[b],
                                out=np.full_like(cross, np.nan), where=valid)
    if "now" in res and "future" in res:
        res["gap"] = res["now"] - res["future"]
    return res


def flags(a):
    tests = [a["pq"] > 0, a["ps"] < 0, a["now"] > 0, a["gap"] > 0]
    return dict(zip(MASKS, [*tests, np.logical_and.reduce(tests)], strict=True))


def solid(x):
    require(all(np.isfinite(v).all() for v in x.values()), "Undefined fixed-grid statistic")
    return x


def quantiles(v, mass):
    ok = np.isfinite(v)
    n = int(mass[ok].sum())
    if not n:
        return dict(valid=0, values=[])
    j = np.argsort(v[ok])
    cumulative = np.cumsum(mass[ok][j])
    ranks = (n*np.array([5, 50, 95])+99)//100
    return dict(valid=n, values=v[ok][j[np.searchsorted(cumulative, ranks)]].tolist())


def enumerate_blocks(data, n, length, pairs=PAIRS):
    weights, mass = exact_blocks(n, length)
    result = associations(data, weights, pairs)
    counts = {}
    if "pq" in result:
        for label, cond in flags(result).items():
            counts[label] = int(mass[cond].sum())
    complete = np.isfinite(np.vstack(list(result.values()))).all(0)
    return dict(draws=int(mass.sum()), complete=int(mass[complete].sum()),
                positive_gap=int(mass[result["gap"] > 0].sum()), counts=counts,
                percentiles={k: quantiles(v, mass) for k, v in result.items()})


def kernels(a, rows):
    """Row t maps every dated innovation into the outcome, without reinitialising the state."""
    require(a.shape == (69, 16, 4) and rows[0] >= 2 and rows[-1] < 68, "Impulse grid")
    def level(k, offset=0):
        lag = rows[:, None]+offset-np.arange(69)
        return np.where((lag >= 0)[:, :, None], a[lag, k], 0.).reshape(len(rows), 276)
    def growth(k):
        return level(k)-level(k, -1)
    p, q = growth(0), growth(1)
    future = level(0, 1)-level(0)
    spread = level(4)-level(0)
    err = future-spread
    close(np.max(abs(err.reshape(len(rows), 69, 4) -
                     np.eye(69)[rows+1, :, None]*a[0, 0])), 0., 1.e-10)
    return dict(price=p, current=p, route=q, own_q=q, stock=growth(2), spread=spread,
                relative=growth(11)-growth(10), lag=level(0, -1)-level(0, -2),
                next=future, error=err)


def model_terms(k, masks):
    """Expected cross products after date filtering. Dispersions bounded without sign draws."""
    w = masks.astype(float)
    n = w.sum(1)
    require((n >= 2).all() and np.all((w == 0) | (w == 1)), "Model window")
    def product(x, y):
        v = x@y.T
        return w@np.diag(v) - np.sum((w@v)*w, axis=1)/n
    sd = {key: np.sqrt(product(mat, mat)) for key, mat in k.items()}
    m = {label: product(k[x], k[y])/(sd[x]*sd[y]) for label, (x, y) in PAIRS.items()}
    m["gap"] = m["now"]-m["future"]
    # Projection off the intercept cannot increase the L2 norm.
    bounds = {key: np.sqrt(w@(np.sum(abs(k[key]), axis=1)**2)/(n-1)) for key in SCALES}
    require(all(np.all(sd[key]/np.sqrt(n-1) <= bounds[key]+1.e-11) for key in SCALES),
            "Scale envelope")
    return solid(m), solid(bounds)
