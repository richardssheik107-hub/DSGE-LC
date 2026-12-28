"""#668. Compare fixed model inventory definitions against one observed plant survey."""

from pathlib import Path

import numpy as np

from .record import ROOT, read, require


REG = ROOT / 'references/lc_evidence_dispatch_joint_screen_20261228.json'
FILES = [REG, Path(__file__).resolve()]
EPS, BAND = (read(REG)[key] for key in ('threshold', 'band'))
TITLES = ('physical', 'less_paid', 'less_paid_client', 'free')
METRICS = ('stock_sign', 'stock_close', 'joint_sign', 'joint_close')
STOCK = 2


def _array(value, shape):
    require(isinstance(value, np.ndarray) and value.shape == shape and value.dtype.kind in 'fiu',
            'Complete aligned real arrays')
    with np.errstate(over='ignore'):
        value = value.astype(float, copy=False)
    require(np.isfinite(value).all(), 'Finite market and inventory inputs')
    return value


def _levels(value, shape):
    levels = _array(value, shape)
    require((levels > 0).all() and (np.diff(levels, axis=1) <= EPS).all(),
            'Positive inventory levels nested in registered definition order')
    return levels


def _sign(values):
    return (values > EPS).astype(np.int8) - (values < -EPS).astype(np.int8)


def _matches(values, actual):
    same = _sign(values) == _sign(actual)
    close = same & (np.abs(values - actual) <= BAND)
    return np.column_stack((same[:, STOCK], close[:, STOCK], same.all(axis=1), close.all(axis=1)))


def _date(actual, market, prior, current):
    require(isinstance(market, np.ndarray) and market.ndim == 2 and len(market) > 0,
            'Nonempty matched branch set per month')
    shape = (len(market), 4)
    original = _array(market, shape)
    changes = np.log(_levels(current, shape)) - np.log(_levels(prior, shape))
    require(np.allclose(changes[:, 0], original[:, STOCK], atol=1.e-11, rtol=0.),
            'Original market inventory must match physical stock log changes')
    adapted = original.copy()
    out = {}
    for j, title in enumerate(TITLES):
        if j:
            adapted[:, STOCK] = changes[:, j]
        hit = _matches(adapted, actual)
        out[title] = (_matches(adapted.mean(axis=0, keepdims=True), actual)[0],
                      hit.any(axis=0), hit.mean(axis=0))
    return out


def _summary(rows):
    titles = {}
    for title in TITLES:
        mean_hit, support, mass = (np.stack(values) for values in zip(*(r[title] for r in rows), strict=True))
        titles[title] = dict(mean=dict(zip(METRICS, mean_hit.sum(axis=0).tolist(), strict=True)),
                             branch={key: dict(support=int(n), mass=round(float(p), 3))
                                     for key, n, p in zip(METRICS, support.sum(axis=0),
                                                          mass.mean(axis=0), strict=True)})
    return dict(n=len(rows), titles=titles)


def score(truth, market, prior, current):
    """Return full-window and observed-build-only fixed-definition diagnostics.

    Market arrays are caller-authenticated monthly P,Q,I,B branch panels.
    Only the model's inventory log change is replaced, with levels taken at
    the two ends of the same branch. The observed survey vector is invariant.
    ``mean`` counts matched months after taking the uniform branch mean.
    Branch support counts months with a qualifying original branch; branch
    mass averages the within-month probability with equal month weights.
    """
    observed = _array(truth, (22, 4))
    build = observed[:, STOCK] > EPS
    require(all(isinstance(values, (list, tuple)) and len(values) == 22
                for values in (market, prior, current)) and int(build.sum()) == 11,
            'Original 22 paired months including all eleven observed builds')
    with np.errstate(over='raise', invalid='raise'):
        rows = [_date(*values) for values in zip(observed, market, prior, current, strict=True)]
    return dict(all=_summary(rows), build=_summary([row for row, keep in zip(rows, build, strict=True) if keep]))
