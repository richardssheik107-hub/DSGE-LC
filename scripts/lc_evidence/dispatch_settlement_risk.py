"""#710. Conditional price gaps at the original near-limit futures positions."""
from pathlib import Path

import numpy as np

from . import dispatch_screen as screen
from .record import ROOT, read, require


REG = ROOT/'references/lc_evidence_dispatch_settlement_20261228.json'
FILES = list(dict.fromkeys([*screen.FILES, REG, Path(__file__).resolve()]))
TOL = read(REG)['tol']
OWNERS = ('I', 'D', 'F')
FIELDS = ('expected', 'gap') + tuple(
    name+'_'+owner for owner in OWNERS
    for name in ('value', 'risk', 'limit', 'bound', 'side', 'mass', 'cov'))


def _real(value, shape):
    a = np.asarray(value)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'Complete real signed pricing arrays')
    return a.astype(float, copy=False)


def risk(t, z, f):
    """Return native price levels and differences, one row per current address.

    Each owner's gap is E[P'] - value + value - F. The first difference
    equals -Cov(M,P')/E[M]. The second is the signed valuation gap at the
    submitted position. Proximity to either limit is descriptive only:
    side is -1 for short, +1 for long and 0 otherwise, including interiors
    on either side of zero. A binding position can have zero valuation gap.
    """
    m = t.m
    require(t.ix == 1 and t.mode == 'near' and not t.extra and m.pickup_r == .09375
            and m.flex_k == m.u and m.title_excluded == 0. and TOL == 1.e-8
            and np.array_equal(m.prob, np.full(16, 1./16))
            and np.array_equal(t.prob, np.full(8, .125))
            and np.isfinite([t.volume, t.unit, m.c0.spot, m.c0.q]).all()
            and min(t.volume, t.unit, m.c0.spot, m.c0.q) > 0.,
            'Original BOTH i1_near market and sign probabilities')
    q = np.asarray(z['forward'])
    require(q.ndim == 1 and q.size > 0, 'Nonempty vector of current quotes')
    n = q.size
    quote = _real(q, (n,))
    h = _real(z['h'], (n, 3))
    c = _real(z['consumption'], (n, 4))
    price = _real(f['spot'], (16*n,))
    later = _real(f['consumption'], (16*n, 4))
    require(min(quote.min(), price.min(), c.min(), later.min(), m.p.beta) > 0.,
            'Positive consumption, quote, spot and discount factor')
    current = dict(forward=quote, h=h, consumption=c)
    full = dict(spot=price, consumption=later)
    compact = {k: a[1::2] for k, a in full.items()}
    P = price.reshape(n, 16)
    expected = P.mean(1)
    pair = screen.peak(price[::2]-price[1::2], later[::2]-later[1::2],
                       expected-P[:, 1::2].mean(1))
    require(pair <= screen.ck.threshold('pair'), 'Identical pricing inputs on collateral twins')

    kernel = screen.risk
    with np.errstate(over='raise', divide='raise', invalid='raise', under='ignore'):
        values, wedge, weights = kernel.pricing(m.p, current, full)
        mass = weights.sum(1)
        require(np.isfinite(weights).all() and np.all(weights > 0.),
                'Positive finite branch discount weights')
        # pricing already includes 1/16. Center both factors using the
        # conditional population mean, with no sample variance correction.
        cov = ((weights-weights.mean(1, keepdims=True))*(P-expected[:, None])[:, :, None]).sum(1)
        premium = expected[:, None]-values
        limit = values-quote[:, None]
        gap = expected-quote
        valuation = screen.peak(values-kernel.src.values(m, current, compact),
                                values-kernel.src.values(m, current, full),
                                premium+cov/mass, wedge-mass*limit,
                                gap[:, None]-premium-limit)
        require(valuation <= screen.ck.threshold('valuation'), 'SDF and covariance price identities')
        rows, tests = kernel.intervals(h, values, quote, t.volume, t.unit)
        projected = kernel.src.projected(h, quote, values, t.volume, t.unit)
        units = np.array([m.c0.spot, m.c0.q, m.c0.q])
        tests.update(raw=screen.peak(rows, projected), scaled=screen.peak(rows/units, projected/units),
                     fold_raw=screen.peak(rows-projected), fold_scaled=screen.peak((rows-projected)/units))
        require(all(v <= screen.ck.threshold(k) for k, v in tests.items()),
                'Original near-limit clearing and position checks')

    bound = np.abs(np.abs(h)-t.volume) <= TOL
    side = np.sign(h)*bound
    result = dict(expected=expected, gap=gap)
    for i, owner in enumerate(OWNERS):
        for name, array in (('value', values), ('risk', premium), ('limit', limit),
                            ('bound', bound.astype(int)), ('side', side.astype(int)),
                            ('mass', mass), ('cov', cov)):
            result[name+'_'+owner] = array[:, i]
    require(tuple(result) == FIELDS and all(np.isfinite(a).all() for a in result.values()),
            'Complete price decomposition')
    return result
