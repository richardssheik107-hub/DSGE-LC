"""#676. Frozen-continuation inventory derivative on signed BOTH branches."""
from pathlib import Path

import numpy as np

from . import dispatch_renewal as renewal
from .record import require


FILES = list(dict.fromkeys([*renewal.FILES, Path(__file__).resolve()]))
TOL = 1.e-8
CURRENT = ('q', 'spot', 'forward', 'inv', 'plant_stock', 'held', 'client',
           'earmarked', 'ds', 'picked', 'U', 'producer')
NEXT = ('spot', 'U', 'inv', 'producer')


def _read(row, keys, n):
    result = {}
    for name in keys:
        x = np.asarray(row.get(name))
        require(x.shape == (n,) and x.dtype.kind in 'fiu' and np.isfinite(x).all(),
                'One finite real value per address for '+name)
        require(x.min() >= (-TOL if name == 'inv' else 0.) and
                (name in ('inv', 'U', 'held', 'client', 'earmarked', 'hurry') or x.min() > 0.),
                'Invalid level for '+name)
        result[name] = x.astype(float, copy=False)
    return result


def terms(m, parent, target, future):
    """Return coefficients for g/P0 = p + offset + slope*i - rush*(q-s+shift)_+.

    Quantities (including plant stock s and free stock i) use parent Q0.
    Prices use parent spot P0. Only current rush is recomputed. Future U,
    prices, inventory levels and producer SDF stay fixed, but the inherited
    stock subtracted from each future inventory is the trial current stock.
    The quote is reported separately, never substituted for discounted spot.

    On the raw KKT stock face, |I| <= TOL and |I/qref| <= TOL. On the
    marginal face, |g| <= TOL and |g/pref| <= TOL. Both gradients have
    their lower bounds from validity and the normalized minimum. Thus a
    necessary relaxation with the physical floor is i >= 0, g/P0 >= -gtol,
    and (i <= itol or g/P0 <= gtol). It drops the product bound for trial
    points only. The supplied original point must also pass the product test.
    """
    base = np.asarray(parent.get('q'))
    require(base.ndim == 1 and base.size > 0, 'Nonempty vector of parent production')
    n = len(base)
    b = _read(parent, CURRENT, n)
    z = _read(target, CURRENT + (('hurry',) if 'hurry' in target else ()), n)
    f = {k: v.reshape(n, 8) for k, v in _read(future, NEXT, 8*n).items()}
    p = m.p
    a, d = p.inventory_survival, m.share
    require(0. < a <= 1. and 0. < d <= 1. and m.u >= 0. and m.factor >= 0.
            and min(m.qref, m.pref, m.c0.q, m.c0.spot, p.beta) > 0.
            and all(renewal.s.ck.threshold(name) == TOL for name in ('raw', 'scaled', 'stock')),
            'Original stock gates and valid carry parameters')
    k = m.factor*m.c0.spot/m.c0.q
    Q0, P0, J, I = b['q'], b['spot'], b['inv'], z['inv']
    reserve = z['client']+z['earmarked']
    paid = z['held']
    fixed = reserve+paid
    old_fixed = b['held']+b['client']+b['earmarked']
    gate = z['ds']+z['picked']
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        # Eight equal sign pairs in the signed tree. Do not normalize the SDF.
        M = p.beta*(z['producer'][:, None]/f['producer'])**p.gamma[1]
        receipt = a*(f['spot']+(1.-d)*f['U'])
        offset = (p.storage_linear-k*J-(M*(receipt+k*f['inv'])).mean(1))/P0
        slope = (p.storage_quadratic+k*(1.+M.mean(1)))*Q0/P0
        rush = d*d*m.u*Q0/P0
        shift = (paid-((1.-d)/d)*a*J)/Q0
        q, s = z['q']/Q0, z['plant_stock']/Q0
        i = s-fixed/Q0
        excess = np.maximum(q-s+shift, 0.)
        ratio = z['spot']/P0 + offset + slope*i - rush*excess

        # Independent #622 level reconstruction including the dated adjustment.
        h = receipt+k*(f['inv']-I[:, None])
        local = z['spot']+p.storage_linear+p.storage_quadratic*I+k*(I-J)-d*z['U']
        g = local-(M*h).mean(1)
        scaled, raw = renewal.s.stock.kkt(I, g, m.qref, m.pref)
        hurry = np.maximum(d*(z['q']-reserve-I)-(1.-d)*a*J, 0.)
        from_gate = np.maximum(d*(gate+paid-a*old_fixed)-a*J, 0.)
        err = np.maximum.reduce([np.abs(x) for x in (
            b['plant_stock']-J-old_fixed, z['plant_stock']-I-fixed,
            z['q']+a*b['plant_stock']-z['plant_stock']-gate,
            hurry-from_gate, hurry-d*Q0*excess, hurry-z.get('hurry', hurry),
            z['U']-m.u*hurry, ratio*P0-g, ratio-g/P0, ratio*P0/m.pref-g/m.pref,
            scaled, raw, np.minimum(I, 0.), np.minimum(g, 0.), np.minimum(I, g), I*g,
        )])
        result = dict(offset=offset, slope=slope, rush=rush, shift=shift,
                      forward=z['forward']/P0, gtol=TOL*min(1., m.pref)/P0,
                      itol=TOL*min(1., m.qref)/Q0, err=err)
    require(all(np.isfinite(v).all() for v in result.values()) and err.max() <= TOL,
            'Signed plant, rush or inventory Euler check failed')
    return result
