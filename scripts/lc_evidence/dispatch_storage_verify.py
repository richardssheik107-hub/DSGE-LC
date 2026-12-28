"""#682. Independently check future KKT rows and revised flexible dispatch."""
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve(),Path(__file__).with_name('record.py').resolve()]
FIELDS = ('spot','q','inv','U','batch_new','client','earmarked','ds','producer','prior')
LEDGER_TOL = 1.e-10


def _real(value, shape):
    a = np.asarray(value)
    require(a.shape==shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'Finite aligned real model levels and stocks')
    a = a.astype(float,copy=False)
    require(np.isfinite(a).all(),'Finite levels in float units')
    return a


def _peak(*values):
    require(all(np.isfinite(a).all() for a in values),'Finite inventory verification')
    return max(float(np.max(np.abs(a))) for a in values)


def _physical(rows, inv, a, share, urgency):
    rush, dispatch = [None],[None]
    for z,old,i in zip(rows[1:],inv[:-1],inv[1:],strict=True):
        carried = np.repeat(old,8)
        unpledged = z['q']-z['client']-z['earmarked']
        rush.append(urgency*np.maximum(share*(unpledged-i)-(1.-share)*a*carried,0.))
        dispatch.append(z['q']+a*carried-i-z['batch_new'])
    _peak(*rush[1:],*dispatch[1:])
    return rush,dispatch


def _audit(rows, inv, rush, p, a, share, adjustment, qref, pref, prob):
    error = parity = 0.
    for j in range(1,len(rows)-1):
        z,f = rows[j:j+2]
        i = inv[j]
        disc = p.beta*(z['producer'][:,None]/f['producer'].reshape(-1,8))**p.gamma[1]
        pay = (a*(f['spot']+(1.-share)*rush[j+1])+adjustment*inv[j+1]).reshape(-1,8)
        pay -= adjustment*i[:,None]
        welfare = disc*pay
        small = welfare.mean(1)
        expanded = np.repeat(welfare,2,axis=1)@prob
        parity = max(parity,_peak(small-expanded))
        local = (z['spot']+p.storage_linear+p.storage_quadratic*i+
                 adjustment*(i-np.repeat(inv[j-1],8))-share*rush[j])
        for expectation in (small,expanded):
            g = local-expectation
            iq,gp = i/qref,g/pref
            # Rebuild the raw residual selected by the normalized face as
            # well as the native validity checks and complementarity product.
            error = max(error,_peak(np.minimum(iq,gp),np.where(iq<gp,i,g),
                                    np.minimum(i,0.),np.minimum(g,0.),np.minimum(i,g),i*g))
    return error,parity


def verify(m, levels, stocks):
    """Check the fixed-current/fixed-terminal stock problem on a signed suffix.

    Eight-to-sixteen parity uses the paired collateral policies certified by
    the original tree's receipt. The input carries only their representatives.
    This check covers future dynamic KKT rows and physical floors through the
    terminal. The lower-bound figures are reported even when negative.
    """
    require(isinstance(levels,(list,tuple)) and isinstance(stocks,(list,tuple))
            and len(levels)==len(stocks) in (3,4) and isinstance(levels[0],Mapping),
            'One complete suffix with fixed current and terminal stocks')
    opening = np.asarray(levels[0]['q'])
    require(opening.ndim==1 and opening.size>0,'Nonempty current layer')
    rows,inv = [],[]
    for j,(z,i) in enumerate(zip(levels,stocks,strict=True)):
        require(isinstance(z,Mapping) and set(FIELDS)<=z.keys(),'Complete original model fields')
        shape = (opening.size*8**j,)
        row = {k:_real(z[k],shape) for k in FIELDS}
        require(min(row[k].min() for k in ('spot','q','producer','batch_new'))>0. and
                min(row[k].min() for k in ('client','earmarked','U'))>=0.,'Positive levels and valid reserves')
        rows.append(row)
        inv.append(_real(i,shape))
    original = [z['inv'] for z in rows]
    require(np.array_equal(inv[-1],original[-1]),'Fixed original terminal stocks')

    p = m.p
    a,share,urgency = p.inventory_survival,m.share,m.u
    values = (a,share,urgency,m.factor,m.c0.q,m.c0.spot,m.qref,m.pref,p.beta,
              p.gamma[1],p.storage_linear,p.storage_quadratic)
    prob = _real(m.prob,(16,))
    require(np.isfinite(values).all() and a==.99 and 0.<share<=1. and urgency>=0.
            and m.factor>0. and min(m.c0.q,m.c0.spot,m.qref,m.pref,p.beta)>0.
            and p.storage_linear>=0. and p.storage_quadratic>0.
            and np.array_equal(prob,np.full(16,1./16.)), 'Original loss, carry and sixteen equally likely shocks')
    adjustment = m.factor*m.c0.spot/m.c0.q
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        old_rush,old_ds = _physical(rows,original,a,share,urgency)
        require(all(_peak(rows[j]['prior']-np.repeat(original[j-1],8),rows[j]['U']-old_rush[j],
                          rows[j]['ds']-old_ds[j])<=LEDGER_TOL for j in range(1,len(rows))),
                'Original future storage, urgency and dispatch ledger must reconcile')
        new_rush,new_ds = _physical(rows,inv,a,share,urgency)
        results = [_audit(rows,i,u,p,a,share,adjustment,m.qref,m.pref,prob)
                   for i,u in ((original,old_rush),(inv,new_rush))]
        error,parity = map(max,zip(*results,strict=True))
        shift = max(float(np.max(i-o)) for i,o in zip(inv[1:],original[1:],strict=True))
    return dict(error=error,parity=parity,minimum_ds=min(float(a.min()) for a in new_ds[1:]),
                minimum_stock=min(float(a.min()) for a in inv[1:]),maximum_shift=shift)
