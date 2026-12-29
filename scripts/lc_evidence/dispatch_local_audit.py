"""#736. Reopen the original #607 signs after one local parameter displacement.

The original opening is authenticated before shifting. The sampled histories,
physical opening cover, scales and continuation coefficients stay fixed. New
shock magnitudes and persistence apply only to transitions out of the root.
"""
from copy import deepcopy
from dataclasses import asdict
from math import exp
from pathlib import Path

import numpy as np

from . import dispatch_screen as screen, dispatch_local_parameters as par
from .record import require


FILES = list(dict.fromkeys([*screen.FILES, *par.FILES, *screen.arrival.s.d.FILES,
                            Path(__file__).resolve()]))
peak, combine, ck = screen.peak, screen.combine, screen.ck
arrival, signed = screen.arrival, screen.signed
accounts, parent, leaf = screen.accounts, screen.parent, screen.leaf


def _fixed(t):
    m = t.m
    require((t.mode,t.ix,t.ns,t.nu,t.lam,t.extra,t.closure,t.id) ==
            ('near',1,27,32,1.,False,'worker',6) and t.clock is m
            and (m.e,m.late,m.tau,m.loss,m.link,m.title_excluded) == (.25,.25,.5,.99,0.,0.)
            and m.flex_k == m.u and not hasattr(m,'guard_rho') and t.adjust == 1.
            and t.unit == t.var/(m.c0.spot*m.c0.q)
            and abs(t.volume-t.h[1]) < 1.e-11 and t.volume > 0. and t.unit > 0.,
            'Unchanged D kernel, allowance and normalization')
    screen.timed.center(t)
    fields = (t.policy,t.center,t.h,t.prob,t.fixed,t.free,t.change,t.volume,t.unit,t.var,
              m.positive_anchor,m.scale,m.center,m.qref,m.pref,m.marginal_scale,
              m.c0.q,m.c0.spot,m.c0.output,m.c0.wage,m.c0.commitment,m.c0.flexible,
              m.now,m.later,m.end,m.u,m.kI,m.kR,m.kB,m.share,m.xi,m.theta,
              m.shares,m.other,m.feed0,m.mix,m.ded,m.expo,m.slopes,m.cscale,m.eta,m.usable)
    return tuple((a.dtype.str,a.shape,a.tobytes()) for a in map(np.asarray,fields))


def freeze(t, x0, key):
    """Call under the original BOTH installation, before entering par.shift."""
    m = t.m
    sign = key['sign']
    screen.old.informed._index(sign, range(1,16,2))
    require(not hasattr(m.base_model,'_local_dispatch_shift') and m.pickup_r == .09375
            and x0.shape in ((27,),(1,27)) and np.isfinite(x0).all(), 'Original signed start')
    starts = []
    for i in (sign,sign-1):
        # Run the signed scale and persistence checks on the historical model
        # only. Running them on the new kernel would reject valid experiments.
        s = signed._opening(t,key['cover'],i)
        s[[0,23]] += key['delta'][0]
        s[1] += key['delta'][1]
        s[17] = key['ratio']*m.c0.q
        s[18] -= m.pickup_r*m.c0.commitment
        direct = screen.old.root(t,key['cover'],i,key['ratio'],key['delta'])
        reference = screen.model.opening(m,direct)
        require(peak(s-reference) <= ck.threshold('initial'), 'Original opening and titles')
        starts.append(s)
    require(peak(starts[0]-x0.reshape(27)) <= ck.threshold('initial'), 'Wrong historical opening')
    return dict(key=deepcopy(key), starts=starts, fixed=_fixed(t), params=asdict(m.p),
                base=par.values(t), primitive=tuple(m.primitive))


def _check_parameter(t, frozen, name, step):
    """Compare the entire parameter record, not just the nominated scalar."""
    m = t.m
    require(name in par.NAMES and step in par.STEPS and not isinstance(step,(bool,np.bool_))
            and getattr(m.base_model,'_local_dispatch_shift',None) == name,
            'Expected local shift context')
    expected = deepcopy(frozen['params'])
    scalars = frozen['base'].copy()
    value = scalars[name]*exp(float(step))
    scalars[name] = value
    vectors = dict(demand_rho=('shock_persistence',0), ore_sigma=('shock_scales',1),
                   gamma_F=('gamma',3))
    if name in vectors:
        field, i = vectors[name]
        vec = list(expected[field])
        vec[i] = value
        expected[field] = tuple(vec)
    elif name in ('adjustment_q','storage_linear'):
        expected[name] = value
    primitive = list(frozen['primitive'])
    if name == 'ore_sigma':
        primitive[1] = value
    require(asdict(m.p) == expected and par.values(t) == scalars
            and m.charge_store == expected['storage_linear'] and tuple(m.primitive) == tuple(primitive)
            and _fixed(t) == frozen['fixed'], 'Unexpected change to coefficients, units or policy')


def _opening(m, key, source):
    """Rebuild free goods by subtracting paid stock from the survey total."""
    x = source.copy()
    older = (x[19]-(1.-m.late)*x[5])/m.late
    x[18] = key['cover']*m.c0.q-m.e*x[19]/m.loss-m.pickup_r*older
    require(older > 0. and x[18] >= 0. and np.isfinite(x).all(), 'Funded two-lot opening')
    return x


def _production(t, x, v, z, y, u):
    """Independent physical marginal costs and producer continuation values."""
    m, p, n = t.m, t.m.p, len(x)
    levels = m.positive_anchor*np.exp(v[:, :24])
    margins = leaf.production.marginal(m,x,levels,levels[:,0],levels[:,19:22],
                                       v[:,26:]*m.c0.spot)
    later = m.positive_anchor*np.exp(u[:, :24])
    weight = p.beta*(levels[:,8,None]/later[:,8].reshape(n,8))**p.gamma[1]/8.
    expected_change = (weight*(later[:,0].reshape(n,8)-levels[:,0,None])).sum(1)
    # At fixed processing volume only the mix penalty varies with Q.
    # The separate-line fee is already accounted for by the own-line MC.
    qrow = (levels[:,4]-levels[:,3]/p.al-margins['mc']-margins['credit']
            +m.theta*m.xi*(margins['toll']-m.theta*levels[:,0])
            -m.k*(levels[:,0]-x[:,17])+p.adjustment_q*(expected_change-levels[:,0]+x[:,4]))
    capital = y[:,6]+y[:,9:11]@p.ramp_weights
    saving = m.chi*(later[:,19:22]-y[:,20:23])/capital[:,None]
    line = margins['entry']-(weight[:,:,None]*saving.reshape(n,8,3)).sum(1)
    return dict(production=peak(qrow,line),
                production_scaled=peak(qrow/m.c0.spot,line/m.marginal_scale),
                order_carry=peak(y[:,19].reshape(n,8)-z['due_next'][:,None]))


def _sign(t, x, v, key, sign, expected):
    """Retain #607 dynamic and leaf checks with the independently rebuilt opening."""
    m, H = t.m, len(v)-1
    x0 = x[0][0]
    older = (x0[19]-(1.-m.late)*x0[5])/m.late
    measured = x0[18]+m.e*x0[19]/m.loss+m.pickup_r*older
    maximum = dict(initial=peak(t.s-x0, x0-expected, measured-key['cover']*m.c0.q))
    minimum, branches = {}, 0
    for j,(a,b) in enumerate(zip(x,v,strict=True)):
        require(a.shape==(8**j,27) and b.shape==(8**j,32) and
                np.isfinite(a).all() and np.isfinite(b).all(), 'Complete layers')
        width = 768 if j==H else 80
        for i in range(0,len(b),width):
            sl = slice(i,i+width)
            z,e,l,*_ = accounts.controls(t,a[sl],b[sl])
            combine(maximum,e)
            combine(minimum,l,True)
            if j==H:
                combine(maximum,leaf.leaf(t,a[sl],b[sl],z))
                continue
            sub = slice(8*i,8*(i+width))
            y,u = x[j+1][sub],v[j+1][sub]
            e,l = parent(t,a[sl],z,y,u,j+1==H)
            e.update(_production(t,a[sl],b[sl],z,y,u))
            e['transition'] = max(e['transition'], e['order_carry'])
            e.update(transition_plan=peak(y[:,17].reshape(-1,8)-z['planned'][:,None]),
                     shock_all=signed._innovation_error(m,a[sl],y))
            combine(maximum,e)
            combine(minimum,l,True)
            branches += len(z['q'])*16
    require(branches==16*(8**H-1)//7 and all(np.isfinite(list(q.values())).all()
            for q in (maximum,minimum)), 'No silent non-finite residual')
    # Apply the original state cutoffs to additional transition identities.
    tol = lambda k: ck.threshold({'transition_plan':'transition','shock_all':'shock',
                                  'paid_carry':'transition'}.get(k,k))
    failed = {k:f for k,f in maximum.items() if f>tol(k)}
    bad = {k:f for k,f in minimum.items() if f<=0.}
    limit = t.measure(x,v)['limit']
    margins = arrival.s.d.margins(t,x,v)
    ok = limit<=ck.threshold('raw') and not failed and not bad and not any(
        r['nonpositive'] or r['over'] for r in margins)
    return dict(sign=sign, fraction=1., branches=branches, passed=bool(ok),
                failed=failed, bad=bad, maxima=maximum, minima=minimum,
                limit=limit, margins=margins)


def verify(t, x, v, key, frozen, name, step):
    """Call inside BOTH and the named signed par.shift, with all four transitions."""
    require(key == frozen['key'] and len(x) == len(v) == 5, 'Same signed key and depth')
    _check_parameter(t, frozen, name, step)
    for j, (a,b) in enumerate(zip(x,v,strict=True)):
        for layer,width in ((a,27),(b,32)):
            require(isinstance(layer,np.ndarray) and layer.shape == (8**j,width)
                    and layer.dtype == np.float64 and np.isfinite(layer).all(), 'Complete saved tree')
    m = t.m
    original = t.s
    sign = key['sign']
    rows = []
    try:
        for side, base in enumerate(frozen['starts']):
            expected = _opening(m,key,base)
            if side == 0:
                require(peak(original-expected,x[0][0]-expected) <= ck.threshold('initial'),
                        'Replayed root must preserve historical innovations and cover')
            t.s = original.copy()
            t.s[3] -= side*2.*m.p.shock_scales[3]
            rebuilt = arrival.b.states(t,v)
            for j,(saved,layer) in enumerate(zip(x,rebuilt,strict=True)):
                gap = saved-layer
                gap[:,3] -= side*2.*m.p.shock_scales[3]*m.p.shock_persistence[3]**j
                arrival.rr.close(gap,0.,arrival.b.K['state'])
            rows.append(_sign(t,rebuilt,v,key,sign-side,expected))
    finally:
        t.s = original
    require(len(rows)==2 and tuple(r['sign'] for r in rows)==(sign,sign-1),
            'Complete collateral pair')
    return rows
