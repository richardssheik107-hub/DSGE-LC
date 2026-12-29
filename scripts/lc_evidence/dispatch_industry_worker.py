"""#884. Worker allocation and conditional one-period bond valuation at a fixed #801 point."""
from pathlib import Path

import numpy as np

from .record import ROOT, require

FILES = [Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_industry_worker.py']
TOL = 1.e-8


def _array(x, shape, name):
    v = np.asarray(x)
    require(v.shape == shape and v.dtype.kind in 'fiu' and np.isfinite(v).all(),
            'Finite real '+name)
    return v.astype(float, copy=False)


def _parent(c):
    s = c['s']
    require(isinstance(s, (int, np.integer)) and not isinstance(s, bool) and 0 <= s < 8,
            'One realized first child')
    return c['r'], s


def _path(r, s, key):
    """Child s, then its eight successors, in the original #793 order."""
    a = _array(r[key+'1'][s], (), key+'1')
    b = _array(r[key+'2'][s], (8,), key+'2')
    return np.r_[a, b]


def _worker(r, s, price, f, Q):
    omega, L = (_path(r, s, k) for k in ('omega', 'picked'))
    prob = _array(r['prob2'][s], (8,), 'conditional probabilities')
    gamma = _array(r['gamma'], (4,), 'risk aversions')[0]
    a0, A, al, n, a, b, sigma, chi, eta, beta, k, star = (
        float(_array(r[name], (), name)) for name in
        ('a0', 'A', 'al', 'alpha_n', 'alpha_s', 'alpha_c', 'epsilon',
         'chi', 'eta', 'beta', 'flex_k', 'flex_star'))
    require(min(a0, A, al, n, a, b, beta, gamma, chi, eta) > 0. and n+a < 1.
            and sigma > 1. and min(k, star) >= 0. and (prob > 0.).all()
            and abs(prob.sum()-1.) <= 1.e-12, 'Conditional technology and probabilities')
    require(all((x > 0.).all() and np.isfinite(x).all() for x in (price, f, Q, L, omega))
            and (omega < 1.).all(), 'Positive nine-node worker inputs')

    # For ordinary-goods expenditure share x, wage = w0*x**(-1/h).
    # At w0 the basic share alone is one. Battery sales are fixed by
    # the marginal receipt price, and pb scales with wage**n. Therefore
    # x + B*x**n = 1 where B is the battery share evaluated at w0.
    h = sigma-1.
    flex_price = price+k*np.maximum(f-star, 0.)
    sales = flex_price*f/a
    w0 = a0*(1.-omega)**(1./h)
    pb0 = sales/(A*(n*sales/w0)**n * f**a * L**b)
    logB = np.log(omega)-h*np.log(pb0)
    hi = np.minimum(0., -logB/n)
    lo = hi-np.log(2.)/n
    for _ in range(55):
        mid = (lo+hi)*.5
        small = np.logaddexp(mid, logB+n*mid) < 0.
        lo, hi = np.where(small, mid, lo), np.where(small, hi, mid)
    wage = w0*np.exp(-.5*(lo+hi)/h)
    nd = n*sales/wage
    yb = A*nd**n * f**a * L**b
    p0, pb = wage/a0, sales/yb
    output = yb*pb**sigma/omega
    y0 = (1.-omega)*p0**(-sigma)*output
    labor = y0/a0 + nd + Q/al
    cw = (wage/(chi*labor**eta))**(1./gamma)
    MW = beta*(cw[0]/cw[1:])**gamma
    qW = float(prob@MW)
    result = dict(cw=cw, wage=wage, labor=labor, output=output, p0=p0, pb=pb,
                  y0=y0, yb=yb, nd=nd, flex_price=flex_price, MW=MW, qW=qW)
    require(all(np.isfinite(v).all() and np.all(v > 0.) for v in result.values())
            and np.max(abs((1.-omega)*p0**(-h)+omega*pb**(-h)-1.)) <= 1.e-12,
            'Positive conditional CES solution and unit price index')
    return result


def measure(c, y):
    """Evaluate a #797 context and #801 homogeneous 34-vector, without refitting.

    P, f and Q are original levels after the #797 maps. The realized second
    shipment is recovered by c['f'], not read from the first-plan slot.
    MW is the unweighted worker SDF from s to its eight children. qW is
    the E35 bond price for a slack worker floor. With a binding floor it
    is only a lower bound, before residual tolerance.
    """
    r, s = _parent(c)
    y = _array(y, (34,), 'homogeneous point')
    require(y[-1] == 1., 'Unit homogeneous constant')
    return _worker(r, s, *(_array(c[key], (9, 34), key+' map')@y for key in ('P', 'f', 'Q')))


def baseline(c):
    """Check the D allocation and incoming worker SDF against #793 in model units."""
    r, s = _parent(c)
    out = _worker(r, s, *(_path(r, s, key) for key in ('P', 'flex', 'Q')))
    source = {k: _path(r, s, k) for k in ('wage', 'p0', 'pb', 'nd', 'yb', 'output', 'y0')}
    source['labor'] = _path(r, s, 'nw')
    source['cw'] = np.r_[_array(r['cons1'][s], (4,), 'first consumption')[0],
                         _array(r['cons2'][s], (8, 4), 'second consumption')[:, 0]]
    source['MW'] = _array(r['M2'][s], (8, 4), 'incoming pricing kernels')[:, 0]
    source['qW'] = _array(r['bond1'][s], (), 'first bond price')
    peak = max(float(np.max(np.abs(out[key]-ref))) for key, ref in source.items())
    require(peak <= TOL, 'Original D worker allocation, SDF and E35 price')
    return dict(out, peak=peak)
