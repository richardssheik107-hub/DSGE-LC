"""Direct physical audit of a #791 candidate in first-parent output units.

No matrix rows, solver or economic envelopes are used here. The input ledger
is one signed #758 parent, with its original fixed pickups and contract lots.
"""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
D, TOL = 92, 1.e-9
LOSS, BAND, EPS = .99, .01, 1.e-10


def _array(value, shape):
    a = np.asarray(value)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'Finite real array of shape '+str(shape))
    return a.astype(float, copy=False)


def _panel(raw, shape):
    cols = ('q', 'flex', 'batch', 'toll', 'free', 'free_floor', 'w', 'stock', 'prev_stock',
            'installed', 'own', 'ore', 'ore_floor')
    tail = dict(installed=(3,), own=(3,), ore=(2,), ore_floor=(2,))
    return {k: _array(raw[k], shape+tail.get(k, ())) for k in cols}


def _maximum(*terms):
    result = max(float(np.max(v)) for v in terms)
    require(np.isfinite(result), 'Finite normalized violations')
    return max(0., result)


def _band(truth, q, stock):
    # Closed #761 direction faces, measured as deviations in levels.
    z = truth[:, 1:3]
    level = np.column_stack((q, stock))
    low, high = z-BAND, z+BAND
    low[z > EPS] = np.maximum(low[z > EPS], EPS)
    high[z < -EPS] = np.minimum(high[z < -EPS], -EPS)
    flat = abs(z) <= EPS
    low[flat], high[flat] = -EPS, EPS
    return _maximum(np.exp(low)*level[:-1]-level[1:], level[1:]-np.exp(high)*level[:-1])


def _middle(lo, hi, stock, q):
    """Possible printed middle stock given both adjacent changes and its own box."""
    d1, d2 = np.diff(stock)
    slack1, slack2 = .01*q[1:]
    left = max(lo[3], lo[2]+d1-slack1, lo[5]-d2-slack2)
    right = min(hi[3], hi[2]+d1+slack1, hi[5]-d2+slack2)
    return float(left), float(right)


def _capacity(a, ore):
    # The two minerals have separate protected budgets. Only salt uses
    # installed capacity alone. Return three non-interchangeable limits.
    cap = a['installed'].copy()
    cap[..., :2] = np.minimum(cap[..., :2], a['own'][..., :2]+ore)
    return cap


def audit(first, second, box, s, t, truth, x, band):
    """Check one 92-coordinate vector, including its last unit coordinate.

    Only the eight successors of s may change second output. Elsewhere only
    dispatch can change then. Totals without explicit splits can be allocated
    exactly iff they fall between zero and the sum of nonnegative line limits.
    """
    require(all(isinstance(i, (int, np.integer)) and not isinstance(i, bool)
                and 0 <= i < 8 for i in (s, t)) and isinstance(band, (bool, np.bool_)),
            'Two child addresses and a boolean band flag')
    x = _array(x, (D,))
    truth = _array(truth, (2, 4))
    low, high = _array(box, (2, 8))
    require((high >= low).all() and low[0] > 0., 'Ordered boxes with positive prior output')
    a, b = _panel(first, (8,)), _panel(second, (8, 8))
    other = np.arange(8) != s
    siblings = np.arange(8) != t
    u = x[0]
    q1 = np.empty(8)
    q1[s], q1[other] = x[5], x[14:21]
    q2 = b['q'].copy()
    q2[s] = x[6:14]
    f1 = np.empty(8)
    f1[other] = x[21:28]
    f1[s] = a['flex'][s]+(q1[s]-a['q'][s])-x[1]
    v1 = (q1-a['q'])-(f1-a['flex'])
    v1[s] = x[1]
    f2 = np.empty((8, 8))
    f2[other] = x[35:91].reshape(7, 8)
    f2[s, siblings] = x[28:35]
    f2[s, t] = b['flex'][s, t]+LOSS*v1[s]+(q2[s, t]-b['q'][s, t])-x[2]
    v2 = LOSS*v1[:, None]+(q2-b['q'])-(f2-b['flex'])
    v2[s, t] = x[2]

    checks = dict(unit=abs(float(x[-1])-1.), scale=_maximum(1./high[0]-u, u-1./low[0]),
                  shipment=_maximum(-f1, -f2), batch=_maximum(a['batch']-q1, b['batch']-q2))
    # Seven off-history parents must protect original mineral use through all
    # descendants. Each of the 56 original later route outputs remains fixed.
    cap1 = _capacity(a, a['ore_floor'])
    fixed = b['own'][other]
    checks['fixed'] = _maximum(-fixed, fixed-b['installed'][other],
                               abs(q2[other]-fixed.sum(-1)-b['toll'][other]))
    own1 = q1-a['toll']
    checks['siblings'] = _maximum(-cap1[other], -own1[other], own1[other]-cap1[other].sum(1))
    # On the selected first child the two mineral decisions are explicit.
    # Each extra unit removes one from *each* later branch's available balance.
    split = np.r_[x[3:5], own1[s]-x[3]-x[4]]
    extra = split[:2]-a['own'][s, :2]
    checks['selected'] = _maximum(-split, split-a['installed'][s], extra-a['ore'][s])
    cap2 = _capacity(b, b['ore_floor'])[s]
    cap2[:, :2] = np.minimum(b['installed'][s, :, :2],
                            b['own'][s, :, :2]+b['ore_floor'][s]-extra)
    own2 = q2[s]-b['toll'][s]
    checks['successors'] = _maximum(-cap2, -own2, own2-cap2.sum(1))
    # First stock deviations need only preserve current free stock, since
    # all 64 later shipments are explicit. Subsequent actions are frozen.
    checks['stock'] = _maximum(-a['free']-v1, -b['free']-v2, -b['free_floor']-v2)
    q = np.array([1., q1[s], q2[s, t]])
    stock = np.array([a['prev_stock'][s], a['stock'][s]+v1[s], b['stock'][s, t]+v2[s, t]])
    checks['inherit'] = _maximum(abs(b['prev_stock']-a['stock'][:, None]))
    lo, hi = u*low, u*high
    checks['output'] = _maximum(lo[[1, 4]]-q[1:], q[1:]-hi[[1, 4]])
    h = np.array([a['w']@q1, b['w'][s]@q2[s]])
    checks['plans'] = _maximum(lo[6:]-h, h-hi[6:])
    left, right = _middle(lo, hi, stock, q)
    checks['middle'] = max(0., left-right)
    checks['band'] = _band(truth, q, stock) if band else 0.
    violation = float(max(checks.values()))
    return dict(violation=violation, ok=violation <= TOL, q1=q1, f1=f1, q2=q2, f2=f2,
                v1=v1, v2=v2, checks=checks, middle=(left, right))
