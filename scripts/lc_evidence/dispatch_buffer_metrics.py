"""#773. Matched scoring for the registered three-date coupled buffer pilot."""
from pathlib import Path

import numpy as np

from . import dispatch_forecast_inputs as forecast, dispatch_forecast_score as score
from .record import ROOT, digest, read, require


REG = ROOT/'references/lc_evidence_dispatch_buffer_solve_20261229.json'
SCALE = ROOT/'docs/validation/lc_evidence_dispatch_opening_scale_20261229.json'
FILES = list(dict.fromkeys([*forecast.FILES, *score.FILES, SCALE, REG, Path(__file__).resolve()]))
DAYS = ('2024-10', '2025-05', '2026-03')
FAILED = ('2025-05',)
LAYERS = (1, 1, 2)
TOL = 1.e-10
FIELDS = (*forecast.MARKET, 'premium', 'plan', 'execution', 'orders', 'picked', 'flex',
          'use', 'buyer_stock', 'buyer_open', 'q', 'plant_stock', 'prev_plant_stock',
          'plant_change', 'gate', 'prior_held', 'held', 'due', 'free', 'prev_free',
          'q_sc', 'q_mica', 'q_salt', 'prior_basis')
INDEX = {name: i for i, name in enumerate(FIELDS)}


def same(a, b, message, tol=TOL):
    require(np.shape(a) == np.shape(b) and np.allclose(a, b, rtol=0., atol=tol), message)


def fields(b, X, V, j):
    """One settled market row per retained target address.

    The first four are #733 logs. Premium is in original real price units.
    Plan, execution and the previous basis are logs. Each physical level or
    flow is divided by this branch's own previous production, as in #656.
    """
    clock = (b.ns, b.nu)
    require(clock in ((27, 32), (28, 33)) and j in (1, 2) and len(X) == len(V) == 5
            and np.array_equal(b.prob, np.full(8, 1./8.))
            and b.m.title_excluded == 0. and b.m.pickup_r == .09375 and b.m.loss == .99,
            'Original installed BOTH tree or its receiving-stock extension')
    n = 8**j
    for i in range(j-1, j+2):
        for array, k in ((X[i], b.ns), (V[i], b.nu)):
            require(array.shape == (8**i, k) and array.dtype.kind == 'f'
                    and np.isfinite(array).all(), 'Keep finite original retained addresses')
    before, now, after = (b.allocation(X[i], V[i]) for i in range(j-1, j+2))
    for i, z, following in ((j-1, before, X[j]), (j, now, X[j+1])):
        same(b.move(X[i], z).reshape(following.shape), following,
             'Use each retained successor under the same history', tol=1.e-8)

    def prev(key):
        return np.repeat(before[key], 8)

    q0, q = prev('q'), now['q']
    h = prev('planned')
    p0, p, f = prev('spot'), now['spot'], now['forward']
    s0, s = prev('plant_stock'), now['plant_stock']
    p_next = after['spot'].reshape(n, 8)
    require(all(np.isfinite(x).all() and (x > 0.).all()
                for x in (p0, p, f, p_next, q0, q, h, s0, s, prev('forward'))),
            'Positive #733 market levels and their own parent anchors')
    same(X[j][:, 4], q0, 'Inherit own prior output')
    same(X[j][:, 17], h, 'Inherit originally chosen plan')
    same(now['held_old'], prev('held'), 'Inherit contractual held material separately')
    flex = now['ds']
    if clock == (28, 33):
        used, buyer_stock, buyer_open = (now[key] for key in ('buyer_use', 'buyer_stock', 'buyer_open'))
        same(buyer_open, prev('buyer_stock'), 'One inherited receiving stock per parent')
    else:
        used, buyer_stock, buyer_open = flex, np.zeros(n), np.zeros(n)
    same(used, b.m.loss*buyer_open+flex-buyer_stock, 'Separate purchases and flexible use')
    same(now['gate_out'], flex+now['picked'], 'Separate contract pickup from purchases')
    same(s, b.m.loss*s0+q-now['gate_out'], 'Physical plant balance excludes buyer stock')
    same(q, now['q_sc']+now['q_mica']+now['q_salt'], 'Realized route production')
    require(all((u > 0.).all() for u in (flex, used, now['picked'])), 'Interior input and pickup')
    out = np.column_stack((
        np.log(p/p0), np.log(q/q0), np.log(s/s0), np.log(f/p),
        p_next@b.prob-f, np.log(h/q0), np.log(q/h),
        *[v/q0 for v in (now['c'], now['picked'], flex, used, buyer_stock, buyer_open,
                         q, s, s0, s-s0, now['gate_out'], now['held_old'], now['held'],
                         now['due'], now['inv'], prev('inv'), now['q_sc'], now['q_mica'],
                         now['q_salt'])],
        np.log(prev('forward')/p0),
    ))
    require(out.shape == (n, len(FIELDS)) and np.isfinite(out).all(), 'Complete finite score fields')
    return out


def _point(a, y):
    forecast_metrics = score.metrics(a[:, :4], y, np.zeros(4))
    mean = a.mean(axis=0)
    return dict(energy=forecast_metrics['energy'],
                stock_error=float(abs(mean[2]-y[2])),
                direction=forecast_metrics['direction'].tolist(),
                joint_sign=bool(forecast_metrics['joint_sign']),
                joint_close=bool(forecast_metrics['joint_close']),
                branch_joint_close=float(forecast_metrics['probability']),
                mean=dict(zip(FIELDS, mean.tolist(), strict=True)))


def _register():
    plan = read(REG)
    require(plan['id'] == 773 and tuple(plan['dates']) == DAYS
            and plan['pairs'] == list(range(8)),
            'Score only the complete preregistered dates and opening pairs')
    scale = read(SCALE)
    require(scale['id'] == 762 and all(scale['rows'][d]['inside'] == scale['rows'][d]['physical'] == 0
                                     for d in FAILED),
            'Keep the preregistered #762 all-failed start')


def _compare(data, old, new):
    """Compare fully accepted cohorts. Caller owns signature and holding gates."""
    require(tuple(data['dates']) == forecast.DAYS and len(old) == len(new) == len(DAYS),
            'Complete original calendar and all three dated candidate matrices')
    detailed = {}
    for day, j, a, b in zip(DAYS, LAYERS, old, new, strict=True):
        n = 8**(j+1)
        require(all(isinstance(z, np.ndarray) and z.shape == (n, len(FIELDS))
                    and z.dtype.kind == 'f' and np.isfinite(z).all() for z in (a, b)),
                'All eight opening pairs in pair order; no partial or imputed month')
        i = data['dates'].index(day)
        y = data['actual'][i]
        same(a[:, :4], data['branches'][i], 'The old arm matches every signed #733 address')
        same(a[:, INDEX['plan']], data['branch_plan'][i], 'The old arm matches each signed plan')
        for z in (a, b):
            same(z[:, INDEX['plan']]+z[:, INDEX['execution']], z[:, 1],
                 'Plan and execution add to realized log output growth')
        same(a[:, INDEX['buyer_stock']], np.zeros(n), 'Frozen D has no buyer stock')
        same(a[:, INDEX['buyer_open']], np.zeros(n), 'Frozen D has no inherited buyer stock')
        aa, bb = _point(a, y), _point(b, y)
        paired = (b-a).reshape(8, 8**j, len(FIELDS)).mean(axis=1)
        detailed[day] = dict(n=n, truth=y.tolist(), announced_plan=float(data['plan'][i]),
                             old=aa, new=bb, paired_means=paired.tolist())

    dates = list(detailed.values())
    energy = {arm: float(np.mean([m[arm]['energy'] for m in dates]))
              for arm in ('old', 'new')}
    energy_gap = float(np.mean([m['new']['energy']-m['old']['energy'] for m in dates]))
    failed_improved = any(detailed[d]['old']['stock_error']-detailed[d]['new']['stock_error'] >= TOL
                          for d in FAILED)
    no_loss = all(not m['old']['joint_sign'] or m['new']['joint_sign'] for m in dates)
    no_deterioration = energy_gap < TOL
    gates = dict(failed_start_improved=failed_improved, no_joint_direction_lost=no_loss,
                 no_energy_deterioration=no_deterioration,
                 score_go_forward=failed_improved and no_loss and no_deterioration)
    hits = {}
    for arm in ('old', 'new'):
        n_sign = sum(m[arm]['joint_sign'] for m in dates)
        n_close = sum(m[arm]['joint_close'] for m in dates)
        directions = np.sum([m[arm]['direction'] for m in dates], axis=0).tolist()
        hits[arm] = dict(joint_sign=n_sign, joint_close=n_close,
                         direction=dict(zip(forecast.MARKET, directions, strict=True)))
    public = dict(months=len(DAYS), hits=hits, gates=gates)
    private = dict(data_sha256=data['sha256'], registration_sha256=digest(REG, lf=True),
                   scale_sha256=digest(SCALE, lf=True), field_order=list(FIELDS),
                   months=detailed, equally_weighted_energy=energy, energy_change=energy_gap,
                   gates=gates)
    return public, private


def evaluate(study, edition, old, new):
    """Return public gate counts and private details, with no writes or solve."""
    _register()
    return _compare(forecast.load(study, edition), tuple(old), tuple(new))
