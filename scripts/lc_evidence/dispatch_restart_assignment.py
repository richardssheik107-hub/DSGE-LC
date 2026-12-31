"""#1014. One retrospective contract allocation on the #1012 conditional producer problem."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve

from . import dispatch_restart_hours as hours
from .record import ROOT, VERIFY, fingerprints, read, require, write_json

joint = hours.joint
REG = ROOT / 'references/lc_evidence_dispatch_restart_assignment_20261231.json'
PUBLIC = VERIFY / REG.name
TEST = ROOT / 'tests/test_lc_dispatch_restart_assignment.py'
FILES = list(dict.fromkeys([*hours.FILES, hours.PUBLIC, REG, Path(__file__).resolve(), TEST]))
DAYS = 20
OLD = (.6, .2, .2)
NEW = (.7, .2, .1)
BAND, EPS, TOL = .01, joint.EPS, joint.TOL
STEP = 1.e-22


def signature():
    s = read(REG)
    require((s['id'], s['parent'], s['policy'], s['pair'], s['months'], s['days'],
             s['reference_days'], tuple(s['reserved']), tuple(s['march_tasks']),
             s['band'], s['identity'], s['tolerance'], s['complex_step'], s['retrospective']) ==
            (1014, 1012, 'original', 0, ['2026-02', '2026-03'], [DAYS, 31], 30,
             OLD, NEW, BAND, EPS, TOL, STEP, True), 'One post hoc assignment only')
    hours.verify(read(hours.PUBLIC))
    return joint.supply.RUN.canonical(fingerprints(FILES))


def weights(a, b):
    w = np.r_[b.prob, np.repeat(b.prob*b.fwd, 8)*a.prob[8:]]
    require(np.isfinite(w).all() and w.min() > 0, 'Positive branch weights')
    return w


def objective(a, b, c, tasks, z):
    """Independent scalar objective in primitive units, up to choice-invariant terms."""
    x = z.reshape(72, 8)
    y, A, E = x[:, :3], x[:, 3:6], x[:, 6:]
    q = y.sum(1)+tasks.sum(1)
    prev = np.r_[b.q0, np.repeat(q[:8], 8)]
    plan = (a.prob*q).reshape(-1, 8).sum(1).repeat(8)
    open_ore = np.vstack([b.origin, np.repeat(E[:8], 8, axis=0)])
    last = np.vstack([b.A0, np.repeat(A[:8], 8, axis=0)])
    buy = E-open_ore+y[:, :2]/b.feed0
    rush = b.share*(q-a.stock)-(1-b.share)*.99*a.free0
    cost = (a.mu+a.exog-a.spot)*q + .5*b.u*np.where(rush.real > 0, rush, 0.)**2
    cost += .5*b.xi*(b.theta*q-a.T)**2 + .5*b.k*(q-plan)**2 + .5*b.adjustment_q*(q-prev)**2
    cost[8:] += b.adjustment_q*(.5*c.fwd*q[8:]**2-c.E_Q*q[8:])
    fee = .5*b.kR*(buy-1.)**2+.5*b.kB*E**2
    fee[8:] -= c.E_R*E[8:]
    cost += fee@b.feed0
    op = b.cscale*a.K[:, None]*(A/a.K[:, None])**b.eta/b.eta
    op += .5*b.chi*(A-last)**2/a.K[:, None]
    op[8:] += b.chi*(.5*c.E_K[:, None]*A[8:]**2-c.E_A*A[8:])
    cost += op@b.shares
    for output, area, slope in ((y, b.other, b.slopes), (tasks, b.ded*b.mix, a.st)):
        slots = area*A*a.h
        cost += (slots*(a.pivot+.5*slope*(output/slots-b.r0)**2)).sum(1)
    return weights(a, b)@cost


def correction(a, b, tasks):
    """Keep the original slots. Change the assigned quantities and their activation cost."""
    old = a.T[:, None]*b.mix
    require(tasks.shape == old.shape and np.isfinite(tasks).all() and tasks.min() > 0
            and np.max(abs(tasks.sum(1)-a.T)) < EPS and np.array_equal(tasks[:8], old[:8]),
            'Unchanged February and conserved client quantities')
    slots = b.ded*b.mix
    require(np.all(b.usable*slots*a.h*a.K[:, None] > tasks), 'Inherited dedicated slots')
    a.d[-tasks.size:] = -tasks.ravel()
    return .5*a.st*(tasks**2-old**2)/(a.h*slots)


def equations(a, b, tasks, delta, z, lam):
    v = joint.evaluate(b, a, z, lam, True)
    v.crit -= a.L.T@(delta/v.A**2).ravel()
    v.J += a.L.T@sp.diags((2*delta/v.A**3).ravel())@a.L
    v.tr = tasks/(b.ded*b.mix*v.A*a.h)
    v.merit = float(max(np.max(abs(v.crit)), np.max(abs(np.minimum(lam, 10*v.slack)))))
    return v


def audit(a, b, c, tasks, z, v):
    """Differentiate every variable, independently price the slot constraints and check units."""
    w = weights(a, b)
    test = z.astype(complex)
    grad = np.empty_like(z)
    for k in range(z.size):
        test[k] += 1j*STEP
        grad[k] = objective(a, b, c, tasks, test).imag/STEP
        test[k] = z[k]
    lam, psi = v.l.reshape(2, 72, 3)
    gradient = grad.reshape(72, 8)/w[:, None]
    gradient[:, :3] += lam
    gradient[:, 3:6] -= b.usable*a.h*(b.other*lam + b.ded*b.mix*psi)
    gradient[:, 6:] /= b.feed0
    scale = np.r_[np.full(3, b.P0[0]), b.shares*b.chi, [b.kR, b.kR]]
    diff = gradient.ravel()-v.crit
    slack = np.r_[(b.usable*a.h*v.A*b.other-v.y).ravel(),
                  (b.usable*a.h*v.A*b.ded*b.mix-tasks).ravel()]
    errors = [diff, slack-v.slack, v.E-v.B-v.buy+v.y[:, :2]/b.feed0,
              v.B[8:]-v.E[:8].repeat(8, axis=0), v.H-a.plan@v.Q,
              np.ptp(v.H.reshape(-1, 8), axis=1), (v.y+tasks).sum(1)-v.Q,
              v.y-a.h*v.A*b.other*v.rate, tasks-a.h*v.A*b.ded*b.mix*v.tr]
    require(all(np.isfinite(t).all() and np.max(abs(t)) < EPS for t in errors),
            'Independent scalar gradient, inheritance and separate capacities')
    checks = [gradient, gradient/scale, v.crit.reshape(72, 8)/scale, np.minimum(v.l, slack),
              v.l*slack, np.asarray(v.merit)]
    require(all(np.isfinite(t).all() and np.max(abs(t)) < TOL for t in checks),
            'Raw and scaled first-order conditions and nonnegative complementarity')
    require(all(np.isfinite(t).all() and np.min(t) > 0 for t in
                (v.y, v.buy, 1+v.E, v.A, a.K[:, None]-v.A, v.Q+.99*a.S0-a.S-a.X)),
            'Conditional interior and positive flexible dispatch')
    return int(z.size)


def producer(b, c):
    require(np.array_equal(b.mix, OLD) and np.array_equal(c.mix, OLD)
            and np.max(abs(b.other+b.ded*b.mix-b.shares)) < EPS, 'Original dedicated shares')
    a = joint.structure(b, c)
    joint.capacity(b, a, hours.clock(DAYS))
    ref = joint.solve(b, a)
    joint.diagnostics(a, b, ref)
    original = a.T[:, None]*b.mix
    tasks = original.copy()
    tasks[8:] = a.T[8:, None]*NEW
    start = np.c_[ref.y, ref.A, ref.E].ravel()
    nref = audit(a, b, c, original, start, ref)
    delta = correction(a, b, tasks)
    z = start.copy()
    lam = ref.l.copy()
    active = lam > TOL
    require(np.array_equal(np.flatnonzero(active), np.arange(216, 240)),
            'Exactly the original February toll face')
    require(equations(a, b, tasks, delta, z, lam).merit > TOL, 'Relabelling fails stationarity')
    C = a.C[active]
    for _ in range(16):
        v = equations(a, b, tasks, delta, z, lam)
        if v.merit < joint.TARGET:
            break
        jac = sp.bmat([[v.J, C.T], [C, None]], format='csc')
        step = spsolve(jac, np.r_[-v.crit, v.slack[active]])
        z += step[:z.size]
        lam[active] += step[z.size:]
        require(np.isfinite(z).all() and np.all(z.reshape(72, 8)[:, 3:6] > 0), 'Interior step')
    else:
        raise RuntimeError('Fixed-face conditional check failed')
    require(np.array_equal(v.l > TOL, active) and np.array_equal(v.P, ref.P)
            and objective(a, b, c, tasks, z) < objective(a, b, c, tasks, start),
            'No change to prices or active set, strict conditional improvement')
    ntest = audit(a, b, c, tasks, z, v)
    return ref.y+original, v.y+tasks, [nref, ntest]

def batch_check(b, c):
    """A possible order-level split only if eligibility is decided separately by lot."""
    first = (b.S-b.stock).repeat(8)/.09375
    second = (c.S-c.stock)/.09375
    fresh = .5*.75*(.75*second+.25*first)
    early = .5*(c.stock-c.I)
    eligible = .5*.75*.75*second
    new_early = early-.5*.25*.25*second/.99
    change = NEW[0]-OLD[0]
    require(np.max(abs(fresh+early-c.T)) < EPS and
            all(np.all(t > 0) for t in (first, second, early, fresh, eligible, new_early)),
            'Original cohorts, no reassignment of previously produced material')
    before = change*fresh/eligible
    after = change*early/new_early
    require(np.max(np.ptp(before.reshape(8, 8), axis=1)) < EPS and
            np.max(abs(before*eligible+after*new_early-change*c.T)) < EPS,
            'February decision made at parent, current lot chosen in March')
    return dict(early_only=int(np.sum(change*c.T <= OLD[2]*early)),
                separate_lots=int(np.sum((before <= OLD[2]) & (after <= OLD[2]))))


def total_mask(qty, opening, feb, mar, cumulative):
    require(qty.shape == (72, 3) and np.isfinite(qty).all() and qty.min() > 0 and opening > 0,
            'Positive totals and ordered addresses')
    q = qty.sum(1)
    prev, now = q[:8].repeat(8), q[8:]
    ratios = np.column_stack((prev/opening, now/prev, now/opening))
    bounds = np.asarray((feb, mar, cumulative))
    require(bounds.shape == (3, 2) and (bounds[:, 0] > 0).all()
            and (bounds[:, 1] > bounds[:, 0]).all(), 'All three ratio bands')
    return ((ratios >= bounds[:, 0]) & (ratios <= bounds[:, 1])).all(1)


def counts(qty, mask, observations):
    """Use one common growth conversion for every route and every retained address."""
    require(observations.shape == (2, 3) and np.isfinite(observations).all() and
            np.all(observations > 0) and mask.shape == (64,) and np.any(mask), 'Comparable routes')
    growth = np.log(qty[8:]/qty[:8].repeat(8, axis=0))[mask]
    error = growth - np.log(observations[1]/observations[0])
    relative = growth[:, 0]-growth[:, 2]
    require(np.isfinite(error).all(), 'Finite route differences')
    return dict(total=int(mask.sum()), relative_up=int((relative > 0).sum()),
                relative_close=int((abs(error[:, 0]-error[:, 2]) <= 2*BAND).sum()),
                direct=int((np.max(abs(error), axis=1) <= BAND).sum()),
                single_scale=bool(error.max()-error.min() <= 2*BAND))


def summarize(data, cumulative, observations):
    b, c = (joint.supply.read_case(data, 'original', j) for j in (1, 2))
    require(np.all(b.q0 == b.q0[0]), 'Same January output for all eight branches')
    base, changed, dimensions = producer(b, c)
    masks = [total_mask(t, b.q0[0], b.qband, c.qband, cumulative) for t in (base, changed)]
    require(np.array_equal(*masks), 'Same addresses, no re-selection')
    return dict(gradient_rows=dimensions, conditional_checks=True, same_addresses=True,
                order_rights=batch_check(b, c), original=counts(base, masks[0], observations),
                changed=counts(changed, masks[1], observations))


def examine(lab, edition):
    code = signature()
    data = joint.supply.extract(lab, edition)
    cumulative, lower = hours.observation(lab, edition)
    panel = hours.routes.load(lab)[0]['single29']
    days = joint.supply.gate.paths.TREE
    q = np.array([panel['q'][panel['month'].index(d)] for d in days])
    require(lower == [hours.composition(q, half) for half in hours.HALF], 'Same one-edition table')
    report = summarize(data, cumulative, q)
    require(code == signature(), 'Frozen dependencies')
    return dict(id=1014, code=code, counterexample=report)


def verify(out):
    require(set(out) == {'id', 'code', 'counterexample'} and out['id'] == 1014,
            'Portable counterexample only')
    expected = dict(gradient_rows=[576, 576], conditional_checks=True, same_addresses=True,
                    order_rights=dict(early_only=0, separate_lots=64),
                    original=dict(total=4, relative_up=0, relative_close=0, direct=0, single_scale=False),
                    changed=dict(total=4, relative_up=4, relative_close=4, direct=0, single_scale=True))
    require(joint.supply.RUN.canonical(out['counterexample']) == joint.supply.RUN.canonical(expected),
            'Only registered counts and Boolean decisions')
    require(out['code'] == signature(), 'Source fingerprint')
    return True


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab', type=lambda x: Path(x).resolve())
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if args.lab:
        result = examine(args.lab, 'A')
        require(result == examine(args.lab, 'B'), 'Independent archival editions')
    else:
        result = read(PUBLIC)
    verify(result)
    if args.publish:
        require(args.lab and not PUBLIC.exists(), 'No overwrite of frozen public decision')
        write_json(PUBLIC, result)
    require(result == read(PUBLIC), 'Signed result')
    print('1014 verified')
