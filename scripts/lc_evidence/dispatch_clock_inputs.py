"""#643. Stream the paired #571 and #607 BOTH trees in their registered order."""

from itertools import product
from pathlib import Path

import numpy as np

from . import dispatch_market605 as market
from .record import ROOT, digest, read, require


REG = ROOT / 'references/lc_evidence_dispatch_demand_clock_20261228.json'
FILES = list(dict.fromkeys([*market.FILES, REG, Path(__file__).resolve()]))
solver, receipts = market.solver, market.receipts
ARM = 'both'
RULES = ('i1_near', 'i1_free', 'i3_near', 'i3_free')
SIGNS = np.array(list(product((-1.,1.), repeat=4)))


def _support(t):
    require(np.array_equal(t.m.eps, SIGNS) and np.array_equal(t.m.prob, np.full(16, 1./16))
            and np.array_equal(t.prob, np.full(8, 1./8)) and t.lam == 1.,
            'Registered innovation and paired collateral support')


def _sealed(root, rule, origin, targets):
    signed = {}
    for lane in range(4):
        pairs = receipts.lane(root, ARM, rule, lane, origin)
        require(set(pairs) == set(solver.lag.pairs(lane)) and not signed.keys() & pairs.keys(),
                'Exact disjoint #607 lane order and membership')
        folder = root / ARM / rule / f'lane{lane}'
        review = read(folder / 'review.json')
        require(receipts._same(review,dict(index=digest(folder / 'index.json'),edition='B',passed=44)),
                'B review must accept the entire #607 BOTH lane')
        signed.update(pairs)
    require(signed.keys() == targets, 'Every registered date and pair must be signed')
    return signed


def _accepted(row, key, source):
    last = row['steps'][-1]
    require(row['passed'] is True and row['arm'] == ARM and row['source'] == source
            and last['label'] in ('direct','retry'), 'Original accepted #607 BOTH full step')
    checks = last['checks']
    require(type(checks) is list and len(checks) == 2 and [r['sign'] for r in checks] == [key['sign'],key['sign']-1]
            and all(type(r['sign']) is int and r['passed'] is True and type(r['branches']) is int
                    and r['branches'] == 9360 and not r['bad'] and not r['failed'] for r in checks),
            'Accepted #607 BOTH tree must cover both original signs')


def generate(base, root, rule):
    """Yield (day, pair, target layer, model, identity tree, BOTH tree) for all 176 pairs."""
    base, root = map(receipts._root, (base,root))
    spec = read(REG)
    require(spec['id'] == 643 and spec['source'][:3] == [571,607,608]
            and tuple(solver.PLAN['rules']) == RULES and rule in RULES
            and not root.is_relative_to(base) and not base.is_relative_to(root), 'Registered #643 inputs and rule')
    days = tuple(market.DATES)
    schedule = {d:market.market.opening(d) for d in days}
    require(len(days) == 22 and days == tuple(sorted(schedule))
            and len({m for m,_ in schedule.values()}) == 21
            and sum(j==3 for _,j in schedule.values()) == 1, 'Complete original target calendar')
    t, source, origin = solver.prepare(base, rule, 'B')
    _support(t)
    directory = root / 'runs607'
    sealed = _sealed(directory, rule, origin, {(d,k) for d in days for k in range(8)})
    for d in days:
        month, horizon = schedule[d]
        opening = None
        for k in range(8):
            require('pickup_r' not in vars(t.m) and 'guard_rho' not in vars(t.m), 'Resume with the uninstalled model')
            previous = t.s
            try:
                key,x,v,sha = source(d,k)
                require(receipts._hash(sha) and key['day'] == d and type(key['sign']) is int and key['sign'] == 2*k+1
                        and type(key['layer']) is int and key['layer'] in (1,2)
                        and (key['month'],key['layer']) == (month,horizon-1), 'Original opening, sign and target layer')
                same_day = [key[name] for name in ('cover','ratio','delta')]
                if opening is None:
                    opening = same_day
                require(receipts._same(same_day,opening), 'Same measured opening across all eight pairs')
                solver.screen.old.informed._layout(x,v)
                path = directory / ARM / rule / f'lane{k%4}' / d / f'pair{k}'
                audit = path / 'audit.json'
                require(digest(audit) == sealed[d,k], 'Exact signed #607 attempt')
                row,both = solver.replay(t,path,ARM,key,sha,False)
                require(both is not None and digest(audit) == sealed[d,k], 'Intact accepted #607 candidate')
                _accepted(row,key,sha)
                solver.screen.old.informed._layout(*both)
                with market.model.installed(t,ARM):
                    expected = market.model.opening(t.m,x[0][0])
                np.testing.assert_allclose(both[0][0][0],expected,atol=1.e-11,rtol=0.)
            finally:
                t.s = previous
            yield d,k,key['layer'],t,(x,v),both
            del x,v,both
