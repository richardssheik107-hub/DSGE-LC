"""#659. Disjoint streams from the signed #607 BOTH trees, with #571 ancestry."""
from pathlib import Path

import numpy as np

from . import dispatch_clock_inputs as clock
from .record import digest, read, require


FILES = [*clock.FILES, Path(__file__).resolve()]
RULE, ARM = 'i1_near', clock.ARM
market, solver, receipts = clock.market, clock.solver, clock.receipts


def _lanes(directory, rule):
    result = []
    for i in range(4):
        folder = receipts._root(directory/ARM/rule/f'lane{i}')
        _, index = receipts._receipt(folder/'index.json')
        _, review = receipts._receipt(folder/'review.json')
        result.append(dict(index=index, review=review))
    return result


def _source(t, source, d, k, schedule):
    month, horizon = schedule[d]
    key, x, v, sha = source(d, k)
    require(receipts._hash(sha) and key['day'] == d and type(key['sign']) is int and key['sign'] == 2*k+1
            and type(key['layer']) is int and key['layer'] in (1, 2)
            and (key['month'], key['layer']) == (month, horizon-1),
            'Same #571 opening, sign and target date')
    solver.screen.old.informed._layout(x, v)
    opening = [key[name] for name in ('cover', 'ratio', 'delta')]
    return key, x[0][0].copy(), sha, opening


def generate(base, root, rule, edition, lane, parts):
    """Yield day, pair, target layer, uninstalled model, (X,V), JSON seal.

    Archive edition and worker partition never enter the seal. Every process
    checks all four original lanes before replaying its assigned candidates.
    Callers install BOTH around their own work, outside this generator.
    """
    require(rule == RULE and ARM == 'both' and edition in ('A', 'B')
            and type(parts) is int and parts in (1, 2, 4, 8)
            and type(lane) is int and lane in range(parts), 'Registered #659 stream')
    base, root = map(receipts._root, (base, root))
    spec = read(clock.REG)
    require(spec['id'] == 643 and spec['source'][:3] == [571, 607, 608]
            and tuple(solver.PLAN['rules']) == clock.RULES
            and not root.is_relative_to(base) and not base.is_relative_to(root),
            'Original #643 source and distinct private directories')
    days = tuple(market.DATES)
    schedule = {d: market.market.opening(d) for d in days}
    require(len(days) == 22 and days == tuple(sorted(schedule))
            and len({m for m, _ in schedule.values()}) == 21
            and sum(j == 3 for _, j in schedule.values()) == 1, 'Complete target calendar')
    t, source, origin = solver.prepare(base, rule, edition)
    clock._support(t)
    directory = root/'runs607'
    seals = _lanes(directory, rule)
    signed = clock._sealed(directory, rule, origin, {(d, k) for d in days for k in range(8)})
    require(seals == _lanes(directory, rule), 'Stable #607 lane receipts')
    for d in days:
        opening = None
        # Pair zero anchors the original common opening even in a one-pair
        # partition. Other partitions need only its #571 inputs, no #607 replay.
        for k in dict.fromkeys((0, *range(lane, 8, parts))):
            require('pickup_r' not in vars(t.m) and 'guard_rho' not in vars(t.m),
                    'Resume with the original uninstalled model')
            previous = t.s
            try:
                key, root_state, sha, common = _source(t, source, d, k, schedule)
                if k == 0:
                    opening = common
                require(receipts._same(common, opening), 'Same measured opening across partitions')
                if k % parts != lane:
                    continue
                folder = directory/ARM/rule/f'lane{k%4}'/d/f'pair{k}'
                audit = folder/'audit.json'
                require(digest(audit) == signed[d, k], 'Exact original #607 attempt')
                row, tree = solver.replay(t, folder, ARM, key, sha, False)
                require(tree is not None and digest(audit) == signed[d, k], 'Intact #607 candidate')
                clock._accepted(row, key, sha)
                solver.screen.old.informed._layout(*tree)
                with market.model.installed(t, ARM):
                    expected = market.model.opening(t.m, root_state)
                np.testing.assert_allclose(tree[0][0][0], expected, rtol=0., atol=1.e-11)
                last = row['steps'][-1]
                require(receipts._hash(last['sha']), 'Accepted full-step tree digest')
                seal = dict(id=607, arm=ARM, rule=rule, day=d, pair=k, sign=key['sign'],
                            month=key['month'], layer=key['layer'], source=sha, audit=signed[d, k],
                            tree=last['sha'], step=last['label'], **seals[k % 4])
            finally:
                t.s = previous
            yield d, k, key['layer'], t, tree, seal
            del tree
    require(seals == _lanes(directory, rule), 'Unchanged #607 receipts throughout stream')
