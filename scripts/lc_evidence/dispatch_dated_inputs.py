"""#699. Add a calendar ratio to signed #607 trees without altering the #571 key."""
from calendar import monthrange
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import dispatch_defer_inputs as source
from .record import require


FILES = [*source.FILES, Path(__file__).resolve()]
RULE, ARM = source.RULE, source.ARM
DAYS = tuple(source.market.DATES)
solver, receipts = source.solver, source.receipts


def _ratio(day):
    """The immediately preceding natural month, even across a missing target."""
    target = date.fromisoformat(day+'-01')
    prior = target-timedelta(days=1)
    return monthrange(target.year, target.month)[1]/prior.day


def _key(base, day, k, j, seal):
    month, horizon = source.market.market.opening(day)
    require(type(j) is int and j == horizon-1 and j in (1, 2)
            and seal['id'] == 607 and seal['rule'] == RULE and seal['arm'] == ARM
            and (seal['day'], seal['pair'], seal['sign'], seal['month'], seal['layer'])
            == (day, k, 2*k+1, month, j), 'Same opening, sign, and target clock')
    # dispatch_solve605.prepare identifies the upstream receipt by this digest.
    # The authenticated #571 audit already contains the complete original key.
    folder = solver.lag.prev.path(Path(base)/'前期载荷571', 1, 'near', k % solver.lag.LANES)
    audit, sha = receipts._receipt(folder/day/f'pair{k}'/'audit.json')
    require(receipts._hash(sha) and sha == seal['source'] and audit['passed'] is True,
            'Authenticated #571 metadata belonging to this #607 tree')
    key = audit['key']
    require((key['id'], key['ix'], key['mode']) == (571, 1, 'near')
            and receipts._same([key[name] for name in ('day', 'sign', 'month', 'layer')],
                               [day, 2*k+1, month, j]), 'Original four-step verification key')
    return key


def _check(t, X, V, key):
    # The opening x17 comes from the signed announcement. At the target,
    # x17 must come from this tree's own preceding decision instead.
    root = solver.screen.old.root(t, key['cover'], key['sign'], key['ratio'], key['delta'])
    with source.market.model.installed(t, ARM):
        expected = source.market.model.opening(t.m, root)
        np.testing.assert_allclose(X[0][0], expected, rtol=0., atol=1.e-11)
        np.testing.assert_allclose(X[0][0, 17], key['ratio']*t.m.c0.q, rtol=0., atol=1.e-11)
        for i in range(key['layer']):
            z = t.allocation(X[i], V[i])
            for column, name in ((4, 'q'), (17, 'planned')):
                np.testing.assert_allclose(X[i+1][:, column], np.repeat(z[name], 8),
                                           rtol=0., atol=1.e-11)


def stream(base, root, edition, lane, parts):
    """Yield the #659 tuple followed by day-count ratio and unmodified #571 key.

    The model is uninstalled on yield. The final two items are distinct:
    the day-count ratio never replaces key['ratio'] or any inherited state.
    """
    require(edition in ('A', 'B') and type(parts) is int and parts in (1, 2, 4, 8)
            and type(lane) is int and lane in range(parts) and len(DAYS) == 22,
            'Original #607 cohort, edition and partition')
    seq = source.generate(base, root, RULE, edition, lane, parts)
    for day in DAYS:
        ratio = _ratio(day)
        for k in range(lane, 8, parts):
            item = next(seq, None)
            require(item is not None and item[:2] == (day, k), 'Complete chronological #607 lane')
            _, _, j, t, tree, seal = item
            key = _key(base, day, k, j, seal)
            _check(t, *tree, key)
            yield day, k, j, t, tree, seal, ratio, key
    require(next(seq, None) is None, 'No additional addresses in this partition')
