"""#695. Read the fixed #571 proposals and remeasure their signed parent nodes."""

from pathlib import Path

import numpy as np

from . import delivery_lag as lag, delivery_lag_report as release
from .delivery_memory_score import date_values, market, tangent
from .record import digest, require


FILES = list(dict.fromkeys([*release.FILES, Path(__file__).resolve()]))
DAYS = tuple(lag.DAYS)
IX, MODE = 1, 'near'


def load(base, root, edition):
    """Return ordered #571 terms and private mean log(plan/output), log(future/spot).

    The shared caller's root is reserved for newer experiments. This reader uses
    only the signed #557/#571 inputs and trees under base and its study.
    """
    require(edition in ('A', 'B'), 'One signed archive edition')
    base = Path(base).resolve()
    t, source, stamp, _, terms = lag.prepare(base, IX, MODE, edition)
    origin = base/'前期载荷571'
    sealed, _ = release.attest(origin, IX, MODE, stamp)
    require(len(DAYS) == 22 and set(terms) == set(DAYS) and
            set(sealed) == {(d, k) for d in DAYS for k in range(8)} and
            all(item['passed'] for item in sealed.values()), 'Complete #571 cohort')
    require((t.ix, t.mode) == (IX, MODE) and np.array_equal(t.prob, np.full(8, 1/8)) and
            np.array_equal(t.m.prob, np.full(16, 1/16)), 'Original equal-weight i1_near rule')

    panel = market.observation_data(market.seq.market.panel(base.parent, edition))
    require(tuple(panel) == DAYS, 'Same signed market calendar')
    solved = np.empty((len(DAYS), 2))
    for i, d in enumerate(DAYS):
        item = terms[d]
        requested = np.array([panel[d]['g'], panel[d]['prev']])
        tangent.close(item['request'], requested, tangent.STATE, 'Same observed plan and basis')
        tangent.close(item['gap'], requested-np.asarray(item['unchanged']), tangent.STATE,
                      'Original gap to the #557 baseline')
        delta = item['response']['nearest']['control']
        month, target = market.opening(d)
        j = target-1
        original, shifted = [], []
        for k in range(8):
            key, x, v = source(d, k)
            require(key['id'] == 571 and (key['day'], key['month'], key['layer'], key['sign']) ==
                    (d, month, j, 2*k+1), 'Original #571 target layer and opening pair')
            tangent.close(key['delta'], delta, tangent.STATE, 'Same #571 proposal for all eight pairs')
            pair = lag.prev.path(origin, IX, MODE, k % lag.LANES)/d/f'pair{k}'
            require(digest(pair/'audit.json') == sealed[d, k]['receipt'], 'Certified #571 pair')
            row, tree = lag.prev.load(t, pair, key)
            require(row['passed'] and tree is not None, 'Full accepted #571 solution')
            X, V = tree
            lag.prev.identity(t, x[0][0], X[0][0], delta)
            original.append(tangent.observed(t.allocation(x[j-1], v[j-1])))
            shifted.append(date_values(t, X, V, j)[1])

        expected = (8**j, 2)
        old, new = np.concatenate(original, axis=0), np.concatenate(shifted, axis=0)
        require(old.shape == new.shape == expected, 'Complete equal-weight parent population')
        tangent.close(old.mean(axis=0), item['unchanged'], tangent.STATE, 'Original #557 parent means')
        solved[i] = new.mean(axis=0)
    return {d: terms[d] for d in DAYS}, solved
