"""#715. Frozen #704 market, plant balance and within-parent measures."""
from pathlib import Path

import numpy as np

from . import dispatch_booking_market as book
from .record import read, require


FILES = list(dict.fromkeys([*book.FILES, book.PUBLIC, Path(__file__).resolve()]))
ARMS = ('D', 'candidate')
market, out, same = book.market, book.out, book.same


def score(data, truth, obs):
    """Use D prior Q for level diagnostics and each arm's own Q for exit ratios.

    The observed net exit includes inventory loss. The market and exit scores
    both weight dates equally, including the longer history at the delayed date.
    """
    require(set(data) == set(ARMS) and all(len(data[a]) == 22 for a in ARMS),
            'Both complete 22-month grids')
    require(set(obs) == set(out.TYPES) and all(v.shape == (22, 3) and np.isfinite(v).all()
                                              for v in obs.values()), 'Both full survey panels')
    panels, diagnostics = {}, {}
    for arm in ARMS:
        for d, row in zip(data['D'], data[arm], strict=True):
            n = len(d['prev_q'])
            require(n in (64, 512) and all(row[k].shape == (n,) and np.isfinite(row[k]).all()
                    for k in (*market.rows.MARKET, *book.LEVELS, 'prev_q')), 'Aligned complete addresses')
        panels[arm] = market.scores.score(truth, market.samples(data[arm]))
        rise = truth[:, 2] > market.scores.EPS
        masks = dict(all=np.ones(22, bool), build=rise, other=~rise)
        moments = [book.moments(d, x) for d, x in zip(data['D'], data[arm], strict=True)]
        diagnostics[arm] = {k: book.average(moments, mask) for k, mask in masks.items()}
    return dict(market=panels, balance=out.physical(data, truth, obs), diagnostics=diagnostics)


def _market(row):
    direction, branch, cov = row['direction'], row['branch_joint_close'], row['covariance']
    require(len(direction) == len(row['rmse']) == 4 and np.isfinite(row['rmse']).all()
            and min(row['rmse']) >= 0.
            and 0 <= row['joint_close'] <= row['joint_sign'] <= min(direction) <= max(direction) <= 22
            and 0 <= row['build_hits'] <= min(11, row['max_builds'])
            and 0 <= row['calendar_max_builds'] <= row['max_builds'] <= 22
            and 0 <= row['calendar_all_build_dates'] <= row['calendar_at_least_11'] <= 1.
            and (row['calendar_at_least_11'] > 0.) == (row['calendar_max_builds'] >= 11)
            and 0 <= branch['support'] <= 22 and 0 <= branch['mass'] <= branch['support']/22+1.e-12
            and np.isfinite(list(cov.values())).all(), 'Four markets and joint calendar support')
    same(cov['independent'], cov['between']+21./22*cov['within'])


def _diagnostics(groups):
    require(set(groups) == set(out.GROUPS), 'All build and non-build diagnostics')
    for row in groups.values():
        v, s = row['means'], row['spread']
        require(set(row) == {'means', 'spread'} and set(v) == {*book.LEVELS, *market.rows.MARKET, 'change'}
                and set(s) == set(book.SPREAD) and min(s.values()) >= 0.
                and np.isfinite([*v.values(), *s.values()]).all(), 'Complete moments and nonnegative RMS')
        same(v['change'], v['physical']-v['prev_physical'])
        same(v['change'], v['q']-v['gate']-.01*v['prev_physical'])
        same(v['gate'], v['flex']+v['picked'])
        same(s['picked'], 0.)
        same(s['flex'], s['gate'])
    for kind, fields in groups['all'].items():
        for key, value in fields.items():
            same(value, .5*(groups['build'][kind][key]+groups['other'][kind][key]))


def _balance(groups, baseline):
    require(set(groups) == set(out.GROUPS), 'All original exit groups')
    counts = ('any_hit', 'above', 'below')
    for label, n in out.GROUPS.items():
        pair = groups[label]
        require(set(pair) == set(ARMS) and pair['D'] == baseline[label]['D'], 'Reproduce #704 D balance')
        v = pair['candidate']
        # A discrete support can straddle the interval without hitting it.
        # Its mean can be closer to the target than every branch.
        require(v['n'] == n and all(type(v[k]) is int and 0 <= v[k] <= n for k in counts)
                and sum(v[k] for k in counts) <= n and 0 <= v['mass'] <= v['any_hit']/n+1.e-12
                and v['nearest_mae']+1.e-12 >= .01*(n-v['any_hit'])/n and v['nearest_mae'] >= 0.
                and 0. <= v['mae'] <= v['rmse']+1.e-10 and abs(v['bias']) <= v['mae']+1.e-10,
                'Monthly net exit errors and support')
        delta = v['change']
        require(set(delta) == set(out.TERMS) and np.isfinite(list(delta.values())).all(),
                'Net exit decomposition')
        same(delta['total'], sum(delta[k] for k in out.TERMS[:-1]))
        same(delta['total'], v['bias']-pair['D']['bias'])
    a, b, c = (groups[k]['candidate'] for k in ('all', 'build', 'other'))
    for k in counts:
        require(a[k] == b[k]+c[k], 'Complete date counts')
    for k in ('bias', 'mae', 'mass', 'nearest_mae'):
        same(a[k], .5*(b[k]+c[k]))
    same(a['rmse']**2, .5*(b['rmse']**2+c['rmse']**2))
    for k in out.TERMS:
        same(a['change'][k], .5*(b['change'][k]+c['change'][k]))


def check(result):
    """Verify the public D reference and return the digest of the score alone."""
    original = read(book.PUBLIC)
    book.verify(original)
    for key in ('market', 'diagnostics'):
        require(set(result[key]) == set(ARMS) and result[key]['D'] == original[key]['D'],
                'Reproduce #704 D market and dispersion')
    _market(result['market']['candidate'])
    _diagnostics(result['diagnostics']['candidate'])
    require(set(result['balance']) == set(out.TYPES), 'Current and prior normalization')
    for kind in out.TYPES:
        _balance(result['balance'][kind], original['balance'][kind])
    return book.prior.hash_object({k: result[k] for k in ('market', 'balance', 'diagnostics')})
