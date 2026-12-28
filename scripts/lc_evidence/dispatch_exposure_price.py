"""#715. Compare the original and wider near-contract limits on the #710 price scale."""

from pathlib import Path

import numpy as np

from . import dispatch_settlement_release as settlement, dispatch_settlement_rows as rows
from .record import ROOT, require


REG = ROOT / 'references/lc_evidence_dispatch_exposure_market_20261228.json'
FILES = list(dict.fromkeys([*settlement.FILES, settlement.PUBLIC, REG, Path(__file__).resolve()]))
DAYS = tuple(settlement.seq.DAYS)
GROUPS = {'all': 22, 'build': 11, 'other': 11}
ARMS = ('D', 'candidate')
LOGS = ('logbasis', 'outlook', 'premium_log')
FRACTIONS = ('reversal', 'positive_cost', *(f'bound_{owner}' for owner in settlement.AGENTS))
MEANS = (*settlement.CONTROLS, *LOGS, 'growth', 'premium', 'spread', 'relative_sigma', *FRACTIONS,
         *(f'{kind}_{owner}' for owner in settlement.AGENTS for kind in ('risk', 'limit')),
         *(f'{part}_{term}_{k}' for part in ('within', 'between')
           for k in settlement.CONTROLS for term in LOGS))
SCORE = ('n', 'bias', 'mae', 'rmse', 'matches')


def extract(t, x, v, j):
    """Read the original eight-way addresses at the caller's installed volume cap."""
    return rows.extract(t, x, v, j)


def summary(data, truth):
    """Score log basis and conditional valuation on the same 22 dated targets.

    Each month's input combines all eight opening pairs. Use the same branch
    and month weights, observed build mask and price decomposition as #710.
    Zero basis supplies a market score; the models supply valuation accounts.
    """
    actual = rows.real(truth, (22, 4))
    build = actual[:, 2] > settlement.seq.EPS
    require(set(data) == set(ARMS) and int(build.sum()) == GROUPS['build'],
            'Both arms and the original eleven observed plant builds')
    windows = dict(all=np.arange(22), build=build, other=~build)
    obs = actual[:, 3]
    arrays = {}
    for arm in ARMS:
        require(len(data[arm]) == len(DAYS) == 22, 'Complete ordered dates in both arms')
        monthly = []
        for day, block in zip(DAYS, data[arm], strict=True):
            n = 512 if day == '2026-03' else 64
            require(set(block) == set(rows.ALL), 'All signed #710 branch fields')
            for key in rows.ALL:
                rows.real(block[key], (n,))
            require((block['variance'] >= 0.).all() and
                    all(np.isin(block[f'bound_{owner}'], (0, 1)).all() for owner in settlement.AGENTS),
                    'Nonnegative variance and branchwise bound indicators')
            monthly.append(settlement.decompose(block))
        arrays[arm] = {key: np.array([row[key] for row in monthly]) for key in monthly[0]}

    result = {}
    for arm, values in arrays.items():
        result[arm] = {}
        for name, indices in windows.items():
            panel = settlement.panel(values, obs, indices)
            movement = {key: values[key][indices] - arrays['D'][key][indices] for key in LOGS}
            panel['shift'] = {key: float(d.mean()) for key, d in movement.items()}
            panel['rms_shift'] = {key: float(np.sqrt(np.mean(d**2))) for key, d in movement.items()}
            result[arm][name] = panel
    result['zero'] = {name: settlement.metric(np.zeros_like(obs[indices]), obs[indices])
                      for name, indices in windows.items()}
    check(result)
    return result


def _score(value, n):
    require(set(value) == set(SCORE) and np.isfinite(list(value.values())).all()
            and type(value['n']) is int and type(value['matches']) is int
            and min(value['mae'], value['rmse']) >= 0., 'Finite error scores and integer direction counts')
    settlement.check_score(value, n)


def check(result):
    """Check the published-shaped aggregates without reading dated or private inputs."""
    require(set(result) == {*ARMS, 'zero'} and all(set(panel) == set(GROUPS) for panel in result.values()),
            'Both exposure rules and zero on all three common windows')
    same = settlement.same
    for name, n in GROUPS.items():
        _score(result['zero'][name], n)
        for arm in ARMS:
            panel = result[arm][name]
            require(set(panel) == {'means', 'score', 'shift', 'rms_shift'}, 'Complete #710 pricing aggregates')
            _score(panel['score'], n)
            v, z, rms = (panel[key] for key in ('means', 'shift', 'rms_shift'))
            require(set(v) == set(MEANS) and np.isfinite(list(v.values())).all() and v['relative_sigma'] >= 0.
                    and all(0. <= v[key] <= 1. for key in FRACTIONS), 'Finite pricing measures and bound rates')
            require(set(z) == set(rms) == set(LOGS) and np.isfinite([*z.values(), *rms.values()]).all(),
                    'Complete finite baseline shifts')
            same(v['spread'], v['growth'] - v['premium'])
            same(v['logbasis'], v['outlook'] - v['premium_log'])
            same(z['logbasis'], z['outlook'] - z['premium_log'])
            for owner in settlement.AGENTS:
                same(v['premium'], v[f'risk_{owner}'] + v[f'limit_{owner}'])
            for key in settlement.CONTROLS:
                for part in ('between', 'within'):
                    same(v[f'{part}_logbasis_{key}'],
                         v[f'{part}_outlook_{key}'] - v[f'{part}_premium_log_{key}'])
            for key in LOGS:
                same(z[key], v[key] - result['D'][name]['means'][key])
                require(rms[key] >= 0. and abs(z[key]) <= rms[key] + 1.e-10, 'Shift moments in original units')
            if arm == 'D':
                same(list(rms.values()), np.zeros(len(LOGS)))
    for arm in (*ARMS, 'zero'):
        a, b, c = (result[arm][name] for name in GROUPS)
        if arm != 'zero':
            a, b, c = (panel['score'] for panel in (a, b, c))
        require(a['matches'] == b['matches'] + c['matches'], 'Direction counts add across observed stock groups')
        for key in ('bias', 'mae'):
            same(a[key], .5*(b[key] + c[key]))
        same(a['rmse']**2, .5*(b['rmse']**2 + c['rmse']**2))
    for arm in ARMS:
        means = result[arm]['all']['means']
        partition = [result[arm][name]['means'] for name in ('build', 'other')]
        for key in means:
            if not key.startswith('between_'):
                same(means[key], .5*(partition[0][key] + partition[1][key]))
