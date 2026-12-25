"""Independent #382 replay from #367 monthly ingredients and finite impulse convolution."""
import argparse
from datetime import date
import calendar
from math import log
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_news as n
from scripts.lc_evidence.record import read, require, rows


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1.e-9, rtol=1.e-10)


def signals(data, key):
    result = []
    for obs in data:
        def col(label):
            return float(obs[label])
        year, month = map(int, obs['month'].split('-'))
        if key == 'total_install':
            v = log(col('total'))-log(calendar.monthrange(year, month)[1])
        else:
            cols = ('lfpgwh', 'ncmgwh', 'blfp', 'bncm') if key == 'battery' else (
                'lfp', 'n'+key[-3:], 'plfp', 'p'+key[-3:])
            a, b, c, d = [log(col(k)) for k in cols]
            v = a-b+1.5*(c-d)
        result.append(v)
    return np.asarray(result)


def composition(calendar_dates):
    months = np.asarray([date.fromisoformat(t+'-01').month for t in calendar_dates])
    # Twelve seasonal intercepts in place of the intercept and 11 contrasts.
    x = np.column_stack([np.eye(12)[months-1], np.linspace(-1., 1., len(months))])
    z = x[1:]-0.8*x[:-1]
    q, r = np.linalg.qr(z[:-17], mode='reduced')
    proj = q@np.linalg.inv(r).T
    def result(y):
        pre = y[..., 1:-17]-.8*y[..., :-18]
        e = y-((pre@proj)@x.T)
        raw = {'level': e, 'growth': np.diff(e, axis=-1), 'filtered': e[..., 1:]-.8*e[..., :-1]}
        out = {}
        for k, a in raw.items():
            for t, b in [('pre', a[..., :-17]), ('review', a[..., -17:])]:
                out[k, t] = b-b.mean(axis=-1, keepdims=True)
        return out
    return result


def effects(w, periods):
    # Input dates run from -202 through sample end, including two presample signals.
    size = periods+202
    impulse = np.zeros(size)
    for j, coeff in enumerate(w):
        impulse[j:] += coeff*.8**np.arange(size-j)
    lag = np.arange(202, size)[None, :]-np.arange(size)[:, None]
    return np.where(lag >= 0, impulse[lag], 0.)


def summary(x):
    rms = np.linalg.norm(x, axis=-1)/np.sqrt(x.shape[-1])
    denominator = (x*x).sum(-1)
    ok = np.sqrt(denominator) > 1.e-10
    a = [rms]
    for i in [1, 2]:
        cross = (x[..., i:]*x[..., :-i]).sum(-1)
        a.append(np.where(ok, cross/np.where(ok, denominator, 1.), np.nan))
    return np.stack(a, axis=-1)


def replay(m, transform, seed, total):
    rng = np.random.default_rng(seed)
    tmp = {}
    for _ in range(total//2048):
        signs = 2.*rng.integers(0, 2, size=(2048, len(m)), dtype=np.int8)-1.
        for key, residual in transform(signs@m).items():
            tmp.setdefault(key, []).append(summary(residual))
    return {k: np.vstack(v) for k, v in tmp.items()}


def projection(fragment, key):
    tag, phase = key
    if phase == 'linked':
        return np.concatenate([fragment[tag, p][..., 1:] for p in ('pre', 'review')], axis=-1)
    return fragment[key][..., 1:]


def ranking(pilot, draws, observations, cells):
    valid = np.isfinite(pilot).all(1)
    good = np.isfinite(draws).all(1)
    fit = pilot[valid]
    mean = fit.mean(0)
    # Whiten with a triangular square root rather than multiplying by an inverse covariance.
    v = fit-mean
    lower = np.linalg.cholesky(v.T@v/len(fit))
    def scores(x):
        return np.sum(np.linalg.solve(lower, (x-mean).T)**2, axis=0)
    comparison = scores(draws[good])
    for key, obs in observations.items():
        cell = cells[key]
        score = float(scores(obs))
        close(cell['stat'], score)
        expected = int(sum(comparison >= score-1.e-9)+sum(~good))
        require(cell['tail'] == expected and cell['undefined'] == int(sum(~good)) and
                cell['pilot_undefined'] == int(sum(~valid)), 'Simulation tail ranks')


def local(archive, out):
    data = rows(archive/'months.csv', read(n.src.OUT)['local_sha256']['months.csv'])
    record = n.verify(read(out/'audit.json'))
    rows(out/'diagnostics.csv', record['local_sha256']['diagnostics.csv'])
    if n.OUT.exists():
        require(record == read(n.OUT), 'Published identity')
    count = 0
    for size, names in [(69, ['material_622', 'material_523', 'total_install']), (42, ['battery'])]:
        sample = data[-size:]
        transform = composition([r['month'] for r in sample])
        obs = {k: {key: summary(a) for key, a in transform(signals(sample, k)).items()} for k in names}
        for w in ('original', 'front', 'half', 'ends'):
            impulse = effects(n.kernel(w), size)
            operators = transform(impulse)
            pilot = replay(impulse, transform, 202612253821, 8192)
            draws = replay(impulse, transform, 202612253822, 65536)
            for tag in ('filtered', 'growth', 'level'):
                for phase in ('pre', 'review', 'linked'):
                    key = tag, phase
                    cells = {k: record['results'][k]['schedules'][w][tag][phase] for k in names}
                    targets = {k: projection(z, key) for k, z in obs.items()}
                    ranking(projection(pilot, key), projection(draws, key), targets, cells)
                    count += len(cells)
                    if phase == 'linked':
                        continue
                    a = operators[key]
                    expected = [float((a[:, j:]*a[:, :a.shape[1]-j]).sum()/a.shape[1]) for j in range(3)]
                    valid = draws[key][np.isfinite(draws[key]).all(1)]
                    bands = np.percentile(valid[:, 1:], [2.5, 50, 97.5], axis=0).T
                    for name, cell in cells.items():
                        sigma = record['results'][name]['fixed']
                        close(cell['unit_expected']['cov'], expected)
                        close(cell['observed'], obs[name][key])
                        close(cell['shape_bands'], bands)
                        close(cell['scale_band'], np.percentile(draws[key][:, 0]*sigma, [2.5, 50, 97.5]))
                        if tag == 'filtered' and phase == 'pre':
                            s = obs[name][key][0]/np.sqrt(expected[0])
                            close(record['results'][name]['schedules'][w]['pre_implied'], s)
            print('Independent convolution:', size, w, count, flush=True)
    require(count == 144, 'All joint shape checks')


class NewsChecks(unittest.TestCase):
    def test_stationary_and_shift(self):
        for key in n.WEIGHTS:
            _, cov = n.theory(key, 26)
            h = effects(n.kernel(key), 26)
            close(h.T@h, cov)
        for j, k in n.ALIASES.items():
            self.assertEqual(n.theory(j, 26)[0], n.theory(k, 26)[0])

    def test_review_cannot_set_pre(self):
        for dates in (n.src.PRE, n.src.CELL):
            op, _ = n.calendar(dates)
            for table in op.values():
                close(table['pre'][:, -17:], 0.)
                close(table['review'].sum(0), 0.)
            self.assertGreater(np.max(np.abs(op['growth']['review'][:, -18])), .1)
            self.assertGreater(np.max(np.abs(op['filtered']['review'][:, -18])), .1)

    def test_zero_and_holm(self):
        v = np.array([[1., 0.], [-1., 0.], [0., -1.], [0., 1.]])
        z = n.joint(v, np.vstack([v, [np.nan]*2]), {'x': np.array([8., 7.])})['x']
        self.assertEqual((z['undefined'], z['tail'], z['rank']), (1, 1, 2/6))
        self.assertEqual(n.holm(dict(a=.01, b=.04, c=.05)), dict(a=.03, b=.08, c=.08))

    def test_certificate(self):
        z = n.verify(read(n.OUT))
        self.assertTrue(z['parent_reproduced'])
        for k in n.NAMES:
            close(n.scales('front')[k], n.filtered()[k])
            close(n.scales()[k], z['results'][k]['fixed'])
            close(n.scales('late_half')[k], n.scales('half')[k])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', nargs=2, type=Path, required=True)
    local(*parser.parse_args().local)
