"""#388 audit. Re-price active contracts and solve one primal LP per comparison."""
import argparse
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
import unittest
from tests.lc_live_highs import setUpModule
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import ConvexHull

from scripts.lc_evidence import live_delivery as m, live_curve_data as data
from scripts.lc_evidence.record import digest, mapped, read, require, rows


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1.e-9, atol=1.e-8)


def primal(w, z):
    """Original inequality formulation, no duals or facet construction for the joint shift."""
    n = len(z)
    h = len(w.T)
    # u = [size, free x and y intercepts, n*h generator coefficients].
    # lo_i <= intercept_x + w_x e_i <= hi_i; y_i = intercept_y + w_y e_i.
    total = 3+n*h
    left, top = np.zeros((2, n, total))
    left[:, 1], top[:, 2] = 1., 1.
    left[:, 3:] = np.kron(np.eye(n), w[0])
    top[:, 3:] = np.kron(np.eye(n), w[1])
    box = np.eye(total)[3:]
    both = np.vstack((box, -box))
    both[:, 0] = -1.
    c = np.zeros(total)
    c[0] = 1.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=r'Unrecognized options detected: .*threads.*',
                                category=OptimizeWarning)
        sol = linprog(c, np.vstack([left, -left, both]), np.r_[z[:, 1], -z[:, 0], np.zeros(len(both))],
                      top, z[:, 2], bounds=[(0., None)]+[(None, None)]*(total-1),
                      method='highs', options={'threads': 1, 'primal_feasibility_tolerance': 1.e-9,
                                                'dual_feasibility_tolerance': 1.e-9})
    require(sol.success, 'Primal shifted envelope')
    return sol.fun


def facets(w):
    signs = np.array(list(product([-1, 1], repeat=w.shape[1])))
    hull = ConvexHull(signs@w.T)
    return hull.equations[:, :2]/(-hull.equations[:, 2:])


def point_distance(a, z):
    # At fixed y, min_x max_j(a_j x + b_j y) is at an endpoint or a line intersection.
    choices = [z[:, 0], z[:, 1]]
    for u, v in combinations(a, 2):
        if abs(u[0]-v[0]) > 1.e-10:
            choices.append(np.clip(z[:, 2]*(v[1]-u[1])/(u[0]-v[0]), z[:, 0], z[:, 1]))
    value = np.stack(choices)[:, :, None]*a[:, 0]+z[:, 2:]*a[:, 1]
    return value.max(2).min(0)


def market(study):
    root = study/'真实校准_20261225'
    days, _, contracts, _ = data.src.market(root)
    original = read(data.wind.PRIMARY)['local_sha256']
    new = mapped(rows(root/'市场A/clocks.csv', original['clocks.csv']), 'day')
    wind = mapped(rows(root/'216时点C/same_date.csv', read(data.wind.OUT)['local_sha256']['same_date.csv']), 'day')
    old = study/'夜间推进_20261223/合约终值_D'
    sha = read(m.ct.OUT)['local_sha256']
    daily = mapped(rows(old/'delivery_days.csv', sha['delivery_days.csv']), 'date')
    ends = mapped(rows(old/'contracts.csv', sha['contracts.csv']), 'contract')
    monthly = mapped(rows(root/'市场B/monthly.csv', original['monthly.csv']), 'month')
    panel = defaultdict(list)
    for month in sorted(monthly):
        code, far = data.name(month, 1), data.name(month, 2)
        if code not in ends:
            continue
        d = [v for v in days if v[:7] == month][9]
        t = data.src.shift(month, 1)
        labels = [v for v in days if v[:7] == t]
        e = labels[9]
        require(ends[code]['start'] == d and ends[code]['expiry'] == e and
                ends[code]['delivery'] == labels[12], 'Dates')
        q = np.array([float(daily[v]['volume_bars']) for v in labels[:10]])
        amount = np.array([float(daily[v]['turnover_bars']) for v in labels[:10]])
        p = [float(daily[v]['spot']) for v in labels[:10]]
        r = [float(new[v]['spot']) for v in labels[:10]]
        use = dict(smm=r[-1], expiry=p[-1], wind=float(wind[e]['wind']),
                   vwap=amount.sum()/q.sum(), last=float(ends[code]['delivery_spot']),
                   weighted=np.average(p, weights=q), weighted361=np.average(r, weights=q))
        terminal = [*p, *r, *use.values()]
        for quote, k in [('close', 'c'), ('settle', 's')]:
            a, b, c = [np.log(float(contracts[name][date][k])/float(monthly[date[:7]]['cpi']))
                       for name, date in [(code, d), (far, d), (far, e)]]
            panel['id', quote].append((code, far))
            for key in [*use, 'interval']:
                targets = [min(terminal), max(terminal)] if key == 'interval' else [use[key]]*2
                log = np.log(np.asarray(targets)/float(monthly[t]['cpi']))
                panel[key, quote].append([log[0]-a, log[1]-a, c-b])
    require(all(len(x) == 16 for x in panel.values()), 'Full overlap')
    return panel


def local(study, policy, where):
    v = m.validate(read(where/'audit.json'))
    require(v == read(m.OUT), 'Same results')
    saved = {k: rows(where/k, h) for k, h in v['local_sha256'].items()}
    base = read(m.score.OUT)
    pairs = rows(study/'实据校核_20261225/分期重放A/pairs.csv', base['local_sha256']['pairs.csv'])
    earlier = {(int(r['ix']), r['spot'], r['quote']): r for r in pairs if r['n'] == '17'}
    observed = market(study)
    def group(d):
        return int(d['ix']), d['window'], d['quote'], d['target']
    links = defaultdict(list)
    for row in saved['links.csv']:
        links[group(row)].append(row)
    values = {group(row): row for row in saved['cases.csv']}
    require(len(links) == len(values) == len(saved['cases.csv']) == 2688, 'All links')
    masks, count = {}, 0
    for i, record in enumerate(base['cases']):
        path = policy/f's{i:02}.npz'
        require(record['artifact'] == digest(path), 'Independent policy')
        with np.load(path, allow_pickle=False) as z:
            w = z['M'][5:7]@z['W']
        normal = facets(w)
        half = np.abs(np.vstack([w, w[1]-w[0]])).sum(1)
        for (label, block), quote, name in product(
                [('overlap', slice(None)), ('extended148', slice(1, None)), ('short148', slice(1, 12))],
                ('close', 'settle'), ['smm', 'wind', 'expiry', 'weighted', 'weighted361', 'last',
                                      'vwap', 'interval']):
            key = i, label, quote, name
            group_rows, ref = links[key], values[key]
            x = np.asarray(observed[name, quote][block])
            require([(r['contract'], r['next_code']) for r in group_rows] == observed['id', quote][block],
                    'Maturities')
            close(x, [[float(r[k]) for k in ['low', 'high', 'repriced']] for r in group_rows])
            span = primal(w, x)
            d = point_distance(normal, x)
            close(d, [float(r['dilation']) for r in group_rows])
            good = d <= 1.+1.e-9
            require(good.astype(int).tolist() == [int(r['compatible']) for r in group_rows], 'Monthly pairs')
            if name == 'smm':
                masks[i, label, quote] = good
            prior = masks[i, label, quote]
            lo = np.column_stack([x[:, 0], x[:, 2], x[:, 2]-x[:, 1]])
            hi = np.column_stack([x[:, 1], x[:, 2], x[:, 2]-x[:, 0]])
            violation = (lo > half+1.e-10) | (hi < -half-1.e-10)
            lower = np.maximum(lo.max(0)-hi.min(0), 0.)/(2*half)
            numbers = [len(x), good.sum(), good.mean(), *violation.sum(0),
                       (~good & ~violation[:, :2].any(1)).sum(), d.max(), lower[1],
                       max(lower), span, (good & ~prior).sum(), (prior & ~good).sum()]
            fields = ['n', 'inside', 'rate', 'first', 'second', 'spread', 'only_joint', 'unshifted',
                      'second_floor', 'lower', 'shifted', 'rescued', 'lost']
            close(numbers, [float(ref[k]) for k in fields])
            if label == 'overlap' and name in ('smm', 'wind'):
                y = earlier[i, 'spot' if name == 'smm' else 'wind', quote]
                close([*violation.sum(0), (~good).sum(), span],
                      [float(y[k]) for k in ('spot_out', 'future_out', 'basis_out', 'joint', 'shift')])
            count += 1
        if i % 14 == 13:
            print('Verified independent primal LPs', count, flush=True)
    for name, r in v['statistics'].items():
        block = [values[(i, *name.split('/'))] for i in range(56)]
        for k, a in r.items():
            if isinstance(a, list):
                close(a, np.percentile([float(z[k]) for z in block], [0, 50, 100]))
    require(count == len(values) and len(saved['links.csv']) == v['links'], 'Rollup')


class DeliveryChecks(unittest.TestCase):
    def test_primal_interval(self):
        rng = np.random.default_rng(388)
        for _ in range(5):
            w = rng.normal(size=(2, 4))
            x = rng.normal(size=(10, 3))
            x[:, :2] = np.sort(x[:, :2], axis=1)
            r, _, distances = m.diagnose(m.hull(w), x)
            close(distances, point_distance(facets(w), x))
            close(r['shifted'], primal(w, x))
            x[:, 1] = x[:, 0]
            point, _, _ = m.diagnose(m.hull(w), x)
            close(point['shifted'], primal(w, x))
            self.assertGreaterEqual(point['shifted']+1.e-9, r['shifted'])

    def test_only_deferred_leg(self):
        w = np.array([[1., 1., .1], [1., .5, .1]])
        x = np.array([[-1.e3, 1.e3, -6.], [-1.e3, 1.e3, 2.]])
        z, good, _ = m.diagnose(m.hull(w), x)
        self.assertFalse(good.any())
        close([z['shifted'], z['second_floor']], [2.5, 2.5])

    def test_translation(self):
        w = np.array([[1., .02, 1.], [1., .1, 1.]])
        x = np.array([[1.2, 1.2, -1.], [-1., -1., 1.3]])
        z, good, _ = m.diagnose(m.hull(w), x)
        self.assertEqual(z['only_joint'], 2)
        self.assertFalse(good.any())
        shift = m.diagnose(m.hull(w), x+[20., 20., -8.])[0]
        close(z['shifted'], shift['shifted'])

    def test_public(self):
        v = m.validate(read(m.OUT))
        self.assertEqual((v['policies'], v['comparisons'], v['links']), (56, 2688, 37632))
        self.assertEqual((v['day_changes'], v['traded_changes'], v['last_day_no_trade']), (6, 5, 2))
        self.assertTrue(all(r['second_floor'][0] > 1. for r in v['statistics'].values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', type=Path, nargs=3, required=True)
    local(*parser.parse_args().local)
