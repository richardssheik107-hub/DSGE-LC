"""#395. Reconstruct stocks from successor states, then test weights and bounds independently."""
import argparse
from itertools import product
from pathlib import Path
import unittest

import numpy as np
from scipy.optimize import lsq_linear, nnls
from scipy.special import softmax

from scripts.lc_evidence import live_ownership as src
from scripts.lc_evidence.record import check_hashes, digest, months, read, require, rows


def rms(x):
    return float(np.linalg.norm(x)/np.sqrt(x.size))


def fits(X, y):
    """Independent BVLS, NNLS and scalar fitting; retain zero observations."""
    a, b = X.T
    den = b@b
    p = (y-a)@b/den if den else 0.
    box = lsq_linear(X, y, bounds=(0., 1.), method='bvls', tol=1.e-14)
    require(box.success, 'Independent box solution')
    cone = nnls(X, y)[0]
    trials = dict(gross=a+b, producer=a+.5*b, free=a, protected=b,
                  all_own=a+np.clip(p, .5, 1.)*b, all_free=a+np.clip(p, 0., 1.)*b,
                  box=X@box.x, cone=X@cone)
    return {k: rms(y-v) for k, v in trials.items()}


def directions(X, y):
    # Score the two axes and one point in each nonempty interval of b/a ratios.
    u, v = (X*y[:, None]).T
    switches = sorted(set(-u[u*v < 0]/v[u*v < 0]))
    nodes = [0., *switches, max(switches+[0.])+1.]
    probes = np.r_[0., (np.array(nodes[1:])+nodes[:-1])/2.]
    maximum = max(int((v > 0).sum()), int((u[:, None]+v[:, None]*probes > 0).sum(0).max()))
    return maximum, int(((u <= 0.) & (v <= 0.)).sum())


class OwnershipTests(unittest.TestCase):
    def test_box_cone_and_identification(self):
        rng = np.random.default_rng(395)
        for _ in range(8):
            X, y = rng.normal(size=(14, 2)), rng.normal(size=14)
            X[0, 0] = 0.
            for design in [X, np.column_stack([X[:, 1], X[:, 1]]), X*[1., 0.]]:
                alternative = fits(design, y)
                r = src.compare(design, y, .5, True)
                for k, item in r['fit'].items():
                    self.assertAlmostEqual(item['rmse'], alternative[k])
                self.assertEqual(src.ceiling(design, y)[0], directions(design, y)[0])
            self.assertTrue(np.allclose(X@np.array([1., .5]), X[:, 0]+.5*X[:, 1]))

    def test_zero_corner_and_negative_increment(self):
        X = np.array([[-1., .5], [1., -.5], [0., 0.], [-1., -1.]])
        y = np.ones(4)
        result = src.compare(X, y, .5, True)
        self.assertEqual(result['max_direction'], 1)
        self.assertEqual(result['impossible'], 2)
        self.assertEqual(result['fit']['cone']['rmse'], 1.)
        self.assertAlmostEqual(result['flexible'], .75)

    def test_fractions_cannot_create_stock(self):
        X = np.array([[1., 1.], [2., 3.], [0., 5.]])
        y = X@np.array([4., 6.])
        x = src.compare(X, y, .5, True)
        self.assertAlmostEqual(x['fit']['cone']['rmse'], 0.)
        self.assertEqual(x['outside'], 3)
        self.assertAlmostEqual(x['fit']['box']['rmse'], x['fit']['gross']['rmse'])

    def test_portable(self):
        c = read(src.OUT)
        check_hashes(c, src.FILES)
        self.assertEqual(c['plan'], read(src.PLAN))
        self.assertEqual(c['tau'], .5)
        self.assertEqual((len(c['cases']), c['sensitivity']['conditional']['n']), (12, 288))
        self.assertLess(c['replay'], 1.e-10)
        for t in c['cases']:
            stock = t['tree']
            self.assertEqual(sum(stock['demand_cost'].values()), stock['stages']['4']['zero'])
            for a in stock['stages'].values():
                self.assertEqual(a['zero'], a['strict'])
                self.assertLess(max(a['ledger'], a['dual'], a['inherited']), 1.e-8)
            self.assertLess(t['support']['maximum'], .2)
            self.assertGreaterEqual(min(t['support']['shortfall_lower']), .18)
            self.assertEqual(t['joint']['pair'], [1., 1.])
            for k in ('lag', 'now', 'fixed', 'all_lag', 'cover_change'):
                d = t['checks'][k]['fit']['cone']
                self.assertEqual((d['a'], d['b']), (0., 0.))
            self.assertLessEqual(t['checks']['lag']['max_direction'], 8)


def inherited(file, m):
    """Infer all three ending stocks using only future states, no date-5 decision."""
    levels = []
    for j in (4, 5):
        x = file['x'+str(j)].reshape(8**(j-1), 8, -1)
        cells = x[:, :, [4, 18, 19]]
        require(np.ptp(cells, axis=1).max() < 1.e-12, 'Twins inherited identical goods')
        q, free, next_due = cells[:, 0].T
        prebuilt = next_due*(m.e/m.p.inventory_survival)
        y = np.column_stack((q, free, prebuilt*(1.-m.tau), prebuilt*m.tau))
        levels.append(y)
    one, two = levels
    one = np.repeat(one, 8, axis=0)
    first, last = [np.c_[a[:, 1], a[:, 2]+a[:, 3]] for a in (one, two)]
    diff = last-first
    lag, now = one[:, :1], two[:, :1]
    basis = np.stack((diff/lag, diff/now, diff/m.c0.q, last/now,
                      last/now-first/lag), axis=1)
    ratios = np.log(last.sum(1)/first.sum(1))
    return basis, ratios, one, two


def independent_weights(trial, demand, cost, scales, k, width, role):
    signals = np.array(list(product((-1., 1.), repeat=12))).reshape(4096, 4, 3)
    profile = {'original': (.25, .5, .25), 'half': (.5, .5, 0.), 'front': (1., 0., 0.)}
    w = profile[trial['profile']]
    x = signals[:, :, 0]*trial['scale'][0]
    shape = w[0]*x
    shape[:, 1:] += w[1]*x[:, :-1]
    shape[:, 2:] += w[2]*x[:, :-2]
    material = signals[:, :, 1]*trial['scale'][1]
    normal = np.zeros((14, 4096))
    for i in range(4):
        if i >= 4-k and role in ('demand', 'both'):
            normal += ((demand[i:i+14, None]-shape[:, i])/scales[0])**2
        if role in ('cost', 'both'):
            normal += ((cost[i:i+14, None]-material[:, i])/scales[1])**2
    return softmax(-normal/(2*width**2), axis=1)


def truth(live, label):
    path = live/('覆盖'+label)/'coverage.csv'
    c = rows(path, read(src.cover.OUT)['local_sha256']['coverage.csv'])
    require([r['month'] for r in c] == months('2023-06', '2025-09'), 'Historical labels')
    smelter, q, total = [np.array([float(r[k]) for r in c])
                         for k in ('smelter_t', 'primary_t', 'total_t')]
    prior = np.sort(q[:11])[5]
    actual = []
    for t in range(14, 28):
        h = smelter[t]-smelter[t-1]
        u = smelter[t]/q[t]
        actual.append([h/q[t-1], h/q[t], h/prior, u, u-smelter[t-1]/q[t-1],
                       h/total[t-1], smelter[t]/total[t]])
    return np.array(actual), np.diff(np.log(smelter))[13:]


def local(study, label, dest=None):
    live = study/'实据校核_20261225'
    dest = dest or live/('归属'+label+'2')
    cert = read(src.OUT)
    check_hashes(cert, src.FILES)
    require(read(dest/'audit.json') == cert, 'Aggregate')
    parts = cert['local_sha256']
    dates, results = (rows(dest/k, parts[k]) for k in ('months.csv', 'bounds.csv'))
    prior = read(src.old.OUT)
    require(parts['original.csv'] == digest(dest/'original.csv') == prior['local_sha256']['paths.csv'],
            'Unchanged #391 gross and price results')
    require(len(dates)==168 and len(results)==1152, 'All replays')
    targets, actual = truth(live, label)
    panel = src.old.data.panel(study)
    def series(name):
        return np.array([p[name] for p in panel])
    cost = series('composite')
    sigma = read(src.old.tree.sc.cost.OUT)['settings']['composite']['sigma']
    scales = src.old.news.filtered()
    m = src.emp_supply.Local(0).core
    old_zero = read(src.zero.OUT)
    worst = 0.
    for trial, rec in zip(prior['trials'], cert['cases'], strict=True):
        key = tuple(rec[k] for k in ['profile', 'mode', 'term'])
        schedule, market, terminal = key
        def matches(r):
            return (r['profile'], r['mode'], r['term']) == key
        if schedule == 'original':
            folder = (live/f'库存底线A/c006/{terminal}/d5/direct' if market == 'free' else
                      live/f'限仓树A/c006/near/{terminal}/d5')
        else:
            case = 's01' if schedule == 'front' else 's03'
            folder = live/'时序树A'/case/market/terminal/'d5'
        f = folder/'solution.npz'
        require(digest(f) == rec['solution'] == trial['solution'], 'History archive')
        with np.load(f, allow_pickle=False) as file:
            basis, logs, one, two = inherited(file, m)
        empty = abs(two[:, 1]) <= 1.e-8
        require(int(empty.sum()) == trial['zeros'] and
                (abs(one[::8, 1]) <= 1.e-8).sum() == rec['tree']['stages']['3']['zero'], 'Corners')
        np.testing.assert_allclose(two[:, 2], two[:, 3], rtol=0., atol=1.e-12)
        if schedule == 'original' and market == 'free':
            name = terminal+'5.csv'
            stored = rows(live/'库存分解A'/name, old_zero['local_sha256'][name])
            for j, k in enumerate(('free', 'pledged', 'client'), 1):
                np.testing.assert_allclose(two[:, j]/two[:, 0], [float(r[k]) for r in stored],
                                           rtol=0., atol=1.e-11)
        upper = basis[:, 3].sum(1).max()
        require(abs(upper-rec['support']['maximum']) < 1.e-10 and upper < targets[:, 6].min(), 'Support')
        low, high = rec['support']['change']
        projection = basis[:, 0]@np.array(list(product((0., 1.), repeat=2))).T
        np.testing.assert_allclose([low, high], [projection.min(), projection.max()], atol=1.e-12, rtol=0.)
        require(int(((targets[:, 0] < low) | (targets[:, 0] > high)).sum()) == rec['support']['outside'],
                'All-history bounds')
        calendar = list(filter(matches, dates))
        scores = list(filter(matches, results))
        require(len(scores)==96 and [r['month'] for r in calendar]==src.END, 'Sensitivity design')
        for r in scores:
            name, role = r['proxy'], r['role']
            k, width = int(r['memory']), float(r['width'])
            weights = independent_weights(trial, series(name), cost, (scales[name], sigma), k, width, role)
            X = weights@basis[:, 0]
            y = targets[:, 0]
            alt = fits(X, y)
            delta = max(abs(float(r[key])-e/rms(y)) for key, e in alt.items())
            worst = max(worst, delta, abs(float(r['mass'])-(weights@empty).mean()),
                        abs(float(r['prior_log_rmse'])-rms(weights@logs-actual)))
            if (name, k, width, role) != ('material_622', 2, 1., 'both'):
                continue
            require(np.all(X.T@y < 0.), 'Strict obstruction over the cone')
            require(directions(X, y) == (int(r['max_direction']), int(r['impossible'])), 'Signs')
            for j, (metric, pos) in enumerate(zip(src.KEYS, (0, 1, 2, 3, 4, 0, 3), strict=True)):
                design = weights@basis[:, pos]
                levels = np.column_stack((targets[:, j], design))
                expected = np.array([[float(z[metric+s]) for s in ('_U', '_I', '_H')] for z in calendar])
                worst = max(worst, abs(expected-levels).max())
                result = rec['checks'][metric]['fit']
                for mode, value in fits(design, targets[:, j]).items():
                    worst = max(worst, abs(result[mode]['rmse']-value))
            gross = weights@basis[:, 0].sum(1)
            partial = weights@(basis[:, 0].sum(1)*empty)
            worst = max(worst, abs(partial-[float(z['corner_contribution']) for z in calendar]).max(),
                        abs(gross-partial-[float(z['interior_contribution']) for z in calendar]).max())
            pair = np.vstack((X, weights@basis[:, 3]))
            joint = lsq_linear(pair, np.r_[y, targets[:, 3]], bounds=(0., 1.), method='bvls')
            np.testing.assert_allclose(joint.x, rec['joint']['pair'], atol=1.e-10, rtol=0.)
    require(worst < 1.e-9, 'Replay discrepancy')
    print(label, '12 trees, 49152 paths, 1152 weight designs, max discrepancy', worst)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--local', type=Path)
    p.add_argument('--label', choices=('A', 'B'), default='A')
    p.add_argument('--dest', type=Path)
    args, remain = p.parse_known_args()
    if args.local:
        local(args.local, args.label, args.dest)
    else:
        unittest.main(argv=[__file__, *remain])
