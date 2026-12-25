"""#392. Rebuild daily boxes, revalue the three legs and check the LP dual by vertices."""
import argparse
from itertools import product
from pathlib import Path
import unittest
from tests.lc_live_highs import setUpModule

import numpy as np

from scripts.lc_evidence import live_intraday as src
from scripts.lc_evidence.record import check_hashes, digest, months, read, require, rows

SCENARIOS = ('close', 'settle', 'between', 'intersection', 'range')
MODES = ('fixed', 'free')
TOL = 1.e-8


class EnvelopeTests(unittest.TestCase):
    def test_shared_middle_cell(self):
        # The first link needs x=0, the second x=2. Only one x may be used.
        lo = np.zeros((3, 4))
        lo[2, 0] = 2.
        hi = lo.copy()
        hi[1, 1] = 2.
        G = np.zeros((2, 1))
        for j in range(2):
            r, _ = src.Envelope(G, False, 2).solve(lo[j:j+2], hi[j:j+2])
            self.assertAlmostEqual(r['value'], 0.)
        for free in (False, True):
            r, (q, _, _, _) = src.Envelope(G, free, 3).solve(lo, hi)
            self.assertAlmostEqual(r['value'], 1.)
            self.assertAlmostEqual(r['lower'], 1.)
            if not free:
                self.assertAlmostEqual(q[1, 1], 1.)

    def test_one_draw_for_both_spreads(self):
        # Observed shape (1,-1) is inside both marginal intervals, off the diagonal.
        G = np.ones((2, 1))
        price = np.array([[0., 0., 0., 0.], [0., 1., 0., 0.]])
        for q in (price, price+np.array([[3.], [-4.]])):
            for free in (False, True):
                r, _ = src.Envelope(G, free, 2).solve(q, q)
                self.assertAlmostEqual(r['value'], float(not free))

    def test_invalid_settlement_kept(self):
        boxes = src.bounds(*(np.array([v]) for v in [10., 13., 9., 11.]))
        for name, a in zip(SCENARIOS, [(10, 10), (13, 13), (10, 13), (10, 11), (9, 11)], strict=True):
            np.testing.assert_allclose(np.exp(boxes[name]).ravel(), a)
        with self.assertRaises(ValueError):
            src.bounds(*(np.array([v]) for v in [13., 10., 9., 11.]))

    def test_certificate(self):
        c = read(src.OUT)
        check_hashes(c, src.FILES)
        self.assertEqual(c['plan'], read(src.DOC))
        self.assertEqual(c['count'], 7380)
        self.assertLessEqual(max(c['maxima'].values()), TOL)
        self.assertLessEqual(max(c['errors'].values()), 1.e-9)
        self.assertEqual(c['flags']['7'], dict(quotes=3, links=2))
        self.assertEqual(sum(x['quotes'] for x in c['flags'].values()), 3)
        main = c['groups']['10']
        for mode in MODES:
            self.assertEqual(main['between_'+mode], main['intersection_'+mode])
            self.assertEqual(main['close_'+mode]['unique']['feasible'], 0)
            self.assertEqual(main['settle_'+mode]['unique']['feasible'], 0)
            self.assertEqual(main['intersection_'+mode]['unique']['n'], 208)
            self.assertEqual(main['intersection_'+mode]['supply']['feasible'], 0)
        for k, v in [('intersection_fixed', 0), ('intersection_free', 8),
                     ('range_fixed', 189), ('range_free', 208)]:
            self.assertEqual(main[k]['unique']['feasible'], v)


def physical_boxes(run, tape, cert):
    from tests.test_lc_emp_steel_timing import reconstruct
    prices, days = reconstruct(run)
    cells = {(int(r['rank']), r['date'], int(r['leg'])): r for r in tape}
    require(len(cells) == len(tape) == 1040, 'Daily quotation count')
    result = {}
    for rank in range(1, 11):
        quotes = {k: [] for k in SCENARIOS}
        bad = np.zeros((26, 4), dtype=bool)
        for t, m in enumerate(months('2024-05', '2026-06')):
            day = [d for d in days if d.startswith(m)][rank-1]
            for j in range(1, 5):
                code = 'LC'+str(np.datetime64(m, 'M')+j)[2:].replace('-', '')
                cell = cells[rank, day, j]
                require(cell['contract'] == code, 'Expiry')
                raw = prices[code][day]
                c, s, l, h, v, oi = (float(raw[k]) for k in 'cslhvp')
                require([c, s, l, h, v, oi] == [float(cell[k]) for k in
                        ('close', 'settle', 'low', 'high', 'volume', 'oi')] and
                        min(l, s, v, oi) > 0 and l <= c <= h, 'Quote and activity')
                bad[t, j-1] = not l <= s <= h
                require(bool(bad[t, j-1]) == int(cell['abnormal']), 'Settlement flag')
                inside = min(max(s, l), h)
                for k, pair in zip(SCENARIOS, [(c, c), (s, s), sorted([c, s]),
                                    sorted([c, inside]), (l, h)], strict=True):
                    quotes[k].append(pair)
        affected = sum(any(bad[t, 1:]) or any(bad[t+1, :3]) for t in range(25))
        require(cert['flags'][str(rank)] == dict(quotes=int(bad.sum()), links=affected), 'Bad link')
        for k, block in quotes.items():
            result[rank, k] = np.array(block).reshape(26, 4, 2).transpose(2, 0, 1)
    return result


def design(live, archive, label):
    from tests.test_lc_live_striptest import points
    policies, names = {}, {}
    for rec in archive['scenarios']:
        family, i = rec['family'], rec['index']
        if family == 'timing':
            f = live/('分期解'+label)/f's{i:02}.npz'
            names[i] = read(f.with_suffix('.json'))['trial']
        else:
            parts = 5 if label == 'A' else 4
            f = live/('双标尺'+label)/str(i % parts)/f'p{i:03}.npz'
        require(digest(f) == rec['policy'], 'Policy fingerprint')
        with np.load(f, allow_pickle=False) as z:
            policies[family, i] = z['W'], z['T'], z['G'][4], points(z)
    dupes = sorted(v[0] for v in names.values() if v[1] == 'original')
    require(len(dupes) == 8 and dupes == archive['same'], 'Overlaps')
    return policies, names


def witness(policy, box, w, row):
    W, T, spot, vertices = policy
    lo, hi = box
    q, u, b, p = w
    size = W.shape[1]
    value = float(row['value'])
    # A single path gives the upper bound. Reprice all legs from the spot rule.
    prices = np.exp(q)
    changes = np.log(prices[1:, :3]/prices[:-1, 1:])
    state = u[:, :size]@W.T
    for k in range(3):
        state = state@T.T
        changes[:, k] -= state@spot
    changes -= changes[:, :1].copy()
    changes[:, 1:] -= np.cumsum(b)
    residual = abs(np.diff(changes, axis=1)).max()
    primal = max(0., -value, (lo/prices-1.).max(), (prices/hi-1.).max(),
                 abs(u).max()-1., residual-value)
    require(not u[:, size:].any(), 'Extra innovations')
    # Dual lower bound: collapse weights onto each expiry and date BEFORE
    # taking the cheaper end. Price the innovation support by all sign vertices.
    returns = np.column_stack((-p[:, 0], p[:, 0]-p[:, 1], p[:, 1]))
    coeff = np.zeros((26, 4))
    coeff[:-1, 1:] -= returns
    coeff[1:, :3] += returns
    cost = (coeff*np.log(np.where(coeff >= 0., lo, hi))).sum()
    lower = cost-(p@vertices.T).max(axis=1).sum()
    dual = max(0., abs(p).sum()-1., abs(p.sum(0)).max() if row['offset'] == 'free' else abs(b).max())
    gap = max(abs(lower-value), abs(lower-float(row['lower'])))
    require(max(primal, dual, gap) <= TOL and np.isfinite([lower, value, residual]).all(),
            'Primal/dual discrepancy')
    return primal, dual, gap


def separate(policy, box):
    """Post-solve counterfactual. Adjacent links can now disagree on their common mark."""
    from scipy.spatial import ConvexHull
    W, T, spot, vertices = policy
    lo, hi = np.log(box)
    mid, half = (lo+hi)/2., (hi-lo)/2.
    y = np.diff(mid[1:, :3]-mid[:-1, 1:], axis=1)
    radii = half[1:, :3]+half[:-1, 1:]
    corners = np.array(list(product((-1., 1.), repeat=3)))
    for r, target in zip(radii, y, strict=True):
        # Each monthly Minkowski sum contains the model vertices plus eight
        # corners of the three single-contract return intervals.
        shifts = np.diff(corners*r, axis=1)
        cloud = (vertices[:, None, :]+shifts).reshape(-1, 2)
        planes = ConvexHull(cloud).equations
        excess = (planes[:, :2]@target+planes[:, 2])/abs(planes[:, :2]).sum(1)
        if max(excess.max(), (cloud.min(0)-target).max(), (target-cloud.max(0)).max()) > TOL:
            return False
    # If all targets look attainable, also demand primal solutions for each pair.
    G = np.diff([spot@np.linalg.matrix_power(T, k)@W for k in (1, 2, 3)], axis=0)
    solver = src.Envelope(G, False, 2)
    for t in range(25):
        rec, _ = solver.solve(lo[t:t+2], hi[t:t+2])
        require(rec['value'] <= TOL, 'Two-date feasibility')
    return True


def replay(run, live, label, out=None):
    out = out or live/('日内界'+label)
    cert = read(src.OUT)
    check_hashes(cert, src.FILES)
    require(read(out/'audit.json') == cert, 'Public aggregate')
    checks = cert['local_sha256']
    data = rows(out/'runs.csv', checks['runs.csv'])
    bounds = physical_boxes(run, rows(out/'quotes.csv', checks['quotes.csv']), cert)
    require(digest(out/'witness.npz') == checks['witness.npz'], 'Joint witness')
    with np.load(out/'witness.npz', allow_pickle=False) as f:
        w = tuple(f[k] for k in ('levels', 'innovations', 'shift', 'dual'))
    require(len(data) == 7380 and all(len(v) == len(data) and np.isfinite(v).all() for v in w),
            'Complete archived arrays')
    old = read(src.strip.OUT)
    policies, trials = design(live, old, label)
    prior = rows(live/('三合约'+label)/'panels.csv', old['local_sha256']['panels.csv'])
    ref = {(r['family'], int(r['index']), int(r['rank']), r['quote']): r for r in prior
           if r['months'] == '26'}
    expected = {(family, i, rank, mode, name)
                for family, i in policies for rank in range(1, 11)
                if family == 'timing' or i in (6, 16) or rank == 10
                for mode, name in product(MODES, SCENARIOS)}
    worst = np.zeros(3)
    months_end = months('2024-06', '2026-06')
    june, august = (months_end.index('2025-'+m) for m in ('06', '08'))
    restricted = {mode: [] for mode in MODES}
    unlinked = []
    values = {}
    anchors = []
    for j, row in enumerate(data):
        family, i, rank = row['family'], int(row['index']), int(row['rank'])
        mode, name = row['offset'], row['scenario']
        key = (family, i, rank, mode, name)
        expected.remove(key)
        errors = witness(policies[family, i], bounds[rank, name], tuple(v[j] for v in w), row)
        worst = np.maximum(worst, errors)
        if family == 'timing' and rank == 10 and name == 'intersection' and mode == 'fixed':
            if separate(policies[family, i], bounds[rank, name]):
                # Is the shared June 2025 quote alone sufficient to reproduce
                # the contradiction? Keep only the two neighbouring links.
                p = np.zeros_like(w[-1][j])
                p[june:june+2] = w[-1][j, june:june+2]
                witness(policies[family, i], bounds[rank, name],
                        (*(v[j] for v in w[:-1]), p), row)
                require(float(row['value']) > TOL, 'Shared quote must rule this trial out')
                unlinked.append(i)
        if family == 'supply' and rank == 10 and name == 'intersection':
            # Post-solve location check. Independently construct a sparse dual,
            # using one link in June, or the June minus August contrast when
            # two unrestricted time-constant shifts have to be eliminated.
            p = w[-1][j]
            q = np.zeros_like(p)
            if mode == 'free':
                q[june] = (p[june]-p[august])/2.
                q[august] = -q[june]
            else:
                q[june] = p[june]
            q /= max(abs(q).sum(), 1.)
            result = witness(policies[family, i], bounds[rank, name],
                             (*(v[j] for v in w[:-1]), q), row)
            restricted[mode].append(result[-1])
        values[key] = float(row['value'])
        if name in ('close', 'settle'):
            p = ref[family, i, rank, name]
            anchors.append(abs(float(p['add' if mode == 'free' else 'maximum'])-values[key]))
    require(not expected and len(anchors) == 2952 and max(anchors) <= 1.e-9, 'Endpoint replay')
    for (family, i, rank, mode, name), value in values.items():
        if family == 'timing' and trials[i][1] == 'original':
            q = values.get(('supply', trials[i][0], rank, mode, name))
            require(q is None or abs(q-value) <= 1.e-9, 'Repeated parent')
    for rank, group in cert['groups'].items():
        for key, cases in group.items():
            name, mode = key.split('_')
            for case, agg in cases.items():
                a = np.array([v for (f, i, r, m, k), v in values.items()
                              if r == int(rank) and m == mode and k == name and
                              (f == case or (case == 'unique' and (f == 'timing' or i not in old['same'])))])
                require(agg == dict(n=len(a), feasible=int((a <= TOL).sum()),
                                    minimum=a.min(), median=np.median(a), maximum=a.max()), 'Aggregate')
    feasible = [trials[i] for i in trials if values['timing', i, 10, 'free', 'intersection'] <= TOL]
    require(all(len(a) == 160 for a in restricted.values()), 'Sparse dual coverage')
    require(len(unlinked) == 9, 'Separate quote counterfactual')
    print(label, '1040 cells, 7380 joint optima, 2952 endpoint replays, largest primal/dual/gap',
          worst.tolist(), 'endpoint max error', max(anchors), 'timing cases', feasible,
          'sparse certificate max gap', {m: float(max(v)) for m, v in restricted.items()},
          'only with distinct prices on shared dates', sorted(unlinked))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', nargs=2, type=Path, metavar=('RUN', 'LIVE'))
    parser.add_argument('--label', choices=('A', 'B'), default='A')
    parser.add_argument('--out', type=Path)
    args, other = parser.parse_known_args()
    if args.local:
        replay(*args.local, args.label, args.out)
    else:
        unittest.main(argv=[__file__, *other])
