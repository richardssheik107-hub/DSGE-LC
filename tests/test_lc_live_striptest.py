"""Section 389. Derive the two returns from contract tapes and solve the geometry by elimination.

This replay uses all sign vertices, not generator normals or a linear program.
Two or three extreme half-plane normals suffice to eliminate the unknown
translation of a two-dimensional hull. This allows one common offset only.
"""
import argparse
from itertools import combinations, product
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial import ConvexHull

from scripts.lc_evidence import live_striptest as src
from scripts.lc_evidence.record import digest, months, read, require, rows


def cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def geometry(points):
    """Hull facets, with both axes for distance after adding an L-infinity box."""
    rank = np.linalg.matrix_rank(points)
    if rank == 2:
        polygon = points[ConvexHull(points).vertices]
        edge = np.roll(polygon, -1, axis=0)-polygon
    else:
        require(rank == 1, 'Zero generator')
        edge = points[[np.argmax(np.linalg.norm(points, axis=1))]]
    basis = [np.array([1., 0.]), np.array([0., 1.])]
    for v in edge:
        normal = np.array([-v[1], v[0]])/abs(v).sum()
        if not any(abs(cross(normal, z)) < 2.e-12 for z in basis):
            basis.append(normal)
    n = np.asarray(basis)
    normals = np.vstack([n, -n])
    support = (normals @ points.T).max(1)
    # If N*u >= b for the unknown common offset u, then r*b <= 0 for
    # every r>=0 with r*N=0. Extreme rays have at most three coefficients.
    # Opposite pairs are immediate. For each genuine triangle the three
    # signed sub-areas give the required positive null vector.
    size = len(n)
    pairs = .5*np.tile(np.eye(size), (1, 2))
    ids = np.array(list(combinations(range(2*size), 3)))
    a, b, c = normals[ids].transpose(1, 0, 2)
    weights = np.column_stack([cross(b, c), cross(c, a), cross(a, b)])
    inside = (weights.min(1) > 1.e-13) | (weights.max(1) < -1.e-13)
    w = abs(weights[inside])
    rays = np.zeros((len(w), len(normals)))
    rays[np.arange(len(w))[:, None], ids[inside]] = w/w.sum(1)[:, None]
    rays = np.vstack([pairs, rays])
    require(abs(rays@normals).max() < 1.e-12 and
            abs(rays.sum(1)-1.).max() < 1.e-12, 'Positive elimination')
    return rank, normals, support, rays, points


def independent(design, panel):
    rank, normals, width, rays, points = design
    y, alternate, pre = panel
    projection = y @ normals.T
    margins = projection-width
    err = np.clip(margins.max(1), 0., None)
    difference = (margins-projection[pre].mean(0)).max(1)
    observed = abs(alternate).max(1)
    signed = np.min(np.max(abs(y[:, None]-points), axis=2), axis=1)
    rhs = rays @ projection.max(0)
    allowed = rays @ width
    add = max(0., float(np.max(rhs-allowed)))
    scale = float(np.max(rhs/allowed)) if rank == 2 else None
    return dict(n=len(y), outside=int((err > 1.e-10).sum()), held=int((~pre).sum()),
                early=int((difference[pre] > 1.e-10).sum()), late=int((difference[~pre] > 1.e-10).sum()),
                maximum=float(err.max()), median=float(np.median(err)), add=add, dilation=scale,
                alternative=float(np.median(observed)), larger=int((err > observed+1.e-10).sum()),
                signed=float(np.median(signed)), matches=int((signed < 1.e-10).sum()))


def compare(observed, target):
    for key, value in target.items():
        if isinstance(value, int):
            require(int(observed[key]) == value, 'Count '+key)
        elif value is None:
            require(observed[key] in ('', None), 'Missing scale')
        else:
            diff = abs(float(observed[key])-value)
            tol = (1.e-8*max(1., value) if key == 'dilation' else 1.e-10)
            require(diff <= tol, 'Mismatch in '+key+' '+str(diff))


def joint_returns(earlier, later):
    """Three price relatives and the two changes in adjacent expiry ratios."""
    earlier, later = np.asarray(earlier), np.asarray(later)
    require(earlier.shape == later.shape == (3,) and min(earlier.min(), later.min()) > 0,
            'Three positive prices at each date')
    return (np.log(later/earlier),
            np.log((later[1:]*earlier[:-1])/(earlier[1:]*later[:-1])))


class StripChecks(unittest.TestCase):
    def test_same_level_and_expiry(self):
        first, last = np.array([4., 8., 2.]), np.array([4., 16., 6.])
        changes, slopes = joint_returns(first, last)
        np.testing.assert_allclose(changes, np.log([1., 2., 3.]))
        np.testing.assert_allclose(slopes, np.log([2., 1.5]))
        np.testing.assert_allclose(joint_returns(2*first, 7*last)[1], slopes)
        with self.assertRaises(ValueError):
            joint_returns(first, [4., 0., 6.])

    def test_constant_offsets_and_scale(self):
        G = np.eye(2)
        signs = np.asarray(list(product((-1., 1.), repeat=2)))
        samples = np.array([[11., -3.], [5., -2.], [7., -6.], [6., -4.]])
        panel = samples, np.zeros_like(samples), np.array([True, True, True, False])
        target = independent(geometry(signs @ G.T), panel)
        self.assertAlmostEqual(target['dilation'], 3.)
        self.assertAlmostEqual(target['add'], 2.)
        compare(src.match(src.normals(G, signs), panel), target)

    def test_off_line_and_joint_draws(self):
        G = np.array([[1., 0.], [1., 0.]])
        signs = np.asarray(list(product((-1., 1.), repeat=2)))
        points = signs @ G.T
        samples = np.array([[1., -1.], [-1., 1.], [0., 0.], [1., 1.]])
        panel = samples, np.zeros_like(samples), np.ones(4, dtype=bool)
        target = independent(geometry(points), panel)
        self.assertIsNone(target['dilation'])
        self.assertAlmostEqual(target['add'], 1.)
        self.assertEqual(target['outside'], 2)
        self.assertEqual(target['matches'], 1)
        compare(src.match(src.normals(G, signs), panel), target)

    def test_complete_sign_geometry(self):
        rng = np.random.default_rng(20261225389)
        for k in (4, 6, 8):
            G = rng.normal(size=(2, k))
            signs = np.asarray(list(product((-1., 1.), repeat=k)))
            pts = signs@G.T
            truth = geometry(pts)
            model = src.normals(G, signs)
            y = rng.normal(size=(25, 2))*4.
            y[:2] = pts[:2]
            keep = np.arange(25) < 21
            for shift in (np.zeros(2), np.array([1., -3.])):
                panel = y+shift, np.full_like(y, .2), keep
                result = src.match(model, panel)
                compare(result, independent(truth, panel))
                if not shift.any():
                    before = result
                else:
                    for name in ('add', 'dilation', 'early', 'late'):
                        self.assertAlmostEqual(before[name], result[name])

    def test_portable(self):
        cert = src.validate(read(src.OUT))
        self.assertEqual(len(cert['same']), 8)
        self.assertEqual(len(cert['scenarios']), 216)
        for row in cert['scenarios']:
            main = row['main']
            self.assertGreaterEqual(main['maximum'], main['median'])
            self.assertLessEqual(main['matches']+main['outside'], main['n'])
            self.assertEqual(main['n']-main['held'], 21)


def panel_data(run, strip):
    """Read the 36 original contract tapes, using December rollover by date arithmetic."""
    from tests.test_lc_emp_steel_timing import reconstruct
    tapes, days = reconstruct(run)
    raw = rows(strip/'strip.csv', read(src.prev.curve.OUT)['local_sha256']['strip.csv'])
    rows_by_day = {v['day']: v for v in raw}
    samples = months('2024-05', '2026-06')
    panels = {}
    for rank in range(1, 11):
        calendar = [[d for d in days if d.startswith(m)][rank-1] for m in samples]
        keep = []
        values = {'close': [], 'settle': []}
        for month, first, second in zip(samples[:-1], calendar[:-1], calendar[1:], strict=True):
            quotes = {'close': [[], []], 'settle': [[], []]}
            valid = True
            for h in (2, 3, 4):
                code = 'LC'+str(np.datetime64(month, 'M')+h)[2:].replace('-', '')
                for i, day in enumerate((first, second)):
                    row = rows_by_day[day]
                    leg = str(h-i)
                    require(row['code'+leg] == code and int(row['rank']) == rank and
                            day[:7] < str(np.datetime64(month, 'M')+h), 'Wrong contract/date')
                    source = tapes[code][day]
                    c, s, l, u, v, p = (float(source[k]) for k in 'cslhvp')
                    require(min(v, p, s, c, l) > 0 and l <= c <= u and
                            int(row['in_range'+leg]) == int(l <= s <= u), 'Liquidity or quote flags')
                    require((c, s, v, p) == tuple(float(row[k+leg]) for k in
                                                 ('close', 'settle', 'vol', 'interest')), 'Tape mismatch')
                    valid &= l <= s <= u
                    quotes['close'][i].append(c)
                    quotes['settle'][i].append(s)
            keep.append(valid)
            for field, pair in quotes.items():
                returns, slopes = joint_returns(*pair)
                require(abs(np.diff(returns)-slopes).max() < 1.e-13, 'Same-expiry returns')
                values[field].append(slopes)
        close, settle = np.asarray(values['close']), np.asarray(values['settle'])
        for key, size in product(('close', 'settle', 'within'), (22, 26)):
            indices = [i for i in range(size-1) if key != 'within' or keep[i]]
            y = close if key == 'close' else settle
            panels[rank, key, size] = (y[indices], (close-settle)[indices], np.array(indices) < 21)
    calculated = src.market(strip)
    require(set(calculated) == set(panels), 'Clocks and scenarios')
    for key, group in panels.items():
        for a, b in zip(group, calculated[key], strict=True):
            np.testing.assert_allclose(a, b, rtol=0., atol=1.e-13)
    return panels


def points(z):
    """Propagate each signed innovation through the transition and spot policy."""
    H, W, G = z['T'], z['W'], z['G']
    signs = np.asarray(list(product((-1., 1.), repeat=W.shape[1])))
    require(len(signs) in (16, 64, 256) and set(map(tuple, signs)) == set(map(tuple, z['signs'])),
            'Complete innovation support')
    states = signs @ W.T
    price = []
    for _ in range(3):
        states = states @ H.T
        price.append(states @ G[4])
    np.testing.assert_allclose(G[4] @ H, G[5], rtol=0., atol=1.e-10)
    np.testing.assert_allclose(z['M'][5] @ H, z['M'][6], rtol=0., atol=1.e-10)
    return np.diff(np.stack(price, axis=1), axis=1)


def replay(run, live, label):
    cert = src.validate(read(src.OUT))
    output = live/('三合约'+label)
    require(read(output/'audit.json') == cert, 'Different output record')
    table = rows(output/'panels.csv', cert['local_sha256']['panels.csv'])
    samples = panel_data(run, live/('曲线'+label))
    lookup = {(r['family'], int(r['index']), int(r['rank']), r['quote'], int(r['months'])): r
              for r in table}
    require(len(lookup) == len(table) == 216*60, 'Unique comparisons')
    parts = {'A': 5, 'B': 4}[label]
    duplicates = {}
    largest = np.zeros(2)
    counts = {}
    for record in cert['scenarios']:
        plan, i = record['family'], record['index']
        source = (live/('分期解'+label)/f's{i:02}.npz' if plan == 'timing'
                  else live/('双标尺'+label)/str(i % parts)/f'p{i:03}.npz')
        require(digest(source) == record['policy'], 'Policy mismatch')
        with np.load(source, allow_pickle=False) as z:
            pts = points(z)
            reconstruction = np.asarray(list(product((-1., 1.), repeat=z['W'].shape[1]))) @ src.generators(z).T
        require(abs(pts-reconstruction).max() < 1.e-10, 'Forward innovation identity')
        counts[len(pts)] = counts.get(len(pts), 0)+1
        if plan == 'timing':
            r = read(source.with_suffix('.json'))['trial']
            if r[1] == 'original':
                duplicates[r[0]] = pts
        elif i in duplicates:
            np.testing.assert_allclose(pts, duplicates[i], atol=1.e-11, rtol=0.)
        design = geometry(pts)
        require(design[0] == record['rank'], 'Shape dimension')
        full = []
        for key, sample in samples.items():
            result = independent(design, sample)
            submitted = lookup[plan, i, *key]
            compare(submitted, result)
            if key == (10, 'close', 26):
                compare(record['main'], result)
            if result['n'] == 25:
                full.append(result)
            if result['dilation'] is not None:
                diff = abs(result['dilation']-float(submitted['dilation']))/max(1., result['dilation'])
                largest = np.maximum(largest, [abs(result['add']-float(submitted['add'])), diff])
        compare(dict(add=record['min_add'], dilation=record['min_dilation'], outside=record['min_outside']),
                {k: min(x[k] for x in full) for k in ('add', 'dilation', 'outside')})
    require(sorted(duplicates) == cert['same'], 'Duplicate controls')
    print('Reconstructed 3 same-expiry returns and 2 slope changes in each of 250 links.')
    print('Cases by vertex count', counts, 'panels', len(lookup),
          'max additive and relative scale differences', largest.tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', nargs=2, type=Path, metavar=('RUN', 'LIVE'))
    parser.add_argument('--label', choices=('A', 'B'), default='A')
    args, rest = parser.parse_known_args()
    if args.local:
        replay(*args.local, args.label)
    else:
        unittest.main(argv=[__file__, *rest])
