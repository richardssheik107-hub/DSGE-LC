"""#304. Independent release masks, one-month lag, route solution and convex support.

--local NIGHT EXPANDED SUPPLY MARKET SIGNAL OUT uses only archived monthly data.
Checks all simulated rows against #299 histories. No solver or training replay.
"""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial import ConvexHull, Delaunay

from scripts.lc_evidence import sc_signal_link as s
from scripts.lc_evidence.record import digest, read, require, rows
from tests import test_lc_sc_market as history, test_lc_sc_plan_signal as survey


EPS = 1.e-8
UNITS = ('monthly', 'daily')
MASK = dict(all=[i for i in range(24) if i != 9], early=[i for i in range(14) if i != 9],
            late=list(range(14, 24)))
COLS = 'py ps pg yg sg'.split()
PROJ = dict(primary=[0, 2, 3], sc=[1, 2, 4], joint=list(range(5)))
near = history.near


def view(a, b):
    near(a[..., 1], b[..., 1])
    return np.stack((a[..., 0], b[..., 0], a[..., 1], a[..., 2], b[..., 2]), axis=-1)


def targets(summary):
    """Rebuild every published endpoint from the two published #303 groups."""
    for w, unit in product(MASK, UNITS):
        pair = []
        for route in ('primary', 'sc'):
            r, = [v for v in summary['groups'] if (v['window'], v['subset'], v['price'],
                  v['route'], v['unit']) == (w, 'prior', 'real', route, unit)]
            main = np.asarray(r['ranks'][9])
            lo, hi = r['omit10']
            pair.append(np.stack([main, np.minimum(main, lo), np.maximum(main, hi)]))
        yield w+'_'+unit, view(*pair)


def public():
    require(digest(s.DOC, True) == 'dc6d95a14a6990f5ba98cb6571780af4a92fa5c44f5777dd841aa1bfd08537a7'
            and s.TOL == EPS and s.sm.CONFIG == history.CASES
            and s.sm.t.mc.PLAN['starts'] == history.prior.STARTS, 'Design lock')
    require(s.OUT.is_file() and s.sm.OUT.is_file(), 'Both #304 and #299 certificates required')
    v = s.validate(read(s.OUT))
    s.sm.validate(read(s.sm.OUT))
    exp = dict(targets(survey.public()))
    require(list(v['observed']) == list(exp) and set(v['local_sha256']) == {'panels.csv'}
            and len(bytes.fromhex(v['local_sha256']['panels.csv'])) == 32, 'Complete records')
    for k, expected in exp.items():
        a = v['observed'][k]
        require(a['size'] == len(MASK[k.split('_')[0]]), 'Strictly prior observations')
        near([a[x] for x in ('main', 'lo', 'hi')], expected)
    keys = [(g, l, w, u) for g, l in history.CASES for w, u in product(MASK, UNITS)]
    actual = [(r['group'], r['label'], r['span'], r['unit']) for r in v['cases']]
    require(keys == actual and len(keys) == 72, 'All policy, timing and unit comparisons')
    common, flags = {}, {}
    for (g, l, w, unit), row in zip(keys, v['cases'], strict=True):
        joint = row['joint']
        for kind, idx in PROJ.items():
            z = row[kind]
            ids = z['ids']
            require(z['n'] == 352 and ids == sorted(set(ids)) and len(ids) == z['hull']
                    and all(type(i) is int and 0 <= i < 352 for i in ids)
                    and set(joint['ids']) <= set(ids) and joint['box'] <= z['box']
                    and joint['bad_hull'] <= z['bad_hull'] <= z['flagged'] <= 352
                    and joint['hull']-joint['bad_hull'] <= z['hull']-z['bad_hull'] <= 352-z['flagged']
                    and flags.setdefault((g, l), z['flagged']) == z['flagged'], 'IDs and failures')
            for field in ('single', 'minimum', 'maximum', 'median'):
                near(z[field], np.asarray(joint[field])[idx])
            lo, mid, hi = (np.asarray(z[key]) for key in ('minimum', 'median', 'maximum'))
            require((lo <= mid).all() and (mid <= hi).all() and lo.min() >= -1.-EPS
                    and hi.max() <= 1.+EPS, 'Bounds')
            baseline = [z[k] for k in ('minimum', 'median', 'maximum')]
            if kind != 'joint':
                require(0 <= z['aligned_sign'] <= 352 and abs(z['aligned_median']) <= 1.+EPS,
                        'Normalized projection')
                baseline.append(z['aligned_median'])
            require(common.setdefault((g, l, w, kind), baseline) == baseline, 'Fixed model month')
    return v


def observed(night, folder):
    """Reconstruct changes before deleting dates. Keep May after the April 2025 tie."""
    report = survey.public()
    require(report == read(folder/'audit.json'), 'Same survey')
    tables = {k: rows(folder/k, sha) for k, sha in report['local_sha256'].items()}
    raw = survey.signals(night.parent, night, folder.parent.parent, tables)
    data = [raw[t, 10] for t in survey.DATES[1:]]
    require([i for i, a in enumerate(data) if a['prior']] == MASK['all'] and
            survey.DATES[10] == '2025-04' and not any(r['start_known'] for r in data), 'Timing')
    expected = s.targets(folder)
    result = {}
    for w, unit in product(MASK, UNITS):
        idx, parts, combined = expected[w, unit]
        require(idx == MASK[w], 'No reindexing across the missing announcement')
        suffix = '_daily' if unit == 'daily' else ''
        scores = []
        for route in ('primary', 'sc'):
            block = np.array([survey.independent([(data[j]['real'], data[j][route+suffix],
                              data[j]['plan'+suffix]) for j in idx if j != omit])
                              for omit in [None, *idx]])
            near(block, parts[route])
            scores.append(block)
        result[w, unit] = view(*scores)
        near(result[w, unit], combined)
    return result


def history_block(root, info, label, design):
    """Check all 12-month blocks, including the prior decision and every failed point."""
    n, T, seed = history.prior.SPEC[design]
    a = read(root/'audit.json')
    meta = a['meta']
    require(digest(root/'audit.json') == info['archive'] and meta['design'] == design
            and meta['label'] == label and (info['policy'], info['correction']) ==
            (meta['policy'], meta['correction']) and info['points'] == n*T, 'Original policy history')
    chunks = []
    for t, block in zip(range(0, T, 12), a['blocks'], strict=True):
        file = root/f't{t}.npz'
        require(digest(file) == block['sha'] and block['time'] == t, 'No substituted month')
        with np.load(file, allow_pickle=False) as z:
            ok = (abs(z['raw']).max(-1) <= EPS) & (z['floor'] > 0.) & (z['settlement'] <= 1.e-12)
            require(ok.shape == (12, n) and np.array_equal(ok, z['passed'])
                    and (~ok).sum() == block['failures'], 'Numerical flags')
            chunks.append({k: z[k] for k in ('state', 'planned', 'spot', 'q', 'passed', 'sign', 'q_sc')
                           if k in z.files})
    z = {k: np.concatenate([x[k] for x in chunks]).swapaxes(0, 1) for k in chunks[0]}
    near(z['state'][:, 1:, 17], z['planned'][:, :-1], 1.e-12)
    require(info['failures'] == (~z['passed']).sum(), 'All failures retained')
    draw = np.random.default_rng(seed).integers(16, size=(n, T-1))
    np.testing.assert_array_equal(z['sign'], np.column_stack([np.arange(n) % 16, draw]))
    return z


def model(night, folder, supply, market, group, label):
    path = market/group/label
    meta = read(path/'summary.json')
    require(meta['sha'] == digest(path/'windows.npz') and (meta['group'], meta['label']) ==
            (group, label), 'Same #299 windows')
    ref = s.sm.t.rule.ss.ja.Joint(dict(s=4, label='separate'))
    if group == 'supply':
        archive = supply/'histories'/label
    elif group == 'expanded':
        archive = folder/label
    else:
        archive = night/'交互A/ratio_paths'/f's{group[-1]}_{label}'
    changes, flags = [], []
    for d, starts in history.prior.STARTS.items():
        z = history_block(archive/d, meta['inputs'][d], label, d)
        line, ore = 1+int(label in ('line', 'both')), 1+int(label in ('ore', 'both'))
        routes, _ = history.route(ref, z['state'], z['q'], line, ore)
        sc = routes[..., 0]
        if group in ('expanded', 'supply'):
            near(sc, z['q_sc'][:, :-1], 1.e-12)
        levels = np.stack((z['spot'][:, :-1], z['q'][:, :-1], sc, z['state'][:, :-1, 17]), axis=-1)
        for i in starts:
            # State t carries the decision made at t-1. The first change compares
            # i+2 with i+1 and the last compares i+25 with i+24, without look-ahead.
            changes.append(np.log(levels[:, i+2:i+26]/levels[:, i+1:i+25]))
            flags.append((~z['passed'][:, i:i+26]).any(1))
    x, bad = np.concatenate(changes), np.concatenate(flags)
    require(x.shape == (352, 24, 4) and bad.shape == (352,), 'No shortened windows')
    return meta['sha'], x, bad


def scores(x):
    return np.array([np.corrcoef(z.T)[[0, 0, 0, 1, 2], [1, 2, 3, 3, 3]] for z in x])


def support(obs, x, bad):
    """Certify hits by simplex weights, misses by normalized separating contrasts."""
    good = (x >= obs.min(0)) & (x <= obs.max(0))
    box = good.all(1)
    grid = Delaunay(obs)
    normals = ConvexHull(obs).equations[:, :-1]
    normals = normals / np.abs(normals).sum(1, keepdims=True)
    bound = (obs @ normals.T).max(0)
    ids = []
    for i in np.flatnonzero(box):
        j = int(grid.find_simplex(x[i]).item())
        if j < 0:
            require((normals @ x[i]-bound).max() > EPS, 'Unresolved boundary distance')
            continue
        transform = grid.transform[j]
        a = transform[:-1] @ (x[i]-transform[-1])
        weights = np.maximum(0., np.r_[a, 1.-a.sum()])
        near(weights @ obs[grid.simplices[j]]/weights.sum(), x[i], EPS)
        ids.append(int(i))
    return dict(n=len(x), single=good.sum(0).tolist(), box=int(box.sum()), hull=len(ids),
                flagged=int(bad.sum()), bad_hull=int(bad[ids].sum()), ids=ids)


def check(row, obs, x, bad):
    for key, cols in PROJ.items():
        g, a = obs[:, cols], x[:, cols]
        result = row[key]
        exact = support(g, a, bad)
        if key != 'joint':
            aligned = a[:, 1]*a[:, 2]
            exact['aligned_sign'] = int((aligned*g[0, 1]*g[0, 2] > 0).sum())
            near(result['aligned_median'], np.median(aligned))
        for field, value in exact.items():
            require(result[field] == value, 'Support or count: '+field)
        near([result[k] for k in ('minimum', 'maximum', 'median')],
             [a.min(0), a.max(0), np.median(a, axis=0)])


def local(night, folder, supply, market, archive, out):
    v = public()
    require(v == read(out/'audit.json'), 'Local/public report')
    tab = rows(out/'panels.csv', v['local_sha256']['panels.csv'])
    require(len(tab) == 12672, '12 policies x 3 masks x 352 windows')
    obs = observed(night, archive)
    upstream = read(s.sm.OUT)['results']
    iterator, reports = iter(tab), iter(v['cases'])
    for g, label in history.CASES:
        sha, paths, flags = model(night, folder, supply, market, g, label)
        require({r['source'] for r in upstream if (r['group'], r['label']) == (g, label)}
                == {sha}, 'Published histories')
        for w, idx in MASK.items():
            values = scores(paths[:, idx])
            for i, y in enumerate(values):
                r = next(iterator)
                require((r['group'], r['label'], r['span'], r['unit'], int(r['index']), r['failed'])
                        == (g, label, w, 'monthly', i, str(bool(flags[i]))), 'Ordered panel and flags')
                near([float(r[k]) for k in COLS], y)
            for u in UNITS:
                check(next(reports), obs[w, u], values, flags)
    require(not list(iterator) and not list(reports), 'All records verified')
    print('Verified all 12672 windows, 72 comparisons, 216 supports and 98 observed vectors.')


class Signal(unittest.TestCase):
    def test_public(self):
        public()

    def test_targets(self):
        self.assertEqual(len(dict(targets(survey.public()))), 6)

    def test_projection(self):
        a = np.random.default_rng(304).normal(size=(6, 24, 4))
        for idx in MASK.values():
            x = a[:, idx]
            p, q = s.scores(x)
            near(s.joint(p, q), scores(x))
            for j, col in ((p, 1), (q, 2)):
                near(j, [survey.independent(row[:, [0, col, 3]]) for row in x])

    def test_timing(self):
        from unittest.mock import patch
        rng = np.random.default_rng(1304)
        p, q, sc, g = np.exp(rng.normal(size=(4, 2, 120)))
        state = np.zeros((2, 120, 27))
        state[:, 1:, 17] = g[:, :-1]
        ok = np.ones_like(g, dtype=bool)
        ok[0, 20] = ok[0, 45] = ok[1, 46] = False
        z = dict(spot=p, q=q, planned=g, state=state, passed=ok)
        with patch.object(s.sm.t, 'recover', return_value=(sc[..., None], None, 0.)):
            x, bad = s.panels(None, z, 'first')
            expected = np.array([[[np.log(r[t]/r[t-1]) for r in (p[j], q[j], sc[j], state[j, :, 17])]
                                  for t in range(i+2, i+26)]
                                 for i in (20, 42, 64, 86) for j in range(2)])
            near(x, expected)
            np.testing.assert_array_equal(bad, [True, False, True, True, False, False, False, False])
            state[0, 21, 17] = g[0, 21]
            with self.assertRaises(AssertionError):
                s.panels(None, z, 'first')

    def test_support(self):
        obs = np.vstack([np.eye(5), np.zeros(5)])
        x = np.array([[.1]*5, [.5]*5, [-.1]*5, [.2]*5])
        flags = np.array([True, False, True, False])
        expected = support(obs, x, flags)
        self.assertEqual((expected['box'], expected['ids'], expected['bad_hull']), (3, [0, 3], 1))
        actual = s.counts(obs, x, flags)
        for k, val in expected.items():
            self.assertEqual(actual[k], val)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
