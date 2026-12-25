"""Independent #384 repricing and finite-horizon checks on the saved timing candidates."""
import argparse
from itertools import product, combinations
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial import ConvexHull

from scripts.lc_evidence import live_timing_score as s, live_curve_data as data
from scripts.lc_evidence.record import digest, fingerprints, mapped, read, require, rows
from tests import test_lc_live_scale as audit


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9)


def facets(loading):
    signs = np.array(list(product((-1., 1.), repeat=4)))
    vertices = signs@loading.T
    hull = ConvexHull(vertices)
    # Derive the inequalities from extreme price pairs, without using the shock generators.
    a = -hull.equations[:, :2]/hull.equations[:, 2, None]
    widths = abs(vertices@np.array([[1., 0., -1.], [0., 1., 1.]])).max(0)
    # Extreme solutions of the dual have at most three non-zero plane weights.
    # Opposite normals can be paired by assigning zero weight to a third normal.
    points = np.column_stack([a, np.ones(len(a))])
    multipliers = []
    for idx in combinations(range(len(a)), 3):
        z = points[list(idx)].T
        if abs(np.linalg.det(z)) <= 1.e-13:
            continue
        p = np.linalg.solve(z, [0., 0., 1.])
        if p.min() >= -1.e-10:
            full = np.zeros(len(a))
            full[list(idx)] = p
            multipliers.append(full)
    require(len(multipliers) > 0, 'No dual vertices')
    result = np.stack(multipliers)
    close(result@a, 0.)
    return a, widths, result


def check_geometry(geometry, y, row=None):
    a, widths, dual = geometry
    shape = (y@a.T).max(0)
    factor = float((dual@shape).max())
    v = np.c_[y, y[:, 1]-y[:, 0]]
    excluded = abs(v) > widths+1.e-10
    joint = int(((y@a.T).max(1) > 1.+1.e-9).sum())
    if row is not None:
        close(widths, row['width'])
        close(factor, row['shifted'])
        close(shape.max(), row['unshifted'])
        close((np.ptp(v, axis=0)/(2*widths)).max(), row['lower'])
        require(excluded.sum(0).tolist() == row['outside'] and joint == row['joint'] and
                excluded[:, :2].any(1).sum() == row['marginal'], 'Geometry')
    return [*excluded.sum(0), joint, factor]


def reread(study):
    run = study/'真实校准_20261225'
    dates, _, bars, _ = data.src.market(run)
    prices = mapped(rows(run/'市场B/monthly.csv', read(data.wind.PRIMARY)['local_sha256']['monthly.csv']), 'month')
    alt = mapped(rows(run/'216时点C/same_date.csv', read(data.wind.OUT)['local_sha256']['same_date.csv']), 'day')
    table = {}
    for month, row in prices.items():
        day = [d for d in dates if d.startswith(month)][9]
        require(row['day'] == day and row['contract'] == data.name(month, 1), 'Trading rank')
        for q, key in zip(['close', 'settle'], ['c', 's'], strict=True):
            for spot in ('spot', 'wind'):
                price = float(row['spot']) if spot == 'spot' else float(alt[day]['wind'])
                front, second = (float(bars[data.name(month, h)][day][key]) for h in (1, 2))
                v = np.array([price, front, second])/float(row['cpi'])
                table.setdefault((spot, q), []).append(v)
    return {k: np.log(np.asarray(x)[1:, :2]/np.asarray(x)[:-1, 1:]) for k, x in table.items()}


def metrics(z, item, target, tape, link):
    responses = audit.impulse(z)
    extra = len(z['M']) == 23
    switched = audit.slices(responses, 1, extra)
    selected = [0, 1, 2, 3, 4, 5] if extra else [0, 1, 2, 4, 5]
    empirical = link[np.ix_(selected, selected)]
    centered = (switched-switched.mean(axis=1, keepdims=True)).reshape(-1, len(selected))
    model = centered.T@centered/15
    for name, recorded in item['moments'].items():
        observables = [0, 1, 2, 4, 5] if name == 'shared' else s.tim.sc.cone.P['subset'][name]
        ids = [selected.index(i) for i in observables]
        scale = np.sqrt(empirical.diagonal())
        den = np.outer(scale, scale)
        ratio = np.linalg.norm(((empirical-model)/den)[np.ix_(ids, ids)])
        ratio /= np.linalg.norm((empirical/den)[np.ix_(ids, ids)])
        close(ratio, recorded)
    x = (tape@responses.reshape(len(responses), -1)).reshape(len(tape), 26, -1)
    for window in (17, 22, 26):
        values = audit.raw17(audit.slices(x, 1, extra)) if window == 17 else audit.longer(x[:, :window], 1)
        keys = target['columns'][str(window)][:values.shape[1]]
        bands = np.percentile(values, [5, 50, 95], axis=0)
        recorded = item['metrics'][str(window)]
        close([recorded['median'][k] for k in keys], bands[1])
        outside = [k for j, k in enumerate(keys)
                   if not bands[0, j] <= target['observed'][str(window)][k] <= bands[2, j]]
        require(outside == recorded['outside'], 'All diagnostics')


def local(study, folder, report):
    values = reread(study)
    rollout = s.validate(read(report/'audit.json'))
    if s.OUT.exists():
        require(read(s.OUT) == rollout, 'Published record')
    pairs = rows(report/'pairs.csv', rollout['local_sha256']['pairs.csv'])
    recorded = {(int(a['ix']), a['spot'], a['quote'], int(a['n'])): a for a in pairs}
    source = fingerprints(s.tim.FILES)
    parent = read(s.sc.OUT)
    target = audit.observed(study, study/'真实校准_20261225', parent)
    draws = np.random.default_rng(202612251870).choice([-1., 1.], size=(2048, 46, 8))
    tape = draws[:, :, :4].reshape(len(draws), -1)
    tested = 0
    for i, item in enumerate(rollout['cases']):
        spec = read(folder/f's{i:02}.json')
        require(item['ok'] == spec['ok'] and spec['sha256_lf'] == source, 'Original run version')
        if not item['ok']:
            continue
        binary = folder/f's{i:02}.npz'
        require(digest(binary) == item['artifact'] == spec['artifact'], 'Solution')
        with np.load(binary, allow_pickle=False) as archive:
            z = dict(archive)
        base, mode, family = item['trial']
        w = s.news.kernel(mode)
        sigma = s.news.scales(mode if family == 'energy' else 'original')[s.tim.sc.CASES[base][-1]]
        close(sigma, item['sigma'])
        require(item['direct'] == spec['direct'], 'Raw failures')
        ix = [0, 23, 24]
        E = np.zeros_like(z['T'][ix])
        E[0, ix] = [.8+w[1]/w[0], -w[1]/w[0], 1.]
        E[1] = E[0]
        E[2, ix] = [w[2]/w[0], -w[2]/w[0], 0.]
        close(E, z['T'][ix])
        close(z['W'][ix, 0]*.01, [w[0]*sigma, 0., 0.])
        close(z['M'][[5, 6]]@z['T'], z['M'][[6, -1]])
        geometry = facets(z['M'][[5, 6]]@z['W'])
        for (spot, quote), observations in values.items():
            for window in [17, 22, 26]:
                ref = recorded[i, spot, quote, window]
                check = item['joint'] if (spot, quote, window) == ('spot', 'close', 26) else None
                result = check_geometry(geometry, observations[:window-1], check)
                close(result, [float(ref[k]) for k in ('spot_out', 'future_out', 'basis_out', 'joint', 'shift')])
                tested += 1
        metrics(z, item, parent, tape, target)
        if i % 14 == 13:
            print('Cases, joint price comparisons', i+1, tested, flush=True)
    require(tested == len(pairs) == rollout['snapshots'], 'All prices')


class TimingTests(unittest.TestCase):
    def test_public(self):
        v = s.validate(read(s.OUT))
        self.assertEqual(len(v['cases']), 56)
        self.assertEqual(len([c for c in v['cases'] if c['trial'][1] == 'original']), 8)

    def test_joint_support(self):
        g = np.array([[1., 1., 0., 0.], [1., -.5, .1, 0.]])
        vertices = np.array(list(product([-1., 1.], repeat=4)))@g.T
        y = np.vstack((vertices, [1.95, -1.5]))
        v = s.joint(g, y)
        self.assertGreater(v['joint'], v['marginal'])
        check_geometry(facets(g), y, v)
        close(s.joint(g, 3*vertices+[1., .3])['shifted'], 3.)

    def test_energy(self):
        for t, w in s.tim.P['designs'].items():
            self.assertEqual(tuple(w), s.news.kernel(t))
            for family in ['energy', 'fixed']:
                expected = s.news.scales(t if family == 'energy' else 'original')
                for name in s.tim.P['proxies']:
                    close(s.tim.loading(name, t, family), expected[name])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', nargs=3, required=True, type=Path)
    local(*parser.parse_args().local)
