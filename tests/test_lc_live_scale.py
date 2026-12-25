"""#370 independent checks: convolution, exact sample covariance, residual regressions and raw FOCs."""
import argparse
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_scale_score as m
from scripts.lc_evidence.record import digest, mapped, read, require, rows


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-9, rtol=1e-10)


def residuals(block):
    """Single control pair; remove intercept, then successive orthogonal directions."""
    w = block - block.mean(axis=1, keepdims=True)
    for i in (0, 1):
        v = w[:, :, i:i+1]
        w[:, :, i+1:] -= v*np.sum(v*w[:, :, i+1:], axis=1, keepdims=True)/np.sum(v*v, axis=1, keepdims=True)
    return w[:, :, 2:]


def corr(x, y):
    left = x-x.mean(1, keepdims=True)
    right = y-y.mean(1, keepdims=True)
    return (left*right).sum(1)/np.sqrt((left**2).sum(1)*(right**2).sum(1))


def raw17(links):
    """Columns are dp, dq, du, [dd], basis and slope."""
    p, q, u, b, s = [links[:, :, j] for j in (0, 1, 2, -2, -1)]
    y = residuals(links)
    first, basis, slope = y[:, :, 0], y[:, :, -2], y[:, :, -1]
    result = [corr(p, q), *[x.std(1, ddof=1) for x in (q, p, b, s, u)]]
    def partial(x):
        return [corr(x, a) for a in (basis, slope, basis-slope)]
    result.extend(partial(first))
    if links.shape[2] == 6:
        second, d = y[:, :, 1], links[:, :, 3]
        result.extend([d.std(1, ddof=1), *partial(second), *partial(first-second), corr(u, d)])
    return np.column_stack(result)


def longer(x, j):
    d = np.diff(x, axis=1)
    p, q, u, a, b, c, others = [d[:, :, i] for i in (5, 4, 7+j, 0, 1, 2, 3)]
    basis = x[:, 1:, 6]-x[:, 1:, 5]
    stock = residuals(np.stack([p, q, u, basis], axis=-1))
    sd = [(v-v.mean(1, keepdims=True)) for v in (p, q, u, basis, a-others, b-c)]
    sd = [np.linalg.norm(v, axis=1)/np.sqrt(v.shape[1]-1) for v in sd]
    return np.column_stack([sd[4]/sd[1], sd[5]/sd[1], corr(p, q), corr(p, u),
                            corr(stock[:, :, 0], stock[:, :, 1]), corr(u[:, :-1], q[:, 1:]),
                            corr(a, others), np.mean(np.sign(a)*np.sign(others) == -1, axis=1), *sd])


def slices(x, j, down):
    v = np.diff(x[:, :17], axis=1)
    b = x[:, 1:17, 6]
    a = [v[:, :, k] for k in ([5, 4, 7+j, 17] if down else [5, 4, 7+j])]
    return np.stack([*a, b-x[:, 1:17, 5], x[:, 1:17, -1]-b], axis=-1)


def observed(study, run, cert):
    src = m.ST.split.load(study)[10]
    def col(k):
        return np.log(np.asarray([r[k] for r in src]))
    links = np.stack([np.diff(col('spot')-col('cpi')), np.diff(col('q')), np.diff(col('U')),
                      np.diff(col('D')), (col('close1')-col('spot'))[1:],
                      (col('close2')-col('close1'))[1:]], axis=-1)
    close(raw17(links[None])[0], [cert['observed']['17'][k] for k in m.COLS])
    a = mapped(m.E.cal.source(run, 'market'), 'month')
    r = mapped(m.E.cal.source(run, 'routes'), 'month')
    for n in [22, 26]:
        x = []
        for month in sorted(a)[:n]:
            y = a[month]
            sc, mi, br = [float(r[month][k+'_t']) for k in ('sc', 'mica', 'salt')]
            x.append([sc, mi, br, mi+br, sc+mi+br, float(y['spot'])/float(y['cpi']),
                      float(y['close'])/float(y['cpi']), *[float(y['mysteel'])]*3])
        close(longer(np.log(x)[None], 1)[0], [cert['observed'][str(n)][k] for k in m.E.COLS])
    return np.cov(links.T)


def impulse(z):
    """Stack each primitive unit draw as a separate path, then form each calendar's sample covariance."""
    ns, k = z['W'].shape
    n = 46
    x = np.zeros((n*k, ns))
    entries = []
    for i in range(n):
        x = (z['T']@x.T).T
        x[i*k:i*k+k] += z['W'].T
        if i >= 20:
            entries.append(x@z['M'].T)
    return np.stack(entries, axis=1)


def closures(z, stats, draws, target, distributions):
    case = stats['choice'][0]
    extra = stats['choice'][1] != 'none'
    active = {0: [], 9: [4, 5], 21: [6, 7], 33: [4, 5, 6, 7]}[case]
    g = impulse(z)
    innovations = draws[:, :, [0, 1, 2, 3, *active]].reshape(len(draws), -1)
    x = (innovations@g.reshape(len(g), -1)).reshape(len(draws), 26, -1)
    close(x[:3], m.E.simulate(z, case, draws[:3]))
    for j, view in enumerate(['free', 'main', 'gross']):
        cells = slices(g, j, extra)
        cols = [0, 1, 2, 3, 4, 5] if extra else [0, 1, 2, 4, 5]
        v = (cells-cells.mean(1, keepdims=True)).reshape(-1, len(cols))
        actual = target[np.ix_(cols, cols)]
        model = v.T@v/15
        for tag, gap in stats[view]['gaps'].items():
            subset = [0, 1, 2, 4, 5] if tag == 'shared' else m.sc.cone.P['subset'][tag]
            ix = np.asarray([cols.index(k) for k in subset])
            terms = np.outer(actual.diagonal(), actual.diagonal())
            diff = (((model-actual)**2)/terms)[np.ix_(ix, ix)]
            count = (actual**2/terms)[np.ix_(ix, ix)]
            close(np.sqrt(diff.sum()/count.sum()), gap)
        # Replicate every selected window using the direct convolution, without a simulated-state recursion.
        for h in [17, 22, 26]:
            values = raw17(slices(x, j, extra)) if h == 17 else longer(x[:, :h], j)
            keys = m.COLS[:values.shape[1]] if h == 17 else m.E.COLS
            summary = np.percentile(values, [5, 50, 95], axis=0).T
            expected = [distributions[stats['id'], view, h, k] for k in keys]
            close(summary, expected)
            if view == 'main':
                close(summary, stats[view][str(h)]['q'])
            if h == 17:
                u = (values[:, 6] < 0) & (values[:, 7] > 0)
                require(int(sum(u)) == stats[view]['upstream'], 'Upstream signs')
                if extra:
                    d = (values[:, 10] > 0) & (values[:, 11] < 0)
                    pair = d & (values[:, 13] < 0) & (values[:, 14] > 0)
                    require((sum(d), sum(pair), sum(pair & u)) ==
                            tuple(stats[view][k] for k in ['downstream', 'pair', 'six']), 'Joint signs')


def baseline(row, z, run, root, prior):
    i, k, cost, signal = row['choice']
    if (cost, signal) != ('original', 'original'):
        return 0
    if k == 'none':
        file, tag = run/'局部B'/f'p{i:02}.npz', 'base'+str(i)
    else:
        idx = next(r['chosen'] for r in prior['ranking'] if (r['index'], r['scale']) == (i, k))
        file = root/str([0, 9, 21, 33].index(i))/f'b{idx:02}.npz'
        tag = str(idx)
    require(digest(file) == prior['scenarios'][tag]['artifact'], 'Parent coefficients')
    with np.load(file, allow_pickle=False) as saved:
        for key in z:
            value = z[key][:-1] if k == 'none' and key == 'M' else z[key]
            close(value, saved[key])
    return 1


def raw_center(row, z, settings):
    """Rebuild successor states from the saved sign matrices. No call to select, solve or radius."""
    obj = m.sc.model(tuple(row['choice']), settings)
    h = z['h']
    a = obj.center.copy()
    a[obj.hslice] = h[:2]
    initial = obj.recover(a[None], obj.positive_anchor[None], h[None])
    u = z['signs']@z['W'].T
    x = a + u*obj.scale
    close(x, obj.successors(a[None], initial)[0])
    close(z['signs'], obj.signs)
    # Balance and physical minima must be rechecked on the primary case.
    if row['domain']['exceptions']:
        return 0
    future, peaks, floors = [], [], []
    for state, control in zip(x, np.exp(u@z['G'].T)*obj.positive_anchor, strict=True):
        nxt = obj.recover(state[None], control[None], h[None])
        future.append(nxt)
        if row['choice'][1] == 'none':
            increments = np.zeros(4)
            increments[obj.active] = state[27:]
            detail = m.sc.b.ledger.detail(obj.core, state[None, :27], nxt, increments)
            peaks.append(abs(detail['peak']).max())
            floors.append(detail['floor'].min())
        else:
            budget, minimum = m.sc.b.ledger_check(obj, state[None], nxt)
            peaks.append(abs(budget).max())
            floors.append(minimum)
    f = {k: np.concatenate([r[k] for r in future], axis=0)[None] for k in initial}
    c = obj.conditions(a[None], initial, f, False)
    # Direct independent producer bond Euler, in the original units.
    euler = initial['bond_price'][0]-obj.p.beta*np.mean(
        (initial['consumption'][0, 1]/f['consumption'][0, :, 1])**obj.p.gamma[1])
    close(c[7], euler)
    domain = row['domain']
    close([abs(c).max(), min(floors), max(peaks)], [domain['raw'], domain['minimum'], domain['budget']])
    require(sum(v <= 0 for v in floors) == domain['nonpositive'] and int(abs(c).argmax()) == domain['row'],
            'Branch account')
    return len(x)


def local(study, run, a, b, prior, output):
    data = m.verify(read(output/'audit.json'))
    if m.OUT.exists():
        require(data == read(m.OUT), 'Published result')
    v = m.fingerprints(m.sc.FILES)
    params = m.sc.settings(run)
    dates = m.tape()
    ref = read(m.ST.OUT)
    target = observed(study, run, data)
    differences = {(int(r['id']), r['scope'], int(r['window']), r['metric']):
                   [float(r[k]) for k in ('p05', 'p50', 'p95')]
                   for r in rows(output/'metrics.csv', data['local_sha256']['metrics.csv'])}
    baseline_count = branches = 0
    for row in data['cases']:
        idx = row['id']
        left, z = m.paired(a, b, idx, v)
        require(left['ok'] == row['ok'], 'Reproduction status')
        if not row['ok']:
            continue
        require(row['domain'] == left['domain'] and row['artifact'] == left['artifact'], 'Exact case')
        baseline_count += baseline(row, z, run, prior, ref)
        branches += raw_center(row, z, params)
        closures(z, row, dates, target, differences)
        if idx % 20 == 19:
            print('Audited', idx+1, branches, flush=True)
    print('Baselines, branches, distribution triples', baseline_count, branches, len(differences))


class ScaleChecks(unittest.TestCase):
    def test_fingerprints(self):
        cert = m.verify(read(m.OUT))
        self.assertEqual(cert['cases'][16]['choice'], [0, 'primary', 'composite', 'material_622'])
        self.assertEqual(cert['totals']['children'], 16000)

    def test_unit_weights(self):
        a = np.array([[1., 2.], [2., 9.]])
        y = np.array([[2., 1.], [1., 5.]])
        z = np.outer([2., 5.], [2., 5.])
        self.assertAlmostEqual(m.distance(a, y, [0, 1]), m.distance(a*z, y*z, [0, 1]))
        self.assertEqual(m.distance(a, a, [0, 1]), 0.)
        self.assertAlmostEqual(m.distance(a, 3*a, [0, 1]), 2.)

    def test_signs_and_projection(self):
        x = np.random.default_rng(11).normal(size=(19, 26, 23))
        for j in range(3):
            for down in (True, False):
                close(raw17(slices(x, j, down)), m.dated_paths(x, j, down, 17)[0])
            for n in (22, 26):
                close(longer(x[:, :n], j), m.dated_paths(x, j, True, n)[0])

    def test_all_draws(self):
        with self.assertRaises(ValueError):
            m.quantiles(np.ones((m.N-1, 1)), ['a'], {'a': 0.})
        self.assertEqual(m.tape().shape, (2048, 46, 8))


if __name__ == '__main__':
    flags = argparse.ArgumentParser()
    flags.add_argument('--local', nargs=6, type=Path, required=True)
    local(*flags.parse_args().local)
