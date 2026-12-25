"""#386: audit via dated unit histories and all pairwise discrete distances."""
import argparse
from itertools import combinations, product
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_angles as m
from scripts.lc_evidence.record import digest, mapped, read, require, rows


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1.e-8, atol=2.e-9)


def historical(study, n):
    # Certified pre-joined calendars from a separate archive.
    old = m.curve.wind.PRIMARY
    source = rows(study/'真实校准_20261225/市场B/monthly.csv', read(old)['local_sha256']['monthly.csv'])[:n]
    book = rows(study/'实据校核_20261225/曲线B/strip.csv',
                read(m.curve.OUT)['local_sha256']['strip.csv'])
    prices = [r for r in book if r['rank'] == '10'][:n]
    _, survey, _, _, _ = m.tim.score.ST.split.stock.load(study)
    values = []
    for i, (s, r) in enumerate(zip(source, prices, strict=True)):
        require(s['day'] == r['day'] and s['contract'] == r['code1'], 'Repricing panel')
        p, front, second = [float(r[k])/float(r['cpi']) for k in ('spot', 'close1', 'close2')]
        sc, mi, br = [float(s[k]) for k in ('sc', 'mica', 'salt')]
        stock = survey[s['month']] if n == 17 else None
        u = float(stock['smelter_t'] if stock else s['mysteel'])
        d = float(stock['downstream_t']) if stock else 1.
        values.append([p, front, second, sc+mi+br, u, sc/(mi+br), mi/br, d, u/d])
    x = np.asarray(values)
    y = np.log(np.column_stack([x[1:, :2]/x[:-1, 1:3], x[1:, 2]/x[1:, 1], x[1:, 3:]/x[:-1, 3:]]))
    sd = np.linalg.norm(y-y.mean(0), axis=0)/np.sqrt(n-2)
    names = ['spot', 'front', 's', 'q', 'u', 'ore', 'brine', 'd', 'rel']
    return dict(zip(names, sd, strict=True))


def calendar(z, n):
    W, T, M = z['W'], z['T'], z['M']
    k, obs = (n+20)*4, []
    state = np.zeros((k, len(T)))
    for j in range(n+20):
        state = state@T.T
        state[4*j:4*j+4] += W.T
        if j >= 20:
            obs.append(state@M.T)
    x = np.stack(obs)
    g = x[1:]-x[:-1]
    cells = [x[1:, :, 5]-x[:-1, :, 6], x[1:, :, 6]-x[:-1, :, -1], x[1:, :, -1]-x[1:, :, 6],
             g[:, :, 4], g[:, :, 8], g[:, :, 0]-g[:, :, 3], g[:, :, 1]-g[:, :, 2], g[:, :, 11], g[:, :, 10]]
    if n == 17 and len(M) == 23:
        cells.extend([g[:, :, 17], g[:, :, 8]-g[:, :, 17]])
    a = np.stack(cells, axis=-1)
    sigma = np.sqrt(((a-a.mean(axis=0))**2).sum((0, 1))/(n-2))
    response = a[0, 84:88].T.copy()
    for j in range(n-1):
        k = 84+4*j
        close(response, a[j, k:k+4].T)
        a[j, k:k+4] = 0.
    nuisance = np.einsum('tki,tkj->ij', a, a)/(n-1)
    return response, nuisance, sigma


SIGN = np.array(list(product((-1., 1.), repeat=3)))
PAIRS = np.array(list(combinations(range(8), 2)))
DIFF = SIGN[PAIRS[:, 0]]-SIGN[PAIRS[:, 1]]


def brute(loading, omega):
    # Mahalanobis distances in observed units without triangular whitening.
    gram = loading.T@np.linalg.solve(omega, loading)
    responses = SIGN@loading.T
    gaps = responses[PAIRS[:, 0]]-responses[PAIRS[:, 1]]
    dist = np.sqrt(np.sum(np.linalg.solve(omega, gaps.T).T*gaps, axis=1))/2
    delta = [dist[DIFF[:, k] != 0].min() for k in range(3)]
    norms = np.sqrt(gram.diagonal())
    cos = gram/np.outer(norms, norms)
    if np.min(np.linalg.eigvalsh(omega)) <= 0:
        raise ValueError('Noise must be positive')
    eig, basis = np.linalg.eigh(omega)
    whitened = ((basis.T@loading).T/np.sqrt(eig)).T
    sv = np.linalg.svd(whitened, compute_uv=False)
    residual = []
    for k in range(3):
        cols = np.delete(whitened, k, axis=1)
        q, d, _ = np.linalg.svd(cols, full_matrices=False)
        q = q[:, d > d.max()*1.e-10]
        residual.append(np.linalg.norm(whitened[:, k]-q@q.T@whitened[:, k]))
    return [cos[0, 1], cos[0, 2], cos[1, 2], *delta, min(delta[:2]), *residual,
            sv[0], sv[1], sv[2] if len(sv)>2 else 0.]


def local(study, policies, dest):
    cert = m.check(read(dest/'audit.json'))
    if m.OUT.exists():
        require(cert == read(m.OUT), 'Same artifact')
    inputs = rows(dest/'comparisons.csv', cert['local_sha256']['comparisons.csv'])
    indexed = {(int(t['ix']), int(t['n']), t['set'], t['state'], t['noise']): t for t in inputs}
    require(len(indexed) == len(inputs) == cert['rows'], 'All cells')
    reference = rows(dest/'single.csv', cert['local_sha256']['single.csv'])
    scale = {n: historical(study, n) for n in [17, 22, 26]}
    count = 0
    for r in cert['cases']:
        if not r['ok']:
            continue
        i = r['ix']
        path = policies/f's{i:02}.npz'
        require(digest(path) == r['artifact'], 'Case hash')
        with np.load(path, allow_pickle=False) as f:
            z = dict(f)
        for n in scale:
            h, prior, precision = calendar(z, n)
            labels, first, inherited = m.regime(z, n)
            v, w = m.inherited(z, n, first, inherited)
            close(h, first)
            close(v, prior)
            close(w, precision)
            unit = dict(scale[n], c=precision[7], plan=precision[8])
            for name, extra in m.P['series'].items():
                keys = ['spot', 'front', *extra]
                if not set(keys) <= set(labels):
                    continue
                ids = [labels.index(k) for k in keys]
                sd = np.array([unit[k] for k in keys])
                for state in ('known', 'unobserved'):
                    for scenario, factor in [('low', .05), ('base', .25), ('high', .5), ('shared', .25)]:
                        omega = np.diag((sd*factor)**2)
                        if scenario == 'shared':
                            omega[1, 0] = omega[0, 1] = .25*sd[0]*sd[1]*factor**2
                            if 's' in keys:
                                omega[1, 2] = omega[2, 1] = -.5*sd[1]*sd[2]*factor**2
                        if state == 'unobserved':
                            omega += prior[np.ix_(ids, ids)]
                        target = brute(h[ids, :3], omega)
                        y = indexed[i, n, name, state, scenario]
                        columns = ('cos','cos_db','cos_cb','d_d','d_c','d_b','d','r_d','r_c','r_b',
                                   'largest','middle','smallest')
                        close(target, [float(y[k]) for k in columns])
                        count += 1
        if i % 14 == 13:
            print('Audited cases and sets', i+1, count, flush=True)
    checked = 0
    for a in reference:
        ix, n, state, noise = int(a['ix']), int(a['n']), a['state'], a['noise']
        pool = {k: float(indexed[ix, n, k, state, noise]['d']) for k in m.P['singlet']
                if (ix, n, k, state, noise) in indexed}
        best = max(pool.values())
        require(set(a['best'].split(',')) == {k for k, y in pool.items() if abs(y-best) <= 1.e-10},
                'Most informative additional series')
        checked += 1
    require(count == cert['rows'] and checked == len(cert['primary'])*24, 'Complete comparisons')


class AngleChecks(unittest.TestCase):
    def test_geometry(self):
        rng = np.random.default_rng(1)
        for k in (2, 3, 4, 5):
            h = rng.normal(size=(k, 3))
            y = m.diagnostics(h)
            close(brute(h, np.eye(k)), [y[z] for z in ('cos','cos_db','cos_cb','d_d','d_c','d_b','d',
                                                       'r_d','r_c','r_b','largest','middle','smallest')])
            self.assertEqual(y['rank'], min(k, 3))

    def test_binary_and_continuous(self):
        # Exact finite signs can distinguish two columns even if their directions coincide.
        h = np.array([[1., 3., 0.], [0., 0., 1.]])
        y = m.diagnostics(h)
        self.assertAlmostEqual(y['r_d'], 0.)
        self.assertAlmostEqual(y['d_d'], 1.)
        h[0, 1] = 1.
        self.assertAlmostEqual(m.diagnostics(h)['d'], 0.)

    def test_units(self):
        h = np.arange(12).reshape(3, 4)
        v = np.array([[2., 1., 0.], [1., 3., 0.], [0., 0., 1.]])
        keys = ['spot', 'front', 's']
        d = np.array([1., 100., 12.])
        a = m.whiten(keys, h, v, dict.fromkeys(keys, 1.), 'shared', False)
        b = m.whiten(keys, h*d[:, None], v*np.outer(d, d), dict(zip(keys, d)), 'shared', False)
        close(a, b)

    def test_public(self):
        v = m.check(read(m.OUT))
        self.assertEqual(len(v['primary']), 56)
        self.assertEqual(v['rows'], 14336)


if __name__ == '__main__':
    flags = argparse.ArgumentParser()
    flags.add_argument('--local', nargs=3, type=Path, required=True)
    local(*flags.parse_args().local)
