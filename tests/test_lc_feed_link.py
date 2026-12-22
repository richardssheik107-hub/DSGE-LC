"""Independent checks of mixed news responses, active mixtures and omitted directions."""
import copy
import unittest

import numpy as np
from scipy.linalg import cholesky, eigvalsh, solve_triangular

from scripts.lc_evidence import feed_link as link
from scripts.lc_evidence.record import read


def joint_path(a, vec, group):
    """Load one signed demand/cost/staging message into a stacked 69-month system."""
    m, j = a.m, link.st.derivatives(a)
    d = np.zeros((69, len(group), 2))
    for k, i in enumerate(group):
        lo, n = link.st.SC[i]
        d[lo:lo+n, k, 0] = vec[k, 2]*.01
    d[1:, :, 1] = d[:-1, :, 0]
    b = np.zeros((69, len(group), a.width))
    b[0, :, :2] = vec[:, :2]*np.array(m.p.shock_scales[:2])/m.scale[:2]
    b[1:, :, :m.ns] = d[:-1] @ j['td'].T
    b[:-1, :, m.ns:] = -(d[:-1] @ j['fd'].T + d[1:] @ j['fdp'].T)
    v = a.factor(68).solve(b.transpose(0, 2, 1).reshape(-1, len(group)))
    v = v.reshape(69, a.width, len(group)).transpose(0, 2, 1)
    y = np.concatenate((v, d), axis=2) @ j['obs'].T
    # Remove inherited transfers by annuitizing wealth, independently of the
    # policy Jacobian used by the main code. No division by the surprise.
    price = y[0, :, 0]*m.c0.spot
    gamma = -np.array(m.p.gamma[1:])
    annuity = gamma*(1.-m.p.beta)/m.c0.consumption[1:]
    base = v[0, :, m.ns+8:m.ns+11]*gamma - price[:, None]*a.hedge*annuity
    common = (base/annuity).sum(1)/(1./annuity).sum()
    book = price[:, None]*(common[:, None]-base)/(annuity*m.c0.q)
    return y, np.c_[book, price**2]


def products(y, dates):
    """Convolve a single impulse with all possible arrival dates."""
    lo, hi = dates
    p, q, s, f, rock, mica = (y[:, :, k] for k in [0, 1, 2, 4, 10, 11])
    dp, dq, ds, dr = np.diff(np.stack([p, q, s, mica-rock]), axis=1, prepend=0.)
    x = np.stack((dp, dq, ds, f-p, dp, dp, dr))
    # Explicit shift zero-fills future news in current variables. The next
    # price change may itself be affected by a new arrival at the next date.
    panel = np.zeros((7, hi-lo, 69, y.shape[1]))
    for k, offset in enumerate((0, 0, 0, 0, 1, -1, 0)):
        for j, t in enumerate(range(lo+offset, hi+offset)):
            panel[k, j, :t+1] = x[k, t::-1]
    panel -= panel.mean(1, keepdims=True)
    pairs = [(i, i) for i in range(7)] + [(0, 1), (0, 2), (0, 3), (4, 3),
                                          (5, 1), (1, 2), (0, 6), (1, 6)]
    return np.stack([(panel[i]*panel[j]).sum((0, 1))/(hi-lo-1) for i, j in pairs], axis=1)


def direct(key, rec):
    # Six independent quadratic constraints plus a mixed direction per calendar.
    vec = np.tile(np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                            [1., -.4, 0.], [0., .75, 2.], [1., 0., -.5],
                            [-.3, .2, .4]]), (16, 1))
    group = np.repeat(np.arange(16), 7)
    a = link.fr.fa.Access(*link.fr.CASES[key])
    y, finance = joint_path(a, vec, group)

    def compare(forms, actual):
        predicted = np.einsum('ij,ikjl,il->ik', vec, np.array(forms)[group], vec)
        np.testing.assert_allclose(predicted, actual, rtol=1.e-8, atol=1.e-13)
    compare(rec['price_load'], finance)
    for w, dates in link.qa.PERIODS.items():
        compare(rec['windows'][w]['forms'], products(y, dates))


def check_solution(ref, G, H, moments, finance, t, cap):
    """Raw variable primal. Lower bound via generalized eigenvalues without whitening."""
    sol = ref['solution']
    n = len(moments)
    x = np.array([sol['x'].get(str(i), 0.) for i in range(n+len(ref['active']))])
    np.testing.assert_allclose(x.sum(), 1., atol=link.ff.PLAN['tol'], rtol=0.)
    np.testing.assert_array_less(-1.e-16, x.min())
    a = x[:n]/moments[:, 0]
    obs = a @ moments
    risk = a @ finance
    for (k, row), w in zip(ref['active'], x[n:], strict=True):
        price = G[k, 0]
        direction = solve_triangular(cholesky(price), row)
        np.testing.assert_allclose(direction @ price @ direction, 1., rtol=0., atol=1.e-9)
        obs += w*(direction @ G[k] @ direction)
        risk += w*(direction @ H[k] @ direction)
    indices = [1, 7, 6, 8, 9, 12]
    norms = np.sqrt([t[1]**2, t[1], t[6]**2, t[2], t[3], t[1]*t[2]])
    error = abs((obs[indices]/obs[0]-t[indices])/norms).max()
    np.testing.assert_allclose(error, sol['value'], atol=2.e-8, rtol=0.)
    np.testing.assert_allclose(obs[0], 1., atol=link.ff.PLAN['tol'], rtol=0.)
    np.testing.assert_allclose(risk[:3].sum(), 0., atol=1.e-10)
    np.testing.assert_array_less(1.e-9, risk[3])
    if cap is not None:
        np.testing.assert_array_less(abs(risk[:3]).max()/risk[3], cap+2.e-8)
    # Price all base columns and all linear combinations in their original units.
    alpha = np.maximum(-np.array(sol['u']), 0.)
    alpha /= max(1., alpha[:12].sum())
    h = np.zeros(4)
    if cap is not None:
        h[:3] = alpha[12:15]-alpha[15:]
        h[3] = -cap*alpha[12:].sum()
    c = np.zeros(15)
    c[indices] = (alpha[:6]-alpha[6:12])/norms
    c[0] = -(t @ c)
    base = (moments@c+finance@h)/moments[:, 0]
    M = np.einsum('ijkm,j->ikm', G, c) + np.einsum('ijkm,j->ikm', H, h)
    lower = min([base.min()]+[eigvalsh(m, g[0])[0] for m, g in zip(M, G, strict=True)])
    lower = max(0., float(lower))
    np.testing.assert_allclose(ref['lower'], lower, rtol=0., atol=1.e-9)
    # Form an additional strictly capacity-feasible numerical witness. The
    # saved measure is unchanged. Add just enough of the safest separate
    # arrival to offset floating point slack and renormalize by spot variation.
    extra = 0.
    if cap is not None:
        spare = (cap*finance[:, 3]-abs(finance[:, :3]).max(1))/moments[:, 0]
        j = np.argmax(spare)
        np.testing.assert_array_less(0., spare[j])
        need = abs(risk[:3]).max()-cap*risk[3]
        extra = max(0., (need+1.e-14)/spare[j])
        obs += extra*moments[j]/moments[j, 0]
        risk += extra*finance[j]/moments[j, 0]
        np.testing.assert_array_less(abs(risk[:3]).max(), cap*risk[3])
    feasible = abs((obs[indices]/obs[0]-t[indices])/norms).max()
    return feasible-lower, risk[3]/obs[0], extra


def audit(v):
    ff = link.ff
    front, stage = read(ff.OUT)['cases'], read(link.st.OUT)['cases']
    stock, src, limits = ff.sources()
    gaps, variance, moves = [], [], []
    for key, item in v['cases'].items():
        a, b = front[key], stage[key]
        finance = np.vstack([np.array(a['H'] + [a['r']]).T, np.array(b['H'] + [b['r']]).T])
        for w, result in item['windows'].items():
            first = src['cases'][key]['windows'][w]['moments']
            moments = np.vstack([first, b['windows'][w]['moments']])
            for tag, block in result['results'].items():
                survey, limit = tag.split('/')
                t = np.asarray(stock['sessions'][w][survey][-1])
                for mode, cols in [('demand', [0, 2]), ('cost', [1, 2]), ('both', [0, 1, 2])]:
                    G = np.array(result['forms'])[:, :, cols][:, :, :, cols]
                    H = np.array(item['price_load'])[:, :, cols][:, :, :, cols]
                    gap, var, delta = check_solution(block[mode], G, H, moments, finance, t, limits[limit])
                    gaps.append(gap)
                    variance.append(var)
                    moves.append(delta)
    return np.array(gaps), np.array(variance), np.array(moves)


class SharedRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = link.validate(read(link.OUT))

    def test_stacked_real_responses(self):
        for key in ('214_buffer_peak_4_joint_direct', 'same_all_peak_1_plants_buffer'):
            direct(key, self.v['cases'][key])

    def test_full_generalized_price_check(self):
        gaps, surprise, extra = audit(self.v)
        self.assertEqual(len(gaps), 384)
        self.assertGreater(gaps.min(), -1.e-9)
        self.assertLess(gaps.max(), 3.e-7)
        self.assertGreater(surprise.min(), 1.e-2)
        self.assertLess(extra.max(), 1.e-8)

    def test_off_diagonal_is_needed(self):
        # The individual coordinate columns all cost 1, but one correlated
        # direction (1,1)/sqrt(2) attains 1/4, the smallest eigenvalue.
        M = np.array([[1., -.75], [-.75, 1.]])
        forms = np.tile(np.array([M, -M])[None], (16, 1, 1, 1))
        p = (np.array([0., 1.]), np.array([[1., -1.], [-1., -1.]]), np.zeros(2),
             np.array([[1., 0.]]), np.ones(1), forms)
        sol = link.solve(p)
        self.assertAlmostEqual(sol['solution']['value'], .25)
        self.assertAlmostEqual(sol['lower'], .25)
        self.assertGreater(sol['steps'], 1)
        changed = copy.deepcopy(sol)
        changed['lower'] += .1
        with self.assertRaises(ValueError):
            link.solve(p, changed)

    def test_degenerate_spot_rejected(self):
        g = np.zeros((16, 15, 3, 3))
        h = np.zeros((16, 4, 3, 3))
        g[:, 0] = np.ones((3, 3))
        with self.assertRaises(ValueError):
            link.pricing(g, h, np.ones(15), [0, 2], None)


if __name__ == '__main__':
    unittest.main()
