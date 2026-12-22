"""Small independent fixtures for the joint plant and three-arrival model.
No published summaries, private archives, or order-six solves are needed.
"""
from copy import copy
from itertools import combinations_with_replacement, product
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import plant_queue_read as readout

joint, pq = readout.joint, readout.pq
ROUTES = ('sc', 'mica', 'salt')
KEY = '214_buffer_peak_4'
LINKS = dict(pq=('p', 'q'), ps=('p', 's'), qs=('q', 's'), now=('p', 'b'),
             future=('f', 'b'), lag=('lag', 'q'), relative=('p', 'mix'), relative_q=('q', 'mix'))


def initial(m):
    x = np.tile(m.base, (16, 1))
    x[:, :4] += m.eps * [.0025, .01, .01, .01]
    return x


def direct(m, x):
    """Ordinary monomials with no radix lookup or order homogenization."""
    z = (x - m.base) / m.widths
    k = x[6] + x[9:11] @ m.p.ramp_weights
    z[6] = (k - m.k0) * m.k0 / (k * m.widths[6])
    z[12:14] -= m.base[14:16] * (x[16] - m.base[16]) / m.widths[12:14]
    z = np.r_[z[:3], z[4:14], z[17:25], 1.]
    start = z[11:13].copy()
    dims = [np.array(list(combinations_with_replacement(range(22), i)))
            for i in range(1, len(m.real) + 1)]
    for step in range(4):
        terms = [z[t].prod(axis=1) for t in dims]
        y = m.positive_anchor * (1 + sum(b @ u for b, u in zip(m.real, terms, strict=True)))
        if step < 3:
            z[11:13] = start + (x[14:16] - m.base[14:16]) * (y[4] - x[16]) / m.widths[12:14]
    hedge = m.base[14:16] + sum(b @ u for b, u in zip(m.hedges, terms[:-1], strict=True))
    return np.r_[y, hedge, -sum(hedge)]


def activation(m, x, z, f, weights, j):
    """Differentiate each plant's total cost with its own and toll output held fixed."""
    k = ROUTES[j]
    a = z['a_' + k]
    own = z['q_' + k] - z['toll_' + k]
    d = m.ded * m.mix[j]
    free = m.shares[j] - d
    r0 = m.c0.q / m.A
    mc = m.p.alpha_q * r0 ** m.b
    own_mc = own / (a * free)
    toll_mc = z['toll_' + k] / (a * d)
    level = mc * r0 / (1 + m.b) - mc * r0
    level += (free * m.slopes[j] * (r0**2 - own_mc**2)
              + d * mc * m.b / r0 * (r0**2 - toll_mc**2)) / (2 * m.shares[j])
    K = x[:, 6] + x[:, 9:11] @ m.p.ramp_weights
    entry = level + m.cscale * (a / K)**(m.eta - 1) + m.chi * (a - x[:, 20+j]) / K
    next_cost = m.chi * (f['a_' + k].reshape(-1, 16) - a[:, None]) / f['capacity'].reshape(-1, 16)
    return entry - (weights * next_cost).mean(1)


def explicit(g, dates):
    """One separate history for every innovation date and source, then pool covariances."""
    t = np.arange(*dates)
    den = len(t) - 1
    variance, cells, cov = {}, {}, {}
    for name in LINKS:
        cells[name] = np.zeros((4, 4))
        cov[name] = 0.
    for start, source in np.ndindex(len(g), 4):
        x = np.zeros((len(g), 13))
        x[start:] = g[:len(g)-start, :13, source]
        u = np.diff(x, axis=0)
        a = dict(p=u[t-1, 0], q=u[t-1, 1], s=u[t-1, 2], b=x[t, 4]-x[t, 0],
                 f=u[t, 0], lag=u[t-2, 0], mix=u[t-1, 11]-u[t-1, 10])
        for name, val in a.items():
            variance[name] = variance.get(name, 0.) + np.var(val, ddof=1)
        for name, (i, j) in LINKS.items():
            cov[name] += np.cov(a[i], a[j])[0, 1]
            # Allocate with the second, raw leg as the timing reference.
            part = (a[i] - a[i].mean()) * a[j] / den
            for date, amount in zip(t, part, strict=True):
                if date >= start:
                    cells[name][min(date-start, 3), source] += amount
    for name, (i, j) in LINKS.items():
        norm = np.sqrt(variance[i] * variance[j])
        cov[name] /= norm
        cells[name] /= norm
    cov['gap'] = cov['now'] - cov['future']
    return cov, cells, {k: np.sqrt(v) for k, v in variance.items()}


class JointPlantFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = pq.engine(KEY)
        obj = cls.engine.Jets()
        cls.cases = {}
        wrapper = joint.pa.qp.frozen_class(cls.engine)
        for order in (2, 3):
            result = obj.extend()
            m = copy(obj.policy)
            m.real, m.hedges = list(m.real), list(m.hedges)
            cls.engine.prepare(m)
            cls.cases[order] = m, wrapper(m, False), result

    def test_radix_and_risk(self):
        e = self.engine
        e.check_keys(4)
        with self.assertRaises(ValueError):
            e.check_keys(8)
        for degree in (1, 2, 3, 4):
            exponents = list(combinations_with_replacement(range(22), degree))
            expected = [sum(8**j for j in term if j != 21) for term in exponents]
            np.testing.assert_array_equal(e.js.digits(degree), expected)
        # Degree seven is used by the last portfolio solve. Test the extreme
        # address without allocating the full set of degree-seven monomials.
        examples = np.array([[20]*7, [20]*6+[21], [0, 1, 2, 3, 19, 20, 21], [21]*7])
        np.testing.assert_array_equal(e.key(examples), [7*8**20, 6*8**20,
                                      1+8+64+512+8**19+8**20, 0])
        for degree, (m, f, result) in self.cases.items():
            self.assertEqual((m.ns, m.nu, m.npositive, len(m.real)), (25, 24, 22, degree))
            self.assertLess(max(result['wrong_parity'], result['portfolio_parity'],
                                result['linear_solve_error']), 1.e-11)
            for stack in (m.real, m.hedges):
                for n, row in enumerate(stack, 1):
                    odd = [t.count(21) % 2 == 1 for t in combinations_with_replacement(range(22), n)]
                    self.assertEqual(np.max(abs(row[:, odd])), 0.)
            self.assertGreater(abs(m.real[1][:, -1]).max(), 1.e-12)
            x = initial(m)[[0, 5, 12, 15]]
            for ix in ([1, 14, 8, 4], [14, 5, 9, 11]):
                x = m.successors(x, f(x))[np.arange(len(x)), ix]
            y, h, err = f.adjusted(x)
            self.assertLess(abs(err).max(), 1.e-12)
            np.testing.assert_allclose(np.c_[y, h], [direct(m, a) for a in x], atol=1.e-13, rtol=0.)

    def test_euler_and_all_branches(self):
        peaks = []
        for degree, (m, f, _) in self.cases.items():
            np.testing.assert_array_equal(m.eps, list(product((-1., 1.), repeat=4)))
            np.testing.assert_array_equal(m.prob, np.full(16, 1/16))
            x = initial(m)
            seen = []
            def record(points):
                seen.append(points.copy())
                return f(points)
            items = list(joint.audit(m, x, record))
            self.assertEqual([u.shape for u in seen], [(16, 25), (256, 25)])
            np.testing.assert_array_equal(seen[0], x)
            z = f(x)
            y = seen[1].reshape(16, 16, 25)
            eps = m.eps[:, 0] * .01
            np.testing.assert_allclose(y[:, :, 0], (.8*.25+.5)*eps[:, None]+.25*eps, atol=1.e-14)
            for j, k in enumerate(ROUTES):
                np.testing.assert_allclose(y[:, :, 20+j] - z['a_'+k][:, None], 0., atol=1.e-14)
            future = f(seen[1])
            price = future['spot'].reshape(16, 16)
            self.assertGreater(price.var(axis=1).min(), 0.)
            sdf = m.p.beta * (z['consumption'][:, None, :] /
                              future['consumption'].reshape(16, 16, 4)) ** m.p.gamma
            def raw(key):
                return np.array([a['raw'][key] for a in items])
            for j, label in enumerate(('I', 'D', 'F_subgradient'), 1):
                expected = ((price - z['forward'][:, None])*sdf[:, :, j]).mean(1)
                np.testing.assert_allclose(raw('E22.futures_'+label), expected, atol=1.e-13, rtol=0.)
            premium = price.mean(1) - z['forward']
            np.testing.assert_allclose([a['premium'] for a in items], premium, atol=1.e-13)
            np.testing.assert_allclose([a['basis'] for a in items], z['forward'] - z['spot'], atol=1.e-13)
            risk = ((price-price.mean(1, keepdims=True))*sdf[:, :, 3]).mean(1)/sdf[:, :, 3].mean(1)
            np.testing.assert_allclose(raw('E27.premium_decomposition_redundant_audit'),
                                       premium + risk, atol=1.e-13, rtol=0.)
            check = []
            for j, k in enumerate(ROUTES):
                v = activation(m, x, z, future, sdf[:, :, 1], j)
                np.testing.assert_allclose(raw('activation_'+k), v, atol=1.e-13, rtol=0.)
                check.append(v)
            np.testing.assert_allclose(raw('activation'), m.shares @ check, atol=1.e-13, rtol=0.)
            for key in ('known', 'third', 'arrival', 'innovation', 'six_cells', 'six_cells_next'):
                self.assertLess(abs(raw(key)).max(), 1.e-12)
            for item in items:
                self.assertGreater(item['floor'], 0)
                self.assertEqual(item['peak'], max(map(abs, item['raw'].values())))
            peaks.append(max(item['peak'] for item in items))
        # Both are low-order diagnostic fixtures. Neither passes the actual gate.
        self.assertLess(peaks[1], peaks[0] / 5)
        self.assertGreater(min(peaks), joint.PLAN['limit'])

    def test_path_and_date_distortion(self):
        m, f, _ = self.cases[3]
        tape = np.array([[15, 1, 4, 12, 7, 8], [0, 13, 6, 3, 8, 15]])
        signs = m.eps[tape]
        x = np.empty((*tape.shape, 25))
        x[:, 0] = initial(m)[tape[:, 0]]
        vals = {k: np.empty(tape.shape) for k in ['active', 'a_sc', 'a_mica', 'a_salt']}
        for t in range(tape.shape[1]):
            z = f(x[:, t])
            for k in vals:
                vals[k][:, t] = z[k]
            if t+1 < tape.shape[1]:
                x[:, t+1] = m.successors(x[:, t], z)[np.arange(2), tape[:, t+1]]
        a = np.stack([vals['a_'+k] for k in ROUTES], axis=-1)
        self.assertEqual(a.shape, (*tape.shape, 3))
        self.assertTrue(np.isfinite(a).all() and a.min() > 0.)
        np.testing.assert_allclose(a @ m.shares, vals['active'], atol=1.e-13, rtol=0.)
        self.assertLess(readout.states(m, x, signs, vals), 1.e-13)
        for t in range(1, tape.shape[1]):
            delta = x[:, t, 0] - .8*x[:, t-1, 0]
            old = 0. if t < 2 else .0025*signs[:, t-2, 0]
            np.testing.assert_allclose(delta, .0025*signs[:, t, 0]+.005*signs[:, t-1, 0]+old,
                                       atol=1.e-14, rtol=0.)
        for pos in [0, 1, 2, 3, 20, 21, 22, 23, 24]:
            for t in (0, 1, 2, 5):
                bad = x.copy()
                bad[0, t, pos] += 1.e-5
                with self.assertRaises(ValueError, msg=(t, pos)):
                    readout.states(m, bad, signs, vals)
        with self.assertRaises(ValueError):
            readout.states(m, x, signs, dict(vals, a_sc=np.roll(vals['a_sc'], 1, axis=1)))
        damaged = x[:, 1].copy()
        damaged[:, 23] += .0005
        for row in joint.audit(m, damaged, f):
            self.assertAlmostEqual(row['raw']['innovation'], .002, places=13)
        # Only one descendant is changed, independent of the current decision.
        original = m.successors
        def shifted(*args):
            v = original(*args)
            v[0, 15, 0] += .0001
            v[0, 14, 23] -= .0002
            v[0, 13, 24] += .0003
            v[0, 12, 21] -= .0004
            return v
        with patch.object(m, 'successors', shifted):
            first, other = list(joint.audit(m, x[:, 2], f))
        for key, value in [('arrival', .0001), ('known', .0002), ('third', .0003),
                           ('history_mica', .0004), ('E10_E12_E29_E30.transition_branch_15[0]', .0001)]:
            self.assertAlmostEqual(first['raw'][key], value, places=13)
            self.assertLess(abs(other['raw'][key]), 1.e-13)


class Interaction(unittest.TestCase):
    def test_designs_and_tapes(self):
        self.assertEqual(pq.SOLVE, ['same_all_peak_4', KEY])
        for key in pq.KEYS:
            for family, size in [('single', 21), ('plants', 23), ('stages', 23), ('joint', 25)]:
                m = readout.model(key, family)
                self.assertEqual(m.ns, size)
                self.assertAlmostEqual(m.kI*m.c0.q/m.c0.spot, int(key[-1]))
                direct_scale = .0025 if family in ('stages', 'joint') else .01
                self.assertEqual(m.p.shock_scales, (direct_scale, .01, .01, .01))
        matched = dict(joint.driver().tapes())
        self.assertEqual(list(matched), ['impact', 'matched', 'second'])
        for k, tape in readout.pc.ta.driver().tapes():
            np.testing.assert_array_equal(matched[k], tape)
        np.testing.assert_array_equal(matched['impact'].ravel(), np.arange(16))

    def test_by_source_age_and_double_difference(self):
        rng = np.random.default_rng(2026122325)
        series = {name: rng.normal(size=(69, 16, 4)) for name in readout.FAMILIES}
        for scope in ((53, 64), (53, 68)):
            values, expected = {}, {}
            for name, g in series.items():
                a = readout.contrast(g, scope)
                c, p, sd = explicit(g, scope)
                values[name] = a['cor']
                expected[name] = c
                for link in LINKS:
                    np.testing.assert_allclose(a['by_age'][link], p[link], atol=1.e-13, rtol=0.)
                    self.assertAlmostEqual(a['cor'][link], c[link], places=12)
                for k, v in sd.items():
                    self.assertAlmostEqual(a['sd'][k], v, places=11)
            interaction = readout.interaction(values)
            for k in (*LINKS, 'gap'):
                timed = expected['joint'][k] - expected['plants'][k]
                untimed = expected['stages'][k] - expected['single'][k]
                self.assertAlmostEqual(interaction[k], timed - untimed, places=12)
