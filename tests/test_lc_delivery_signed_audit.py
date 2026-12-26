"""Portable checks of #515 indexing and audit coverage, without licensed solutions."""

from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from model.dsge.parameters import Parameters
from scripts.lc_evidence import delivery_signed_audit as signed
from scripts.lc_evidence.record import read


def fixture():
    """A deterministic transition stub with the original half-payment scales."""
    timing = signed.ck.timed.timed.alt
    i, scheme, family = timing.CASES[3]
    _, _, price, proxy = timing.sc.CASES[i]
    demand = timing.loading(proxy, scheme, family)
    cost = timing.sc.cost
    material = read(cost.OUT)['settings'][price]['sigma']
    primitive = (demand, material, *Parameters().shock_scales[2:])
    p = Parameters(shock_scales=(.5 * demand, *primitive[1:]))
    center = np.zeros(27)
    center[[5, 19]] = .3
    m = SimpleNamespace(p=p, ns=27, nu=26, npositive=24, primitive=primitive,
                        now=.5, later=.5, end=0., loss=p.inventory_survival,
                        eps=np.array(list(product((-1., 1.), repeat=4))),
                        prob=np.full(16, 1 / 16), center=center,
                        c0=SimpleNamespace(commitment=.3, q=1.),
                        ded=.4, usable=1., A=1., tau=1., e=.1)

    def move(x, _):
        y = np.repeat(x[:, None, :], 8, axis=1)
        y[:, :, :4] *= p.shock_persistence
        y[:, :, 0] += (x[:, 0] - x[:, 23] + x[:, 24])[:, None]
        y[:, :, 23] = y[:, :, 0]
        y[:, :, :4] += m.eps[1::2] * p.shock_scales
        return y

    return SimpleNamespace(ix=3, id=6, mode='free', closure='worker', extra=False,
                           consumption=9, ns=27, nu=32, m=m, lam=1., h=np.zeros(3),
                           prob=np.full(8, 1 / 8), policy=np.zeros((32, 27)), center=center,
                           s=center.copy(), allocation=lambda x, u: None, move=move,
                           measure=lambda x, v: {'limit': 0.})


class SignedAudit(unittest.TestCase):
    def setUp(self):
        self.t = fixture()
        self.original = self.t.s
        self.cover = 1.
        self.v = [np.zeros((8**j, 32)) for j in range(6)]
        self.t.s = signed.a.root(self.t, self.cover, 9, 1.)
        self.x = signed.a.b.states(self.t, self.v)
        self.t.s = self.original

    def stub_equations(self):
        # These stand-ins count visits and convey deliberate failures. They
        # certify only the traversal, never a solved model or its equations.
        self.visits = []

        def controls(t, x, u):
            return None, {}, {'capacity': 1.}

        def parent(t, x, decision, child, controls, terminal):
            self.assertEqual(child.shape, (8 * len(x), 27))
            self.assertEqual(controls.shape, (8 * len(x), 32))
            self.visits.append((len(x), terminal))
            return {'raw': 0., 'scaled': 0.}, {'margin': 1.}

        def leaf(t, x, u, decision):
            return {'leaf_complement': float(abs(u[:, 0]).max())}

        def margins(t, x, v):
            return [dict(month=j, n=len(u), over=0, nonpositive=0) for j, u in enumerate(v)]

        for obj, name, callback in ((signed.ck.credit, 'controls', controls),
                                    (signed.ck, 'parent', parent),
                                    (signed.ck.combined, 'leaf', leaf),
                                    (signed.a.s.d, 'margins', margins)):
            stub = patch.object(obj, name, callback)
            stub.start()
            self.addCleanup(stub.stop)

    def test_original_inputs_and_all_sixteen_roots(self):
        self.assertEqual((signed.a.H, signed.H), (4, 5))
        self.assertTrue(set(signed.a.FILES).issubset(signed.FILES))
        self.assertIn(signed.a.DOC, signed.FILES)
        for k in range(16):
            actual = signed._opening(self.t, self.cover, k)
            np.testing.assert_allclose(actual, signed.a.root(self.t, self.cover, k, 1.),
                                       atol=1.e-11, rtol=0.)
        self.t.m.primitive = (*self.t.m.primitive[:2], .02, .01)
        with self.assertRaises(ValueError):
            signed._opening(self.t, self.cover, 9)

    def test_fixed_order_requires_innovations_instead_of_state_signs(self):
        self.assertTrue(np.all(self.x[1][:4, 0] > 0.))
        self.assertLess(signed._innovation_error(self.t.m, self.x[0], self.x[1]), 1.e-11)
        self.t.m.eps[[1, 3]] = self.t.m.eps[[3, 1]]
        with self.assertRaises(ValueError):
            signed._opening(self.t, self.cover, 9)

    def test_both_signs_and_complete_dynamic_visits(self):
        self.stub_equations()
        result = signed.test(self.t, self.x, self.v, self.cover, 9)
        self.assertIs(self.t.s, self.original)
        self.assertEqual([r['sign'] for r in result], [9, 8])
        for row in result:
            self.assertTrue(row['passed'])
            self.assertEqual(set(row), {'sign', 'scan', 'limit', 'passed', 'margins'})
            self.assertEqual(set(row['scan']), {'failed', 'bad', 'raw', 'scaled',
                                                'minimum', 'initial', 'branches'})
            self.assertEqual(row['scan']['branches'], 74896)
        self.assertEqual(sum(n for n, last in self.visits), 2 * 4681)
        self.assertEqual(sum(n for n, last in self.visits if last), 2 * 4096)

    def test_terminal_last_cell_and_negative_twin_failure(self):
        self.stub_equations()
        self.v[-1][-1, 0] = 1.e-4
        result = signed.test(self.t, self.x, self.v, self.cover, 9)
        for row in result:
            self.assertFalse(row['passed'])
            self.assertIn('leaf_complement', row['scan']['failed'])
        self.v[-1][-1, 0] = 0.
        self.t.measure = lambda x, v: {'limit': 1.e-4 if x[0][0, 3] < 0 else 0.}
        result = signed.test(self.t, self.x, self.v, self.cover, 9)
        self.assertEqual([r['passed'] for r in result], [True, False])
        self.assertIs(self.t.s, self.original)

    def test_last_parent_permutation_and_inventory_error(self):
        self.stub_equations()
        self.x[-1][[-1, -2]] = self.x[-1][[-2, -1]]
        self.t.s = self.x[0][0].copy()
        scan = signed.audit(self.t, self.x, self.v, self.cover + .1, 9)
        self.assertEqual(set(scan['failed']), {'initial', 'shock'})

    def test_bad_depth_index_and_nonfinite_witness(self):
        for index in (-1, 0, 8, 16, True, 1.):
            with self.assertRaises(ValueError):
                signed.test(self.t, self.x, self.v, self.cover, index)
        with self.assertRaises(ValueError):
            signed.test(self.t, self.x[:-1], self.v[:-1], self.cover, 9)
        self.v[-1][-1, -1] = np.nan
        with self.assertRaises(ValueError):
            signed.test(self.t, self.x, self.v, self.cover, 9)
        self.assertIs(self.t.s, self.original)

    def test_state_restored_even_when_second_audit_raises(self):
        self.stub_equations()

        def measure(x, v):
            if x[0][0, 3] < 0:
                raise ArithmeticError('negative twin')
            return {'limit': 0.}

        self.t.measure = measure
        with self.assertRaisesRegex(ArithmeticError, 'negative twin'):
            signed.test(self.t, self.x, self.v, self.cover, 9)
        self.assertIs(self.t.s, self.original)


if __name__ == '__main__':
    unittest.main()
