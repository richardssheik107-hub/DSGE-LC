"""Test rolled marks and settlement prices without using a private archive."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_industry_roll_anchor as src
from tests.test_lc_dispatch_v2_book_rows import Toy


def fixture():
    t = Toy()
    t.ns = 27
    t.move = lambda x,z: t.successors(x,z)[:, 1::2]
    starts = [t.s.copy(), t.s.copy()]
    starts[1][3] *= -1.
    return t, starts


def audit(t, starts, *levels):
    return src._audit_layers(t, t.X, t.V, starts, 1, levels)


class RollAnchorTests(unittest.TestCase):
    def test_both_root_signs_and_unchanged_terminal_horizon(self):
        t, starts = fixture()
        old = t.s
        with patch.object(src.ref.original, 'freeze', return_value={'starts': starts}):
            one = src.audit(t, t.X, t.V, {'sign': 1}, 1)
        out = audit(t, starts, 1, 2)
        self.assertIs(t.s, old)
        assert_allclose(one['H1'], out[1]['H1'])
        for j, result in out.items():
            self.assertTrue(result['passed'])
            self.assertTrue(result['opening_eligible'].all())
            self.assertEqual(result['F2'].shape, (8**j, 8))
            assert_allclose(result['weights'], .125)
            assert_allclose(result['F2'], result['expected_F2'])
            assert_allclose(result['H1'], 2.+.1*(j+1))
            self.assertEqual(set(result['checks']['signs']), {0, 1})
            for check in result['checks']['signs'].values():
                self.assertEqual(check['next_count'], 8**(j+1))
                self.assertEqual(check['next_native_count'], 16*8**j)
                self.assertEqual(check['supported_count'], 8**(j+1))
        t.V[4][:, 5] = 50.
        t.V[4][:, 24:26] = 10.
        after = audit(t, starts, 2)[2]
        self.assertTrue(after['passed'])
        assert_allclose(after['H1'], out[2]['H1'], rtol=0., atol=0.)

    def test_financial_consumption_tilts_second_leg_and_nested_settlement(self):
        t, starts = fixture()
        unadjusted = t.allocation
        cash = (1.+.3*t.m.eps[1::2, 0])**-1
        weights = cash/cash.sum()
        center = weights@t.m.eps[1::2, 0]

        def allocate(x, v):
            u = v.copy()
            u[:, 10] = np.log(1.+.3*x[:, 0])
            u[:, 4] = np.log(x[:, 16]+.2*(x[:, 0]-center))
            return unadjusted(x, u)

        t.allocation = allocate
        t.X = src.ref.control.arrival.b.states(t, t.V)
        for j, result in audit(t, starts, 1, 2).items():
            self.assertTrue(result['passed'])
            assert_allclose(result['weights'], np.broadcast_to(weights, (8**j, 8)))
            assert_allclose(result['F2'], result['expected_F2'])
            assert_allclose(result['H1'], 2.+.1*(j+1)+.1*center)
            self.assertGreater(np.max(abs(result['H1']-result['F2'].mean(1))), .01)

    def test_existing_futures_need_interior_and_slack_on_every_child(self):
        t, starts = fixture()
        t.V[2][:, 31] = 1.
        unadjusted = t.allocation

        def allocate(x, v):
            z = unadjusted(x, v)
            z['next_bonds'][(v[:, 31] == 1.) & (x[:, 3] < 0.), 3] = -.01
            return z

        t.allocation = allocate
        result = audit(t, starts, 1)[1]
        self.assertFalse(result['passed'])
        self.assertTrue(result['opening_eligible'].all())
        self.assertTrue(all(c['next_slack'] < 0. for c in result['checks']['signs'].values()))
        assert_allclose(result['F2'], result['expected_F2'])

        t, starts = fixture()
        t.V[2][:, 24:26] = [0., -t.volume]
        t.X = src.ref.control.arrival.b.states(t, t.V)
        result = audit(t, starts, 1)[1]
        self.assertFalse(result['passed'])
        self.assertFalse(result['supported'].any())

    def test_quote_mismatch_and_wrong_archived_address(self):
        t, starts = fixture()
        t.V[4][0, 4] += .01
        result = audit(t, starts, 2)[2]
        self.assertFalse(result['passed'])
        self.assertEqual(np.count_nonzero(~result['supported']), 1)
        self.assertFalse(result['supported'][0, 0])

        t.X[4][0, 16] += .01
        with self.assertRaisesRegex(ValueError, 'Rebuilt original'):
            audit(t, starts, 2)


if __name__ == '__main__':
    unittest.main()
