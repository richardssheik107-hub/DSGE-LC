"""Synthetic one-root #828 tests, with no reads of private panels."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import dispatch_industry_third as src
from tests.test_lc_dispatch_v2_book_rows import Toy


def archive(t):
    book, _ = src.rows.extract(t, t.X, t.V, 2)
    return np.column_stack([book[k] for k in src.rows.BOOK])


class ThirdTests(unittest.TestCase):
    def test_full_tree_and_no_terminal_third(self):
        for side in (-1, 1):
            t = Toy(side)
            b = archive(t)
            r = src.evaluate(t, t.X, t.V, b)
            self.assertEqual(r['u'].shape, (9, 8))
            self.assertEqual(r['errors'].shape, (9, len(src.ERRORS)))
            self.assertTrue(r['eligible'].all() and (r['slack'] > 0.).all())
            self.assertFalse(r['invalid'].any() or r['old_out'].any() or r['out'].any())
            self.assertLess(r['errors'].max(), src.EPS)
            self.assertTrue(all(r[k].shape == (9, 3) for k in ('gains','vertex','margin','d3')))
            assert_allclose(r['J'], [2.2]+[2.3]*8)
            assert_allclose(r['risk']+r['jensen'], r['u'].mean(1), atol=1.e-13)
            H = b[:, src.rows.BOOK.index('H')]
            F = b[:, src.rows.BOOK.index('F')]
            assert_allclose(r['u']+r['a'][:, None], np.log(H[1:]/F[1:]).reshape(9, 8))
            t.V[4][:, 5] += .2
            after = src.evaluate(t, t.X, t.V, b)
            for k in r:
                assert_array_equal(after[k], r[k])

    def test_third_can_fail_when_old_portfolio_passes(self):
        t = Toy()
        # Shift F3 by the *previous* sign, changing H2 but not its within-
        # parent dispersion. Only the first level-1 parent's J is affected.
        F3 = np.exp(t.V[3][:, 5])
        F3[:64] += np.repeat(.6*t.X[2][:8, 0], 8)
        t.V[3][:, 5] = np.log(F3)
        r = src.evaluate(t, t.X, t.V, archive(t))
        self.assertFalse(r['old_out'].any() or r['invalid'].any())
        assert_array_equal(np.flatnonzero(r['out'].any(1)), [1])
        assert_allclose(r['d3'][1], [-.12, .12, 0.], atol=1.e-13)
        assert_allclose(r['margin'][1], [-.08, -.08, 0.], atol=1.e-13)
        assert_allclose(r['gains'][1], [.08, .08, 0.], atol=1.e-13)
        assert_allclose(r['vertex'], t.volume*r['gains'], atol=1.e-13)

    def test_original_failure_and_discrepancy_preserved(self):
        t = Toy(slope=2.)
        b = archive(t)
        r = src.evaluate(t, t.X, t.V, b)
        assert_array_equal(r['old_out'], [False]+[True]*8)
        self.assertFalse(r['invalid'].any())
        b[1, src.rows.BOOK.index('eligible_F')] = 0.
        b[-1, src.rows.BOOK.index('H')] += 1.e-5
        r = src.evaluate(t, t.X, t.V, b)
        assert_array_equal(np.flatnonzero(~r['eligible']), [0, 1])
        assert_array_equal(np.flatnonzero(r['invalid']), [0, 1, 8])

    def test_nonuniform_finance_tilt_and_constant_spread(self):
        F1 = np.array([[1., 2.], [2., 3.]])
        H1 = np.array([[2., 3.], [4., 6.]])
        w = np.array([[.8, .2], [.1, .9]])
        H, J = ((x*w).sum(1) for x in (F1, H1))
        a, e = src._revaluation(F1, H1, H, J, w)
        self.assertLess(max(x.max() for x in e.values()), src.EPS)
        self.assertGreater(abs(a['risk'][0]), 1.e-3)
        self.assertGreater(abs(a['jensen'][0]), 1.e-3)
        assert_allclose(a['u'][1], 0., atol=1.e-14)
        assert_allclose(a['u'].mean(1), a['risk']+a['jensen'], atol=1.e-13)
        _, bad = src._revaluation(F1, H1, H, 2*J, w)
        self.assertGreater(min(bad[k][1] for k in ('bracket', 'constant', 'tilt')), .1)

    def test_vertices_include_old_reward_and_all_signed_axes(self):
        d1 = np.array([[2., -1., .2]])
        d2 = np.array([[1., 3., .1]])
        d3 = np.array([[-.5, 2., -4.]])
        h = np.array([[-.3, .3, 0.]])
        g, v, err = src._vertices(d1, d2, d3, h, .3)
        assert_allclose(g, [[4., 4., 4.]])
        assert_allclose(v, .3*g)
        self.assertLess(err.max(), src.EPS)

    def test_wrong_probability_or_unpriced_branch_rejected(self):
        t = Toy()
        b = archive(t)
        t.m.prob[0] += .01
        with self.assertRaises(ValueError):
            src.evaluate(t, t.X, t.V, b)
        x = np.ones((1, 2))
        with self.assertRaises(ValueError):
            src._revaluation(x, x, np.ones(1), np.zeros(1), x)


if __name__ == '__main__':
    unittest.main()
