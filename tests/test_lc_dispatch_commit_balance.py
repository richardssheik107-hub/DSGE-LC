import unittest
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import OptimizeWarning

from scripts.lc_evidence import dispatch_commit_balance as c


def block(shape):
    level = np.ones(shape)
    own = level[..., None]*np.array([.4, .4, 0.])
    ore = level[..., None]*np.array([.2, .2])
    # I=.99*.1+1-.4-.599 and S=.99*.2+1-.399-.599.
    return dict(w=level/8, q=level, free=.1*level, stock=.2*level, prev_stock=.2*level,
                free_floor=.1*level, batch=.4*level, toll=.2*level, flex=.599*level,
                picked=.399*level, slots=own.copy(), own=own, installed=own+[.2, .2, 0.],
                ore=ore, ore_floor=ore.copy())


def observation(h=1., h2=1., stock=.2, end=.2):
    point = np.array([1., 1., .2, stock, 1., end, h, h2])
    return point, point.copy()


def feasible(mat, *extra):
    with catch_warnings():
        filterwarnings('ignore', message='Unrecognized options detected.*threads.*',
                       category=OptimizeWarning)
        return c.pair.check(np.vstack((mat['rows'], *extra)))


class CommitBalance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from scipy.optimize._highspy._core import _Highs
        except ImportError:
            return
        reset = getattr(_Highs, 'resetGlobalScheduler', None)
        if reset is not None:
            reset(True)
            cls.addClassCleanup(reset, True)

    def setUp(self):
        self.left, self.right = block((8,)), block((8, 8))
        self.s, self.t = 4, 3

    def make(self, cap='slots', **kw):
        return c.system(self.left, self.right, observation(**kw), cap, self.s, self.t)

    def test_original_rows_and_embedded_coordinates(self):
        mat = self.make()
        original = c.pair.system(self.left, self.right, observation(), 'slots', True, self.s)(self.t)
        head = mat['head']
        np.testing.assert_array_equal(head, np.eye(c.D)[[*range(14), -1]])
        np.testing.assert_array_equal(mat['rows'][:len(original)], original @ head)
        for k in ('q1', 'q2', 'v1', 'v2', 'f1', 'f2'):
            self.assertEqual(mat[k].shape, (8, c.D))
        np.testing.assert_array_equal(mat['q1'][self.s], head[5])
        np.testing.assert_array_equal(mat['q2'], head[6:14])
        np.testing.assert_array_equal(mat['v1'][self.s], head[1])
        np.testing.assert_array_equal(mat['v2'][self.t], head[2])

    def test_signed_inventory_changes_and_no_restoration(self):
        for diff in (-.05, .05):
            mat = self.make(stock=.2+diff, end=.2+.99*diff)
            x = np.r_[1., diff, .99*diff, .4, .4, 1., np.ones(8), np.ones(7),
                      .599*np.ones(7), .599*np.ones(7), 1.]
            self.assertLess((mat['rows'] @ x).max(), 1.e-12)
            self.assertAlmostEqual(mat['f1'][self.s] @ x, .599-diff)
            np.testing.assert_allclose(mat['f2'] @ x, .599)
            np.testing.assert_allclose(mat['v2'] @ x, .99*diff)

    def test_future_floor_distinguishes_first_siblings(self):
        self.right['free_floor'][:] = .01
        self.left['free_floor'][:] = .01/.99
        mat = self.make(stock=.15)
        unit = mat['head'][-1]
        # The chosen branch can cut its second shipments, its sibling cannot.
        self.assertTrue(feasible(mat))
        self.assertFalse(feasible(mat, .624*unit-mat['f1'][0]))
        self.assertFalse(feasible(mat, .599*unit-mat['f2'][0]))
        self.assertFalse(feasible(mat, mat['v2'][7]+.011*unit))
        self.assertTrue(feasible(mat, mat['v2'][7]+.009*unit))

    def test_real_mix_not_just_aggregate_extrema(self):
        w = np.arange(1, 9)/36
        self.left['w'] = w
        mat = self.make('installed')
        unit = mat['head'][-1]
        delta = np.zeros(8)
        delta[7] = .08
        q = mat['q1']-(1+delta[:, None])*unit
        self.assertFalse(feasible(mat, q, -q))
        adjusted = self.make('installed', h=1.+w @ delta)
        self.assertTrue(feasible(adjusted, q, -q))
        self.left['ore_floor'][7] = [.03, .04]
        self.right['ore_floor'][7, 0] = [.03, .04]
        limited = self.make('installed', h=1.+w @ delta)
        self.assertFalse(feasible(limited, q, -q))

    def test_second_plan_and_nonnegative_shipments(self):
        self.assertFalse(feasible(self.make(h2=1.02)))
        mat = self.make('installed', h2=1.02)
        self.assertTrue(feasible(mat))
        for field, index in [('f1', 0), ('f1', self.s), ('f2', 0), ('f2', self.t)]:
            self.assertFalse(feasible(mat, mat[field][index]+.01*mat['head'][-1]))
        self.assertRaises(ValueError, c.system, self.left, self.right, observation(), 'slots', -1, 4)


if __name__ == '__main__':
    unittest.main()
