import unittest

import numpy as np

from scripts.lc_evidence import dispatch_commit_release as release
from tests.test_lc_dispatch_commit_balance import block, feasible, observation


class CommitRelease(unittest.TestCase):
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
        self.a, self.b = block((8,)), block((8, 8))
        self.s, self.t = 4, 3

    def test_old_witness_embedding_and_signed_stocks(self):
        for s, t, delta in ((0, 7, -.05), (4, 3, .05), (7, 0, 0.)):
            obs = observation(stock=.2+delta, end=.2+.99*delta)
            old = release.previous.system(self.a, self.b, obs, 'slots', s, t)
            current = release.system(self.a, self.b, obs, 'slots', s, t)
            before = np.r_[1., delta, .99*delta, .4, .4, 1., np.ones(8), np.ones(7),
                           .599*np.ones(7), .599*np.ones(7), 1.]
            other = np.arange(8) != s
            after = np.r_[before[:-1], self.b['flex'][other].ravel(), 1.]
            np.testing.assert_array_equal(release.PREVIOUS @ after, before)
            self.assertLess((old['rows'] @ before).max(), 1.e-12)
            self.assertLess((current['rows'] @ after).max(), 1.e-12)
            for key in ('head', 'q1', 'f1', 'v1'):
                np.testing.assert_array_equal(current[key], old[key] @ release.PREVIOUS)
            for key in ('q2', 'f2', 'v2'):
                self.assertEqual(current[key].shape, (8, 8, 92))
                np.testing.assert_array_equal(current[key][s], old[key] @ release.PREVIOUS)
            np.testing.assert_allclose(current['v2'][other] @ after, 0., atol=1.e-12)

    def depleted(self):
        # Free stock path 0 -> .5 -> .01. Holding second shipments fixed
        # would wrongly force each other first Q to be at least .8898.
        self.a['prev_stock'][:] = .1
        self.a['free'][:] = .5
        self.a['stock'][:] = .6
        self.a['flex'][:] = .1
        self.a['free_floor'][:] = .01/.99
        self.b['prev_stock'][:] = .6
        self.b['free'][:] = self.b['free_floor'][:] = .01
        self.b['stock'][:] = .11
        self.b['flex'][:] = 1.085
        mid = np.array([1., 1., .1, .6, 1., .11, .65, 1.])
        return self.a, self.b, (mid, mid.copy()), 'slots', self.s, self.t

    def test_lower_shipments_release_old_first_plan_floor(self):
        args = self.depleted()
        frozen = self.a['free_floor'].copy()
        old = release.previous.system(*args)
        new = release.system(*args)
        np.testing.assert_array_equal(self.a['free_floor'], frozen)
        self.assertFalse(feasible(old))
        self.assertTrue(feasible(new))
        # Seven siblings reduce Q and pass the same negative stock shift
        # across all 56 second children. They release .396 less per child.
        x = np.r_[1., 0., 0., .4, .4, 1., np.ones(8), .6*np.ones(7),
                  .1*np.ones(7), 1.085*np.ones(7), .689*np.ones(56), 1.]
        self.assertLess((new['rows'] @ x).max(), 1.e-12)
        np.testing.assert_allclose(new['v2'] @ x, 0., atol=1.e-12)
        other = np.arange(8) != self.s
        np.testing.assert_allclose(new['v1'][other] @ x, -.4)
        np.testing.assert_allclose(new['q2'][other] @ x, self.b['q'][other])
        # A single unreduced shipment exhausts the new stock cushion.
        x[-2] = 1.085
        self.assertGreater((new['rows'] @ x).max(), .38)

    def test_all_56_independent_flows_and_realized_second_branch(self):
        m = release.system(self.a, self.b, observation(), 'slots', self.s, self.t)
        other = np.arange(8) != self.s
        x = np.linspace(-.12, .5, release.D)
        x[-1] = 1.
        f, q = m['f2'] @ x, m['q2'] @ x
        np.testing.assert_array_equal(f[other].ravel(), x[35:91])
        np.testing.assert_array_equal(q[other], self.b['q'][other])
        np.testing.assert_allclose(m['v2'] @ x, .99*(m['v1'] @ x)[:, None]
                                   + q-self.b['q']-f+self.b['flex'], atol=1.e-12)
        np.testing.assert_array_equal(m['v2'][self.s, self.t], m['head'][2])
        unit = m['head'][-1]
        self.assertFalse(feasible(m, m['f2'][2, 7]+.01*unit))
        self.assertFalse(feasible(m, m['v1'][1]+.101*unit))
        self.assertFalse(feasible(m, m['v2'][1, 3]+.101*unit))

    def test_mineral_floor_survives_shipment_relaxation(self):
        mat = release.system(self.a, self.b, observation(), 'installed', self.s, self.t)
        bound = 1.08*mat['head'][-1]-mat['q1'][0]
        self.assertTrue(feasible(mat, bound))
        self.a['ore_floor'][0] = [.03, .04]
        self.b['ore_floor'][0, 6] = [.03, .04]
        tight = release.system(self.a, self.b, observation(), 'installed', self.s, self.t)
        self.assertFalse(feasible(tight, bound))


if __name__ == '__main__':
    unittest.main()
