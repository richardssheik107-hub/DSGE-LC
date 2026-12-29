import unittest

import numpy as np

from scripts.lc_evidence import dispatch_industry_witness as w


class Witness(unittest.TestCase):
    def test_order_and_delayed_parent(self):
        self.assertEqual(w._address('2026-03_63_7_0'), ('2026-03', 63, 7, 0))
        for key in ('2026-03_64_2_0', '2025-08_8_0_0', '2025-08_1_7_8',
                    '2025-08_1_-1_1', '2025-03_0_1_2', '2025-04_0_1_2'):
            with self.assertRaises(ValueError):
                w._address(key)

    def test_no_switching_between_candidates(self):
        def row(a, b):
            return dict(solver=dict(status=0), archives={'A': dict(inside=a), 'B': dict(inside=b)})
        a = np.ones(34)
        b = np.ones(34)
        b[0] = 2.
        group = dict(B=row(False, True), A=row(True, False))
        archive = dict(k_A=a, k_B=b)
        used = set()
        self.assertEqual(w._accepted('k', group, archive, used), ((), []))
        self.assertEqual(used, set(archive))
        group['B'] = row(True, True)
        labels, ys = w._accepted('k', group, archive, set())
        self.assertEqual(labels, ('B',))
        np.testing.assert_array_equal(ys[0], b)
        group['A'] = row(True, True)
        labels, ys = w._accepted('k', group, archive, set())
        self.assertEqual(labels, ('A', 'B'))
        np.testing.assert_array_equal(ys, [a, b])
        with self.assertRaises(ValueError):
            w._accepted('k', group, archive, used)

    def test_missing_vector_and_no_step(self):
        failed = dict(solver=dict(status=1), archives={})
        self.assertEqual(w._accepted('k', {'A': failed}, {}, set()), ((), []))
        trial = dict(solver=dict(status=0), archives={'A': dict(inside=True), 'B': dict(inside=True)})
        for archive in ({}, {'k_A': np.ones(33)}, {'k_A': np.zeros(34)}):
            with self.assertRaises(ValueError):
                w._accepted('k', {'A': trial}, archive, set())
        with self.assertRaises(ValueError):
            w._accepted('k', {'A': dict(trial, archives={'A': dict(inside=True)})},
                        {'k_A': np.ones(34)}, set())

    def test_mass_and_orientation(self):
        p = np.arange(1., 9.)/36.
        k = np.ones((8, 4))
        k[:, 0] = 100.
        k[:, 2] = 1./p
        k[:, 3] = 1./p**2
        wi, wd, wf = w._weights(p, k, p, np.ones(8))
        np.testing.assert_allclose(wi, p)
        np.testing.assert_allclose(wd, 1./8.)
        np.testing.assert_allclose(wf, (1./p)/(1./p).sum())
        with self.assertRaises(ValueError):
            w._weights(p, k, np.ones(8), p)
        k[3, 3] = 0.
        with self.assertRaises(ValueError):
            w._weights(p, k, p, np.ones(8))

    def test_original_reduction_order_near_threshold(self):
        rng = np.random.default_rng(801)
        for _ in range(32):
            mass = np.tile(rng.random((8, 1)), (1, 3))
            point = np.ones(34)
            point[24:32] = rng.random(8)
            direct = (mass.T@point[24:32])/mass.sum(0)
            point[23] = direct[2]+w.TOL
            self.assertEqual(w.price_gap(mass, point), abs(point[23]-direct[2]))
