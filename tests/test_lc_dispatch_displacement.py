"""#740. Test physical cancellation, information sets and net versus gross exits."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_displacement as d


def panel(free=.3):
    # Constant contract receipt .4 and flexible receipt .595 with .005 shrinkage.
    return {k: np.full((8, 2), v) for k, v in dict(
        q=1., physical=.5, prev_physical=.5, free=free, picked=.4, batch=.4, flex=.595).items()}


def survey(first, second, q2=1000.):
    return d.prior.bounds.box((1000., .5, 1000., .5, 500., .5, first, .5),
                              (1000., .5, q2, .5, first, .5, second, .5))


class DisplacementTests(unittest.TestCase):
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

    def test_large_cancellation_with_almost_no_makeup(self):
        for rates in d.window(panel(), survey(500., 600.)).values():
            self.assertEqual(rates['loose'], 1.)
            self.assertEqual(rates['limited'], 0.)

    def test_partial_and_exact_substitution_are_distinct(self):
        for end, expected in [(500., (1., 1., 0.)), (550., (0., 1., 0.)),
                              (599., (0., 1., 1.))]:
            rates = d.window(panel(), survey(600., end))['center']
            self.assertEqual(tuple(rates[k] for k in ('clear', 'limited', 'exact')), expected)

    def test_cancellation_does_not_create_a_terminal_claim(self):
        # Production in month two falls by .1, so the seller cannot dedicate the
        # entire withheld amount again. Canceled purchases still allow delivery.
        for rates in d.window(panel(.01), survey(650., 540., 900.)).values():
            self.assertEqual(rates['limited'], 1.)
            self.assertEqual(rates['retained'], 0.)

    def test_gross_surplus_can_be_less_than_shrinkage(self):
        # Optimistic changes +.11 and -.2105 leave K=-.0005.
        # Adding back .0011 shrinkage on the delayed .11 gives T=.0006.
        mid = survey(600., 479.5)[0]
        k, t = d.deficits(panel(), (mid,)*3)
        self.assertTrue(k.all())
        self.assertFalse(t.any())

    def test_joint_box_cannot_differ_by_child(self):
        box = survey(500., 500.)
        # First four require s1 >= .50025 and the other four s1 <= .49975.
        m = np.zeros((8, 1, 8))
        m[:4, 0, [2, 5]] = [.50025, -1.]
        m[4:, 0, [2, 5]] = [-.49975, 1.]
        fixed_p = tuple(v.copy() for v in box)
        for v in fixed_p:
            v[0] = 1.
        center, rounded = d.feasible(m, fixed_p)
        self.assertFalse(center.any())
        self.assertTrue(rounded.all())
        self.assertEqual(d.common(m, fixed_p, np.array([0]), rounded)[0], 4)

    def test_maximum_uses_one_z_but_child_specific_cancellations(self):
        box = survey(500., 500.)
        # Five successors need z<=.1 and three need z>=.2, in prior-Q units.
        m = np.zeros((8, 3, 8))
        m[:5, 0, [0, 2]] = [1., -.1]
        m[5:, 0, [0, 2]] = [-1., .2]
        m[:, 1, 1] = 1.
        m[:, 1, 2] = -.01*np.arange(8)
        m[:, 2] = -m[:, 1]
        self.assertEqual(d.common(m, box, np.array([0]), np.ones(8, bool))[0], 5)
        lo = np.array([0.]*5+[.2]*3)
        hi = np.array([.1]*5+[.3]*3)
        self.assertEqual(d.overlap(lo, hi)[0], 5)
        lo[5:] = .1
        self.assertEqual(d.overlap(lo, hi)[0], 8)
        self.assertEqual(d.overlap(np.full(8, np.inf), np.full(8, -np.inf))[0], 0)

    def test_joint_rounding_moves_exact_clearance(self):
        result = d.window(panel(), survey(600., 521.))
        self.assertEqual(result['center']['clear'], 0.)
        self.assertEqual(result['printed']['clear'], 1.)

    def test_interval_elimination_against_direct_program(self):
        rng = np.random.default_rng(740)
        for i in range(16):
            first = rng.uniform(500., 790.)
            box = survey(first, first-rng.uniform(-25., 290.), rng.uniform(900., 1100.))
            x = panel(.025)
            m = d.matrix(x, box, 'limited')
            low, high = d.intervals(x, box[0])
            self.assertEqual(np.isfinite(low[0]), d.witness(m[:1], (box[0],)*3))
            self.assertEqual(d.overlap(low, high)[0], 8 if np.isfinite(low[0]) else 0)

    def test_portable_release_rejects_false_extra_coverage(self):
        body = d.read(d.PUBLIC)
        d.verify(body)
        altered = deepcopy(body)
        altered['all']['printed']['mean']['maximum'] = 1.
        with self.assertRaises(ValueError):
            d.verify(altered)


if __name__ == '__main__':
    unittest.main()
