"""Independent physical and rounding checks for #726."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_absorption_bounds as b, dispatch_absorption_release as release


def panel():
    # Unit output, fixed reserve of .2 inside .5 total. After storage
    # shrinkage, .400 contracts and .595 flexible units leave each month.
    return {k: np.full((8, 2), v, dtype=float) for k, v in
            dict(q=1., physical=.5, prev_physical=.5, free=.3, picked=.4, batch=.4, flex=.595).items()}


def survey(last, width=.5, q=1000.):
    first = (1000., width, q, width, 500., width, 600., width)
    second = (q, width, 1000., width, 600., width, last, width)
    return b.box(first, second)


class AbsorptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # HiGHS retains the first scheduler in a process. Isolate the
        # one-thread checks when other suites initialize a different pool.
        try:
            from scipy.optimize._highspy._core import _Highs
        except ImportError:
            return
        reset = getattr(_Highs, "resetGlobalScheduler", None)
        if reset is not None:
            reset(True)
            cls.addClassCleanup(reset, True)

    def test_keep_repeated_endpoints(self):
        first = (1000., .5, 1000., .5, 500., .5, 600., .5)
        for bad in (0, 1, 4, 5):
            nxt = [1000., .5, 1000., .5, 600., .5, 500., .5]
            nxt[bad] += .1
            with self.assertRaises(ValueError):
                b.box(first, nxt)

    def test_survival_and_full_pickup(self):
        # With z=.09, .0891 ships, .0009 is lost, returning to .5.
        # Endpoint .520 leaves exactly one percentage point on each date.
        for match in (False, True):
            center, _ = b.screen(panel(), survey(520.), match)
            self.assertTrue(center.all())
            fail, rounded = b.screen(panel(), survey(520.1), match)
            self.assertFalse(fail.any())
            self.assertTrue(rounded.all())

    def test_no_independent_rounding_of_shared_stock(self):
        # End stock rises by 21.5. The two endpoint errors can absorb 1
        # and the two bands 20.01. Counting the middle error twice is invalid.
        for match in (False, True):
            observed = b.box((1000., .0001, 1000., .0001, 500., .5, 600., .5),
                             (1000., .0001, 1000., .0001, 600., .5, 521.5, .5))
            _, rounded = b.screen(panel(), observed, match)
            self.assertFalse(rounded.any())

    def test_displacement_is_not_extra_absorption(self):
        for match in (False, True):
            two = release.second(panel(), survey(610.), match, np.array([True]))
            self.assertFalse(two['additive_printed'].any())
            self.assertTrue(two['displace'].all())
            np.testing.assert_allclose(two['min_displacement_mass'], .09)

    def test_protected_inventory_cannot_be_sold(self):
        p = panel()
        p['free'][:] = .02
        # Q is lower by .05. Aggregate inventory may rise but it cannot
        # include all reserved product AND every unit of the deferred lot.
        one = b.box((1000., .5, 950., .5, 500., .5, 600., .5))
        self.assertFalse(b.screen(p, one, True)[0].any())
        self.assertTrue(b.screen(p, one, True, dedicated=False)[0].all())

    def test_batch_floor(self):
        p = panel()
        p['batch'][:, 0] = .98
        self.assertFalse(b.screen(p, survey(460., q=950.), True)[1].any())

    def test_observed_production_can_reverse_the_required_shift(self):
        first = b.box((1000., .5, 1200., .5, 500., .5, 600., .5))
        frozen = release.first(panel(), first, False)
        matched = release.first(panel(), first, True)
        self.assertTrue(frozen['robust_cut'].all() and matched['robust_add'].all())
        self.assertFalse(matched['feasible_printed'].any())
        np.testing.assert_allclose(matched['min_add'], .088)

    def test_rounded_first_minimum(self):
        first = b.box((1000., 1., 1000., 1., 500., 1., 600., 1.))
        f = release.first(panel(), first, True)
        np.testing.assert_allclose(f['min_cut'], .09)
        np.testing.assert_allclose(f['min_cut_printed'], 1.+(98.-1.01*1001.)/999.)

    def test_no_allocation_above_original_flexible_amount(self):
        first = b.box((1000., .5, 1000., .5, 500., .5, 1150., .5))
        for mode in (False, True):
            self.assertFalse(release.first(panel(), first, mode)['feasible_printed'].any())


if __name__ == '__main__':
    unittest.main()
