import copy
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_hours_marks as marks
from scripts.lc_evidence.record import read


class HoursMarksTest(unittest.TestCase):
    def setUp(self):
        # Correct a0=.05 and s0=.01 yield same-code returns .07 and .09.
        self.y = np.array([.08, .10, .03, .04, .07, .09])
        self.x = np.array([[.08, .04, .03, .10, .03]])
        self.anchor = (.05, .01)

    def test_one_price_identity_removed_when_prior_is_pinned(self):
        self.assertEqual(marks.shape_rank(), (5, 6))
        np.testing.assert_allclose(
            self.x @ marks.MAP.T + np.asarray(self.anchor) @ marks.ANCHOR.T,
            self.y[None], rtol=0, atol=1e-12,
        )

    def test_late_moves_do_not_repair_large_early_basis_error(self):
        self.assertFalse(marks.screen(self.x, (.081, .01), self.y, marks.ALL)[0])
        self.assertTrue(marks.screen(self.x, (.080, .01), self.y, marks.ALL)[0])

    def test_slope_and_stock_are_separate_current_constraints(self):
        x = self.x.copy()
        x[:, 2] = -.016
        x[:, 4] = -.015
        self.assertFalse(marks.screen(x, self.anchor, self.y, (0, 1, 3, 4))[0])
        self.assertFalse(marks.screen(x, self.anchor, self.y, (0, 1, 2, 3))[0])
        self.assertTrue(marks.screen(x, self.anchor, self.y, (2, 4))[0])
        result, _ = marks.group(x, self.anchor, self.y, 'spot')
        self.assertEqual(result['minimum'], 2)
        self.assertEqual(result['required'], ['slope', 'stock'])
        self.assertEqual(result['directions']['stock'], 'up')

    def test_current_basis_elimination_matches_near_leg_intersection(self):
        gen = np.random.default_rng(896)
        x = self.x + gen.normal(0, .02, (200, 5))
        a = self.anchor[0] + gen.normal(0, .02, 200)
        b = self.anchor[1] + gen.normal(0, .02, 200)
        for free in marks.SUBSETS:
            np.testing.assert_array_equal(
                marks.screen(x, (a, b), self.y, free, 'spot'),
                marks.screen(x, (a, b), self.y, free, 'level'),
            )

    def test_public_aggregate_and_privacy_schema(self):
        body = read(marks.PUBLIC)
        self.assertEqual(marks.verify(body), [22, 1856, 2, 128])
        for extra in ('prices', 'address_data', 'values'):
            bad = copy.deepcopy(body)
            bad['cases']['close']['pressure']['quote_only']['frozen_prior'][extra] = []
            with self.assertRaises(ValueError):
                marks.verify(bad)
        bad = copy.deepcopy(body)
        bad['all']['settle']['frozen_prior']['min_directions'][1] += 1
        with self.assertRaises(ValueError):
            marks.verify(bad)


if __name__ == '__main__':
    unittest.main()
