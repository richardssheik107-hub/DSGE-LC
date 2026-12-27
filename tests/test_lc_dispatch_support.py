"""Synthetic support trees with fixed calendar, ancestry and disclosure checks."""

import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support as support
from scripts.lc_evidence.delivery_history_release import validate_counts


DAYS = support.DAYS
DELAYED = support.sequence.news.DELAYED


def expected(value=1.):
    return {d: np.full(4, value) for d in DAYS}


def branches(layer=1, value=1.):
    return [np.full((8**(j + 1), 4), value) for j in range(layer, 4)]


class DispatchSupportTests(unittest.TestCase):
    def test_only_one_ancestry_and_same_branch_per_step(self):
        x = branches(value=-1.)
        x[0][0] = 1.
        # The second layer has a joint hit, but it descends from a failed root.
        x[1][8] = 1.
        # The accepted ancestor has a descendant that misses only stock.
        x[1][0] = [1., 1., -1., 1.]
        x[2][0] = 1.
        result = support.score({DAYS[0]: x}, expected())
        self.assertEqual(result['1']['support']['all'], 1)
        for h in ('2', '3'):
            self.assertEqual(result[h]['evaluated'], 1)
            self.assertEqual(result[h]['support'], dict(all=0, drop_spot=0, drop_output=0,
                                                        drop_stock=1, drop_premium=0, pq=1))
            self.assertEqual(result[h]['windows'], result[h]['failed_start'] + 1)
            self.assertIsNone(result[h]['mean_weight_pct'])

    def test_fixed_calendar_equal_window_mass_and_no_private_rows(self):
        zero_ordinary, zero_delayed = branches(value=-1.), branches(2, value=-1.)
        tree = {d: zero_delayed if d == DELAYED else zero_ordinary for d in DAYS}
        tree[DAYS[0]] = branches()
        # An exact 1/22 mean is between 4 and 5 percent. Pooling branches across
        # ordinary and delayed starts would produce a different interval.
        result = support.score(tree, expected())
        self.assertEqual([result[h]['windows'] for h in ('1', '2', '3')], [22, 20, 17])
        for row in result.values():
            self.assertEqual(row['evaluated'], row['windows'])
            self.assertEqual(row['support'], row['support_upper'])
            self.assertEqual(row['support']['all'], 1)
        self.assertEqual(result['1']['mean_weight_pct']['all'], dict(lower=4, upper=5))
        validate_counts(result)
        public = json.dumps(result, allow_nan=False)
        self.assertFalse(any(d in public for d in DAYS))

    def test_unknown_window_is_in_both_coverage_and_weight_bounds(self):
        data = {d: branches(value=-1.) for d in DAYS[:6]}
        data[DAYS[0]][0][:32] = 1.
        data[DAYS[6]] = None
        result = support.score(data, expected())['1']
        self.assertEqual((result['windows'], result['evaluated'], result['failed_start'], result['short_tree']),
                         (22, 6, 16, 0))
        self.assertEqual(result['support']['all'], 1)
        self.assertEqual(result['support_upper']['all'], 17)
        self.assertEqual(result['mean_weight_pct']['all'], dict(lower=2, upper=75))

    def test_short_dynamic_suffix_keeps_all_eligible_starts(self):
        result = support.score({DAYS[0]: branches(3)}, expected())
        self.assertEqual(result['1']['support']['all'], 1)
        for h in ('2', '3'):
            row = result[h]
            self.assertEqual(row['short_tree'], 1)
            self.assertEqual(row['failed_start'], row['windows'] - 1)
            self.assertEqual(row['evaluated'], 0)
            self.assertEqual(row['support']['all'], 0)
            self.assertEqual(row['support_upper']['all'], row['windows'])

    def test_multistep_counts_match_registered_evaluator_and_keep_its_dead_band(self):
        rng = np.random.default_rng(4)
        tree = [rng.choice([-2., 0., 2.], size=(8**(layer + 1), 4)) for layer in (1, 2, 3)]
        want = np.array([[2., 0., -2., 2.], [-2., 2., 0., 0.], [0., -2., 2., 0.]])
        want[0, 1] = support.sequence.DEAD
        tree[0][0, 1] = -support.sequence.DEAD
        result = support.original.evaluate(tree, want, [tree[0], tree[1], tree[0]])
        new, n = support._matches(support._tree(tree), support.sequence.signs(want))
        self.assertEqual(n, 4096)
        self.assertEqual(new.tolist(), [result[name]['matches'] for name in support.GROUPS])

    def test_no_silent_calendar_or_shape_change(self):
        observed = expected()
        with self.assertRaisesRegex(ValueError, 'complete target calendar'):
            support.score({}, {d: observed[d] for d in DAYS[1:]})
        with self.assertRaisesRegex(ValueError, 'parent-index'):
            support.score({DAYS[0]: branches()[:-1]}, observed)
        with self.assertRaisesRegex(ValueError, 'No missing signs'):
            support.score({DAYS[0]: branches(value=np.nan)}, observed)


if __name__ == '__main__':
    unittest.main()
