import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_advance_stock as stock


def fixture():
    actual = np.array([0.1] * 11 + [0.] + [-0.1] * 10)
    branches = [np.full(64 if j != 9 else 512, value) for j, value in enumerate(actual)]
    return actual, branches, [block.copy() for block in branches]


class AdvanceStockTests(unittest.TestCase):
    def test_two_crossings_and_error_changes_use_the_same_branch(self):
        actual, old, new = fixture()
        old[0] = np.array([0.05, 0.19, 0.08, 0.125])
        new[0] = np.array([0.15, 0.0, 0.1, 0.125])
        result = stock.evaluate(actual, old, new)
        self.assertEqual(result['all']['n'], 22)
        build = result['build']
        self.assertEqual(build['n'], 11)
        self.assertEqual(build['crossing']['up'], dict(support=1, mass=round(0.25/11, 5)))
        self.assertEqual(build['crossing']['down'], build['crossing']['up'])
        self.assertEqual(build['branch_absolute_error']['improved'], build['crossing']['up'])
        self.assertEqual(build['branch_absolute_error']['worsened'], build['crossing']['down'])
        self.assertEqual(build['direction']['lost'], build['crossing']['down'])
        self.assertEqual(build['direction']['new']['negative']['support'], 0)
        self.assertEqual(result['all']['direction']['new']['negative']['support'], 10)

    def test_each_arm_uses_its_own_parent_production(self):
        actual, old, new = fixture()
        identical_physical_stock_change = 8.
        old[0][...] = identical_physical_stock_change / 100.
        new[0][...] = identical_physical_stock_change / 60.
        paired = stock.evaluate(actual, old, new)['build']
        self.assertEqual(paired['crossing']['up']['support'], 1)
        self.assertEqual(paired['branch_absolute_error']['worsened']['support'], 1)
        new[0][...] = identical_physical_stock_change / 100.
        common_parent = stock.evaluate(actual, old, new)['build']
        self.assertEqual(common_parent['crossing']['up']['support'], 0)
        self.assertEqual(common_parent['branch_absolute_error']['worsened']['support'], 0)

    def test_mass_weights_the_512_branch_month_once(self):
        actual, old, new = fixture()
        old[9] -= 0.06
        new[9] += 0.02
        stats = stock.evaluate(actual, old, new)
        self.assertEqual(stats['all']['crossing']['up']['mass'], round(1/22, 5))
        self.assertEqual(stats['build']['crossing']['up']['mass'], round(1/11, 5))
        self.assertEqual(stats['all']['mean_error']['improved'], 1)
        self.assertAlmostEqual(stats['all']['mean_error']['mae']['new'], round(0.02/22, 6))
        json.dumps(stats, allow_nan=False)

    def test_monthly_mean_error_can_worsen_when_every_branch_improves(self):
        actual, old, new = fixture()
        old[0][::2] -= 0.04
        old[0][1::2] += 0.04
        new[0] += 0.01
        stats = stock.evaluate(actual, old, new)['build']
        self.assertEqual(stats['branch_absolute_error']['improved']['support'], 1)
        self.assertEqual(stats['branch_absolute_error']['worsened']['support'], 0)
        self.assertEqual(stats['mean_error']['worsened'], 1)
        self.assertEqual(stats['mean_error']['mae']['old'], 0.)
        self.assertAlmostEqual(stats['mean_error']['mae']['new'], round(0.01/11, 6))

    def test_rejects_misaligned_missing_and_nonfinite_inputs(self):
        actual, old, new = fixture()
        with self.assertRaisesRegex(ValueError, '22 ordered monthly targets'):
            stock.evaluate(actual, old[:-1], new)
        with self.assertRaisesRegex(ValueError, 'Aligned real'):
            stock.evaluate(actual[:, None], old, new)
        wrong = new.copy()
        wrong[0] = new[0][:-1]
        with self.assertRaisesRegex(ValueError, 'Aligned real'):
            stock.evaluate(actual, old, wrong)
        new[0][0] = np.nan
        with self.assertRaisesRegex(ValueError, 'Finite monthly'):
            stock.evaluate(actual, old, new)


if __name__ == '__main__':
    unittest.main()
