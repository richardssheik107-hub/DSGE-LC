from math import log
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_v2_prints as prints


class DispatchV2PrintsTests(unittest.TestCase):
    def setUp(self):
        self.days = ('2024-11', '2024-12', '2025-02', '2025-04')
        self.rows = np.array([
            [100., 101., 105., .5, 1., 5.],
            [105., 107., 108., 5., .5, .5],
            [108., 103., 103., .5, .5, .5],
            [104., 110., 109., .5, .5, .5],
        ])
        self.plan = np.log(self.rows[:, 1] / self.rows[:, 0])
        self.output = np.log(self.rows[:, 2] / self.rows[:, 0])
        self.panel = dict(
            dates=self.days, production=dict(zip(prints.LEVELS, self.rows.T, strict=True)),
            plan=self.plan, actual=np.column_stack((np.zeros(4), self.output)),
        )
        self.clock = dict(
            plan=self.plan.copy(), steel=self.output.copy(),
            early=np.array([True, True, False, True]), joint=np.array([False, True, False, True]),
            expanded=np.array([True, False, True, False]),
        )
        self.receipt = {d: {'observed': row.tolist()} for d, row in zip(self.days, self.rows, strict=True)}

    def test_keeps_shared_denominator_and_wide_print_interval(self):
        with patch.object(prints, 'DAYS', self.days):
            boxes, masks, scope = prints._assemble(self.panel, self.clock, self.receipt)
        self.assertEqual(tuple(boxes), self.days)
        self.assertEqual(tuple(masks), self.days)
        self.assertEqual(boxes['2024-11'], (100., 102., 100., 110., 99.5, 100.5))
        self.assertEqual(boxes['2024-12'][-2:], boxes['2024-11'][2:4])
        self.assertEqual(masks['2024-11'], (True, False))
        self.assertEqual(masks['2024-12'], (True, True))
        self.assertEqual(masks['2025-02'], (False, False))
        self.assertEqual(scope, {'expanded_target': ['2024-11', '2025-02'],
                                 'expanded_previous': ['2024-12']})

    def test_rejects_unshared_actual_denominator_or_nonpositive_box(self):
        with self.assertRaisesRegex(ValueError, 'same printed prior output'):
            prints._box(self.rows[0], self.plan[0], log(105./101.))
        row = self.rows[0].copy()
        row[3] = row[0]
        with self.assertRaisesRegex(ValueError, 'Positive printed levels'):
            prints._box(row, self.plan[0], self.output[0])

    def test_rejects_changed_print_half_step_or_mask_order(self):
        with patch.object(prints, 'DAYS', self.days):
            self.receipt['2024-11']['observed'][4] = .5
            with self.assertRaisesRegex(ValueError, 'half-steps disagree.*2024-11'):
                prints._assemble(self.panel, self.clock, self.receipt)
            self.receipt['2024-11']['observed'][4] = 1.
            self.clock['joint'][2] = True
            with self.assertRaisesRegex(ValueError, 'Nested and complete'):
                prints._assemble(self.panel, self.clock, self.receipt)


if __name__ == '__main__':
    unittest.main()
