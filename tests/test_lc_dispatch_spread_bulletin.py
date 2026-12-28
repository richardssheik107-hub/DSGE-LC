import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_spread_bulletin as spread


def fixture(days):
    issues = {}
    for day in days:
        following = spread.forward.calendar.shift(day, 1)
        issues[day] = dict(reported='1080', actual_half='10', planned='1100', plan_half='5')
        if following not in issues:
            issues[following] = dict(planned='1015', plan_half='7')
    return issues, dict(q=np.full(len(days), 1080.), current_plan=np.full(len(days), 1100.),
                        next_plan=np.array([float(issues[spread.forward.calendar.shift(d, 1)]['planned'])
                                            for d in days]))


class SpreadBulletinTests(unittest.TestCase):
    def test_display_half_steps_enclose_every_corner_and_the_original_point(self):
        days = ('2025-03',)
        issues, original = fixture(days)
        lower, upper = spread._assemble(issues, days, original)
        corners = np.array([[q/h, nxt/h, nxt/q] for q, h, nxt in
                            product((1070, 1090), (1095, 1105), (1008, 1022))])
        log_corners = np.log(corners)
        np.testing.assert_allclose(lower[0], log_corners.min(0), rtol=0., atol=1.e-15)
        np.testing.assert_allclose(upper[0], log_corners.max(0), rtol=0., atol=1.e-15)
        centre = np.log([1080/1100, 1015/1100, 1015/1080])
        self.assertTrue(((lower[0] <= centre) & (centre <= upper[0])).all())
        self.assertAlmostEqual(centre[0]+centre[2], centre[1])

    def test_excluded_month_is_still_the_following_bulletin(self):
        days = ('2025-03', '2025-05')
        issues, original = fixture(days)
        issues['2025-04']['planned'] = '900'
        original['next_plan'][0] = 900.
        lower, upper = spread._assemble(issues, days, original)
        self.assertLess(upper[0, 1], lower[1, 1])
        self.assertAlmostEqual(lower[0, 1], np.log((900-7)/(1100+5)))
        with self.assertRaisesRegex(ValueError, 'printed tonne levels'):
            spread._assemble(issues, days, dict(original, next_plan=original['next_plan'][::-1]))

    def test_forward_registration_and_order_are_reused(self):
        study = Path('..').resolve()
        days = spread.forward.timing.memory.DATES
        issues, original = fixture(days)
        with (patch.object(spread.forward, 'load', return_value=original) as authority,
              patch.object(spread.forward.rounding.signed, 'sources', return_value=(issues, {})) as source):
            lower, upper = spread.load(study, 'B', days)
        authority.assert_called_once_with(study, 'B', days)
        source.assert_called_once_with(study, 'B')
        self.assertEqual(lower.shape, upper.shape)
        self.assertEqual(lower.shape, (22, 3))
        self.assertTrue((lower < upper).all())

    def test_rounding_interval_cannot_contain_a_nonpositive_level(self):
        days = ('2025-03',)
        issues, original = fixture(days)
        issues['2025-03']['actual_half'] = '1080'
        with self.assertRaisesRegex(ValueError, 'Positive|positive'):
            spread._assemble(issues, days, original)


if __name__ == '__main__':
    unittest.main()
