import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_native_observed as native
from scripts.lc_evidence.record import months


BASE = Path('synthetic-study') / 'delivery'
NEEDED = set(months('2024-07', '2026-06'))


def fixture():
    levels = {m: np.array([100. + i, 90. - i, 63. + 3. * (i % 2)])
              for i, m in enumerate(sorted(NEEDED))}
    main = {m: {'q': q.sum()} for m, q in levels.items()}
    for m in native.DAYS:
        prev = native.clock._previous(m)
        main[m]['dq'] = np.log(main[m]['q'] / main[prev]['q'])
    reference = np.stack([np.log(levels[m] / levels[native.clock._previous(m)]) for m in native.DAYS])
    return levels, main, reference


class NativeObservedTests(unittest.TestCase):
    def test_signed_b_path_preserves_native_growth_and_natural_april_lag(self):
        levels, main, reference = fixture()
        with patch.object(native.clock, '_read', return_value=(levels, main)) as source, \
             patch.object(native.scale, 'empirical', return_value=(None, reference)) as older:
            result = native.observed(BASE)
        source.assert_called_once_with(BASE.parent, 'B', native.read(native.clock.routes.OUT),
                                       native.read(native.clock.market.OUT), NEEDED)
        older.assert_called_once_with(BASE)
        self.assertEqual(result.shape, (22, 3))
        self.assertEqual(native.ROUTES, ('sc', 'mica', 'salt'))
        self.assertNotIn('2025-04', native.DAYS)
        first = native.DAYS[0]
        np.testing.assert_array_equal(result[0], np.log(levels[first] / levels['2024-07']))
        may = result[native.DAYS.index('2025-05')]
        np.testing.assert_array_equal(may, np.log(levels['2025-05'] / levels['2025-04']))
        self.assertFalse(np.array_equal(may, np.log(levels['2025-05'] / levels['2025-03'])))

    def test_missing_natural_lag_is_rejected_before_older_comparison(self):
        levels, main, _ = fixture()
        del levels['2025-04']
        with patch.object(native.clock, '_read', return_value=(levels, main)), \
             patch.object(native.scale, 'empirical') as older:
            with self.assertRaisesRegex(ValueError, 'Complete primary production levels'):
                native.observed(BASE)
        older.assert_not_called()

    def test_equal_totals_with_wrong_route_composition_fail_b_version_check(self):
        levels, main, reference = fixture()
        levels['2025-04'] += [2., -2., 0.]
        with patch.object(native.clock, '_read', return_value=(levels, main)), \
             patch.object(native.scale, 'empirical', return_value=(None, reference)):
            with self.assertRaisesRegex(ValueError, 'Edition B growth matches'):
                native.observed(BASE)


if __name__ == '__main__':
    unittest.main()
