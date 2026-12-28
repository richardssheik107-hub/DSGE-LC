"""Synthetic calendar and additive route checks for #675."""
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_process_clock as clock


def example():
    levels = {month: np.array(q, dtype=float) for month, q in (
        ('2025-02', (40., 30., 30.)),
        ('2025-03', (50., 25., 25.)),
        ('2025-04', (65., 20., 15.)),
        ('2025-05', (64., 24., 22.)),
    )}
    main = {month: dict(q=q.sum()) for month, q in levels.items()}
    main['2025-03']['dq'] = 0.
    main['2025-05']['dq'] = np.log(1.1)
    return levels, main


class ProcessClockTests(TestCase):
    def test_calendar_uses_unscored_actual_april_base_and_handles_zero_growth(self):
        levels, main = example()
        out = clock._window(levels, main, ('2025-03', '2025-05'))
        self.assertEqual(tuple(out), clock.FIELDS)
        scale = 10. / np.log(1.1)
        for key, values in zip(clock.FIELDS, ([.1, -1. / scale], [-.05, 4. / scale],
                                              [-.05, 7. / scale]), strict=True):
            np.testing.assert_allclose(out[key], values, atol=1.e-14, rtol=0.)
        np.testing.assert_allclose(sum(out.values()), [0., np.log(1.1)], atol=1.e-14, rtol=0.)

    def test_does_not_bridge_an_absent_prior_calendar_level(self):
        levels, main = example()
        del levels['2025-04']
        with self.assertRaisesRegex(ValueError, 'Complete primary production levels'):
            clock._window(levels, main, ('2025-03', '2025-05'))

    def test_rejects_other_production_scope_or_wrong_signed_growth(self):
        levels, main = example()
        main['2025-04']['q'] += 2.
        with self.assertRaisesRegex(ValueError, 'Same primary production total'):
            clock._window(levels, main, ('2025-05',))
        levels, main = example()
        main['2025-05']['dq'] += .01
        with self.assertRaisesRegex(ValueError, 'signed main primary growth'):
            clock._window(levels, main, ('2025-05',))
