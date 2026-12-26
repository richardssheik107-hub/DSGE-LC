"""Portable joint-domain checks with optional authorized A/B calendar checks."""

from fractions import Fraction as F
from itertools import product
from math import isclose, log
from pathlib import Path
import sys
import unittest

from scripts.lc_evidence import delivery_capacity_observations as observed


class CapacityObservations(unittest.TestCase):
    def test_joint_domain(self):
        previous = dict(output=(F(1), F(2)), capacity=(F(2), F(4)), reported_rate=(F(7), F(10)))
        current = dict(output=(F(3), F(5)), capacity=(F(4), F(8)), reported_rate=(F(1), F(3)))
        band = observed.change_domain(previous, current)
        self.assertEqual(band['q'], (log(F(3, 2)), log(5)))
        self.assertEqual(band['c'], (0, log(4)))
        self.assertEqual(band['vertices'], tuple((q, c, q-c) for q, c in product(band['q'], band['c'])))
        self.assertEqual(band['v_marginal'], (log(F(3, 2))-log(4), log(5)))
        self.assertEqual(observed.change_domain(previous, dict(current, reported_rate=(F(9), F(10)))), band)

    def test_calendar_keeps_measured_prior_for_an_excluded_target(self):
        def entry(q):
            level = dict(output=(F(q), F(q)), capacity=(F(1), F(1)))
            return {name: level for name in observed.capacity.METHODS}

        levels = {'2025-03': entry(2), '2025-04': entry(4), '2025-05': entry(24), '2025-07': entry(60)}
        result = observed.matched_changes(levels, ['2025-03', '2025-05', '2025-07'])
        self.assertEqual(list(result), ['2025-05'])
        self.assertEqual(result['2025-05']['shared_axis']['q'], (log(6), log(6)))


def verify_local(study):
    a = observed.observations(study, 'A')
    b = observed.observations(study, 'B')
    assert a == b
    levels = observed.levels(study, 'A')
    assert levels == observed.levels(study, 'B')
    assert len(levels) == 21 and list(levels)[0] == '2023-10' and list(levels)[-1] == '2025-06'
    assert list(a) == ['2024-08', '2024-09', '2024-10', '2024-11', '2024-12', '2025-01',
                       '2025-02', '2025-03', '2025-05', '2025-06']
    for domain in a.values():
        shared, wide = (domain[key] for key in observed.capacity.METHODS)
        assert shared['q'] == wide['q']
        assert wide['c'][0] <= shared['c'][0] <= shared['c'][1] <= wide['c'][1]
        for method in domain.values():
            assert all(v == q-c for q, c, v in method['vertices'])
    for method in observed.capacity.METHODS:
        for key in ('q', 'c'):
            current = levels['2025-05'][method][key]
            previous = levels['2025-04'][method][key]
            expected = current[0]-previous[1], current[1]-previous[0]
            assert all(isclose(left, right, abs_tol=1e-14)
                       for left, right in zip(a['2025-05'][method][key], expected, strict=True))
    print('Twenty-one levels, ten target dates and both joint domains agree across A/B.')


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--study':
        verify_local(Path(sys.argv[2]))
    else:
        unittest.main()
