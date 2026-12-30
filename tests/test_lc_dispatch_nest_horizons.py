"""Synthetic checks of two-maturity score directions and disclosure boundaries."""
from unittest import TestCase, main

import numpy as np

from scripts.lc_evidence import dispatch_nest_horizons as study


def toy(a='2025-11',b='2025-12',c='2026-01',d='2026-02'):
    return dict(months=[a,b,c,d],old=[1.,2.],new=[2.,4.],target=[2.,4.],
                spot_gap=.7,current_spot=3.)


class NestHorizons(TestCase):
    def test_nested_level_and_shape_are_separate(self):
        r = study.evaluate([toy()])
        self.assertEqual(r['methods']['full']['pair_mse'],0.)
        self.assertAlmostEqual(r['comparisons']['full_minus_common']['gain'],2500.)
        self.assertAlmostEqual(r['comparisons']['common_minus_spot_gap']['gain'],6400.)
        self.assertEqual(r['comparisons']['full_minus_common']['wins'],1)
        e = r['methods']
        self.assertAlmostEqual(e['same_spot_gap']['shape_mse'],e['common']['shape_mse'])
        self.assertEqual(e['common']['common_mse'],e['full']['common_mse'])
        for row in e.values():
            self.assertAlmostEqual(row['pair_mse'],row['common_mse']+row['shape_mse']/4.)

    def test_market_update_can_lose(self):
        r = study.evaluate([dict(toy(),target=[2.5,3.5])])
        self.assertEqual(r['comparisons']['full_minus_common']['loss'],1)
        self.assertEqual(r['comparisons']['full_minus_common']['gain'],-2500.)

    def test_matched_terminal_deflators_cancel(self):
        y,q = study.projections(toy())
        cpi = np.log([1.05,1.18])
        for k in study.METHODS:
            np.testing.assert_allclose(y-q[k],(y-cpi)-(q[k]-cpi),atol=1.e-14,rtol=0.)

    def test_all_reuses_of_a_deleted_level_are_removed(self):
        b = dict(toy('2025-12','2026-01','2026-02','2026-03'),target=[2.25,3.75])
        c = dict(toy('2024-01','2024-02','2024-03','2024-04'),target=[2.5,3.6])
        a = study.evaluate([toy(),b,c],True)
        contrast = a['comparisons']['full_minus_common']
        expected = study.evaluate([c])['comparisons']['full_minus_common']['gain']
        self.assertAlmostEqual(contrast['leave_level_range'][0],expected)
        self.assertIn(contrast['leave_level_minmax'][0],('2025-12','2026-01','2026-02'))
        released = study.without_rows(a)
        self.assertNotIn('leave_level_minmax',released['comparisons']['full_minus_common'])
        self.assertEqual(study.without_rows(study.evaluate([c],True)),dict(n=1))
        self.assertEqual(study.without_rows(study.evaluate([])),dict(n=0))


if __name__=='__main__':
    main()
