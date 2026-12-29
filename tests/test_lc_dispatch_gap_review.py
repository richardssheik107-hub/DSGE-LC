import unittest
from copy import deepcopy

from scripts.lc_evidence import dispatch_gap_review as review


class Common(unittest.TestCase):
    def setUp(self):
        self.pub = review.read(review.PUBLIC)

    def test_record(self):
        self.assertEqual(review.verify(self.pub),self.pub['common'])

    def test_no_moving_wind(self):
        self.pub['levels']['strict']['changed_joint_wind'] += 1
        with self.assertRaises(ValueError):
            review.verify(self.pub)

    def test_permutation(self):
        self.pub['prices']['risk_only']['permutation_excluded'] -= 1
        with self.assertRaises(ValueError):
            review.verify(self.pub)

    def test_intersection(self):
        dates = list('abcde')
        baseline = dict(pb_monthly_misses=dates,pb_both_positive_misses=dates,
                        four_monthly_misses=dates+['f'])
        alt = dict(pb_monthly_misses=['e'])
        m = ('strict','relaxed')
        raw = dict(arms=dict(rules={
            'i1_near':dict(modes=dict.fromkeys(m,baseline),pb_both_positive_months=dates),
            'alternative':dict(modes=dict.fromkeys(m,alt),pb_both_positive_months=['c','d','e'])}),
            clock=dict(survive_dates=dates[:4],strict_dates=dates,relaxed_dates=dates),
            levels=dict.fromkeys([k+'_dates' for k in m],dates+['f']),
            prices=dict.fromkeys([k+'_dates' for k in m],dates))
        self.assertEqual(review.compare(raw)['strict']['alternative'],
                         dict(supported=4,positive=2,persistent_positive=2))
        altered = deepcopy(raw)
        altered['prices']['strict_dates'] = dates[::-1]
        with self.assertRaises(ValueError):
            review.compare(altered)
