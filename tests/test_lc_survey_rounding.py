"""Synthetic interval witnesses and public-only review of the common-month diagnostic."""
import copy
from fractions import Fraction as F
import unittest

from scripts.lc_evidence import survey_rounding as s


def row(q,width,change='0',plan='',gross=''):
    return dict(actual_t=str(q),actual_half_t=str(width),actual_pct=change,actual_half_pp='0.05',
                planned_t=plan,plan_half_t='1',planned_pct=gross,plan_half_pp='0.05' if gross else '')


class SurveyRoundingTests(unittest.TestCase):
    def test_displayed_half_intervals_are_exact(self):
        a = s.interval('12.345','0.005')
        self.assertEqual(a,(F(617,50),F(247,20)))
        self.assertEqual(s.gap(a,s.interval('12.355','0.005')),0)
        self.assertEqual(s.gap(a,s.interval('12.356','0.005')),F(1,1000))
        self.assertEqual(s.interval('-1.4','0.05',True),(F(9855,10000),F(9865,10000)))
        for num,h,g in [('1','1',False),('-100','0.5',True),('10','0',False)]:
            with self.assertRaises(ValueError):
                s.interval(num,h,g)

    def test_all_separate_checks_can_pass_while_shared_quantity_fails(self):
        prior,now,later = row(97,1),row(100,8),row(103,1,plan='105',gross='0')
        bands,direct,actual,full = s.center(prior,now,later)
        self.assertTrue(direct)
        self.assertGreater(actual,0)
        self.assertGreater(full,actual)
        self.assertEqual(full,bands['back_plan'][0]-bands['forward'][1])
        self.assertEqual(actual,bands['back_actual'][0]-bands['forward'][1])

    def test_qualitative_outlook_is_absent(self):
        later = row(100,1,plan='180')
        bands,direct,actual,full = s.center(row(100,1),row(100,1),later)
        self.assertNotIn('back_plan',bands)
        self.assertTrue(direct)
        self.assertEqual((actual,full),(0,0))
        later['plan_half_pp'] = '0.5'
        with self.assertRaisesRegex(ValueError,'Qualitative'):
            s.projected(later)

    def test_later_plan_and_actual_have_separate_numerators(self):
        b,direct,actual,full = s.center(row(100,1),row(100,1),row(120,1,'20','80','-20'))
        self.assertTrue(direct)
        self.assertEqual((actual,full),(0,0))
        for lo,hi in b.values():
            self.assertTrue(lo<=100<=hi)

    def test_aggregate_diagnosis_has_no_monthly_levels(self):
        rec = s.read(s.OUT)
        stats = s.validate(rec)
        self.assertEqual((stats['centers'],stats['clear_edges']),(16,11))
        self.assertEqual([r['month'] for r in stats['failures'] if r['direct_pass']],['2025-05'])
        changed = copy.deepcopy(rec)
        changed['summary']['failures'][2]['direct_pass'] = False
        with self.assertRaises(ValueError):
            s.validate(changed)
        for field in ('actual_t','planned_t','prior_t','own_lo_t','back_actual_hi_t'):
            self.assertNotIn(field,repr(rec))


if __name__=='__main__':
    unittest.main()
