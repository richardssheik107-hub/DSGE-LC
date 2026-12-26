"""Portable checks for disclosure dates and linked stock deletion."""
import unittest

import numpy as np

from scripts.lc_evidence import delivery_clock_shift as s


class DeliveryClockShift(unittest.TestCase):
    def test_cutoffs_distinguish_parent_bulletin_and_tenth_day(self):
        target = dict(date='2025-02',deadline='2025-02-10 17:30')
        normal = dict(month='2024-12',root='2025-01',layer=0,published='2025-01-08 15:19',
                      volume_release='2025-01-10 17:00')
        row = s.audit_day(target,normal,'2025-02-17','','2025-01-15','2025-02-18','')
        self.assertTrue(row['printed_root'])
        self.assertTrue(row['printed_plan'])
        self.assertFalse(row['stock_bound_plan'])
        self.assertTrue(row['printed_target'])
        self.assertFalse(s.before('2025-01-14','2025-01-15 00:00','2025-01-15'))
        fallback = dict(month='2024-11',root='2024-12',layer=1,published='2024-12-10 11:25',
                        volume_release='2024-12-06 17:00')
        row = s.audit_day(target,fallback,'2024-12-10','','2024-12-13','2025-02-18','')
        self.assertTrue(row['stock_bound_plan'])
        self.assertEqual(row['layer'],1)
        self.assertEqual(s.uses_stock('2025-02',row),{'2024-11','2025-01','2025-02'})

    def test_registered_filters(self):
        clock = dict(printed_root=True,printed_plan=True)
        self.assertEqual([d for d in s.b.DATES if not s.eligible('no_graph',d,clock)],
                         ['2024-08','2024-09','2024-10'])
        self.assertEqual([d for d in s.b.DATES if not s.eligible('no_production_metadata',d,clock)],
                         ['2024-08','2024-09','2024-10','2024-11','2025-08','2025-09'])
        self.assertFalse(s.eligible('root_and_plan_without_flags','2025-02',clock))
        self.assertFalse(s.eligible('root_printed','2025-05',dict(clock,printed_root=False)))
        self.assertFalse(s.eligible('root_and_plan_without_flags','2025-05',dict(clock,printed_plan=False)))

    def test_drop_all_uses_and_allow_direction_to_reverse(self):
        dates = ['2024-12','2025-01','2025-02','2025-03','2025-05','2025-06']
        openings = {d:dict(start=k) for d,k in zip(
            dates,['2024-10','2024-11','2024-11','2025-01','2025-03','2025-04'],strict=True)}
        obs = np.ones(2)
        plain = np.zeros(2)
        # The two targets that reuse November are responsible for the full-sample gain.
        corrected = {d:np.full(2,1.) if d in ['2025-01','2025-02'] else np.full(2,-.1) for d in dates}
        panel = {d:dict(target=obs,pred=dict(direct=plain,prior=corrected[d])) for d in dates}
        ledger = []
        result = s.influence(panel,dates,openings,{},ledger,('output','stock'))['prior']
        november = next(row for row in ledger if row['removed_level']=='2024-11')
        self.assertEqual(november['removed_targets'],'2024-12|2025-01|2025-02')
        self.assertEqual(november['joint'],'worse')
        self.assertEqual(november['stock_wins'],0)
        self.assertEqual(result['full_joint'],'better')
        self.assertEqual(result['stock_wins'],2)
        self.assertGreater(result['reversals'],0)

    def test_reject_undated_or_unaccepted_extra_branches(self):
        data = {'2025-02':dict(layer=1,month='2024-11')}
        dates = [dict(date='2025-02',shift=str(shift),status='failed') for shift in s.b.P['offsets']]
        self.assertEqual(s.accepted(data,([],dates,[]))[1],{})
        with self.assertRaisesRegex(ValueError,'Accepted branch support only'):
            s.accepted(data,([],dates,[dict(date='2025-02',shift='0')]))

    def test_short_or_degenerate_windows_have_no_comparison(self):
        a = np.zeros((5,2))
        self.assertIsNone(s.joint_order(a,a,a))
        self.assertIsNone(s.joint_order(a[:2]+1,a[:2],a[:2]))
        self.assertEqual(s.joint_order(a+1,a,a),'tied')

    def test_certified_scores_include_expanded_counts(self):
        score = dict(n=3,trials=24,expanded_trials=48,expanded_zero=0,monthly_free_zero=0.)
        original = dict(common=3,groups={'case':{'steel_all':{
            'available':dict(score=score),'intersection':None}}})
        certified = dict(paired=3,tests={'case':{'steel_all':{
            'available':score.copy(),'intersection':None}}})
        s.check_baseline(dict(original=original),certified)
        certified['tests']['case']['steel_all']['available']['expanded_trials'] = 24
        with self.assertRaisesRegex(ValueError,'Unchanged original scores'):
            s.check_baseline(dict(original=original),certified)


if __name__=='__main__':
    unittest.main()
