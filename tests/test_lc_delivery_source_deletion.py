"""#507. Synthetic input ledgers only. No access to stored monthly outcomes."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_source_deletion as src
from tests.test_lc_delivery_news_score import OBSERVED, branches


def synthetic(source):
    dates = src.DATES[:7]
    old = {d:list(branches(d,source==495,varying=True)) for d in dates}
    new = {d:list(branches(d,True,varying=True)) for d in dates}
    for group in new.values():
        for row in group:
            row['c_q'] *= 1.03
    observed = {d:dict(OBSERVED,steel=.04+i*.01) for i,d in enumerate(dates)}
    policies,status = {},[]
    for i,name in enumerate(src.POLICIES):
        kept = {d:v for d,v in new.items() if d in dates[i:]}
        policies[name] = old,kept
        for d in (*src.DATES,*src.news.TAIL.DATES):
            if source==492:
                row = dict(fixed=str(d in old),news=str(d in kept))
            else:
                row = dict(signed_missing=str(0 if d in old else 64),
                           corrected_missing=str(0 if d in kept else 64),paired=str(d in kept))
            status.append(dict(policy=name,date=d,**row))
    engine = src.news if source==492 else src.rescore
    scores,ledger = engine.study_scores(observed,policies)
    return dict(id=source,scores=scores),status,ledger


class SourceDeletionTests(unittest.TestCase):
    def test_opening_makes_a_registered_robust_gain_reverse(self):
        dates = src.DATES[:6]
        actual = np.full((6,4),.1)
        old,new = actual.copy(),actual.copy()
        old[:3] += .1
        new[3:] += .05
        original = src.news.contrast(actual,old,new,dates)
        result,trace = src.checks(actual,old,new,dates,original)
        self.assertTrue(result['original_robust'] and result['adjacent_robust'])
        self.assertEqual(result['adjacent_wins'],7)
        self.assertFalse(result['opening_robust'])
        trial = next(r for r in trace if r['source_month']==dates[0] and r['rule']=='opening')
        self.assertEqual(trial['removed'],'|'.join(dates[:3]))
        self.assertAlmostEqual(trial['joint_gain'],-.5)
        self.assertAlmostEqual(trial['den_output'],.03)
        self.assertAlmostEqual(trial['normalized_gain'],-.25)

    def test_shared_balance_gap_and_out_of_window_sources(self):
        self.assertEqual(src.dependencies('2024-08','opening'),{'2024-06','2024-07','2024-08'})
        self.assertEqual(src.dependencies('2025-05','opening'),{'2025-03','2025-04','2025-05'})
        dates = ['2025-12','2026-01','2026-02','2026-03']
        self.assertEqual(src.dependencies(dates[-1],'opening'),set(dates)-{'2026-01'})
        self.assertEqual(src.dependencies(dates[-1],'span'),set(dates))
        keys,keep = src.masks(dates,'opening')
        self.assertFalse(keep[keys.index('2025-12')].any())
        self.assertTrue(keep[keys.index('2026-01'),-1])
        self.assertIn('2025-08',src.dependencies(src.market.WINDOWS['after_sep25'][0],'opening'))

    def test_no_gain_credit_from_empty_or_uninformative_deletions(self):
        dates = src.DATES[:4]
        y = np.ones((4,4))
        y[2:,1] = 0.
        result,trace = src.deletion(y,2.*y,y,dates,'opening')
        self.assertFalse(result['robust'])
        bad = [r for r in trace if not r['informative']]
        self.assertTrue(bad)
        self.assertTrue(all(not r['win'] and r['joint_gain'] is None for r in bad))
        empty = np.empty((0,4))
        self.assertIsNone(src.deletion(empty,empty,empty,[],'span')[0]['robust'])

    def test_both_original_score_schemas_and_partial_cross_policy_intersection(self):
        for source in (492,495):
            with self.subTest(source=source):
                report,status,ledger = synthetic(source)
                summary,trace = src.replay(report,status,ledger)
                self.assertEqual(len(summary),4*2*3*2*5*3)
                self.assertTrue(all(r['original_robust']==r['adjacent_robust'] for r in summary))
                self.assertTrue(all(r['paired']==4 for r in summary
                                    if r['cohort']=='common' and r['window']=='all'))
                self.assertTrue(all(r['paired']==0 and r['opening_robust'] is None for r in summary
                                    if r['window']=='after_sep25'))
                self.assertTrue(trace)
                with self.assertRaisesRegex(ValueError,'Complete forecast grid'):
                    src.index(source,status,ledger[:-1])
                with self.assertRaisesRegex(ValueError,'Unique row'):
                    src.index(source,status,ledger+[ledger[0]])
                with self.assertRaisesRegex(ValueError,'Complete score status'):
                    src.index(source,status[:-1],ledger)

    def test_both_replays_are_required_before_writing(self):
        report = dict(id=495,local_sha256={'status.csv':'digest','monthly.csv':'digest'})
        with (patch.object(src.rescore,'compare',return_value=dict(id=495,arms=src.rescore.ARMS)),
              patch.object(src,'digest',return_value='audit'),
              patch.object(src,'read',return_value=report),
              patch.object(src,'rows',return_value=[]),
              patch.object(src,'replay',side_effect=[([],[]),([{}],[])]),
              patch.object(src,'private_directory') as output):
            with self.assertRaisesRegex(ValueError,'Same A/B'):
                src.run(Path('A'),Path('B'),Path('unused'))
            output.assert_not_called()


if __name__=='__main__':
    unittest.main()
