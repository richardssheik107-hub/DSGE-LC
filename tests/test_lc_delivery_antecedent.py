"""No archives or private quantities required for the joint disclosure tests."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_antecedent as a
from tests.test_lc_delivery_collateral import inherited


def missing(i,mode):
    t = SimpleNamespace(ix=i,mode=mode)
    for month in reversed(a.MONTHS):
        yield t,month,None,None


def signed(source=489,*,budget='compatible',peak=.2):
    t,x,u = inherited()
    t.ix,t.mode = 1,'free'
    x[:,14] = 0.
    production = SimpleNamespace(independent=lambda *args: dict(
        status='compatible',reason='necessary_only',history_status='compatible',
        history_reason='necessary_only',anchor_status='contradicted',equal_feed_status='ineligible'))
    worker = SimpleNamespace(independent=lambda *args:dict(
        status=budget,reason='insufficient_worker_budget' if budget=='contradicted' else 'necessary_only'))
    with patch.object(a,'modules',return_value=(production,worker)), patch.object(
            a,'prior',return_value=dict(plan=peak,portfolio=0.,excess=0.,peak=peak)), patch.object(
            a.reverse.parent,'necessary',return_value=dict(plan=peak,all_owners=0.,kkt=0.,plan_outside=0)):
        return a.inspect(source,t,a.MONTHS[0],x,u)


class AntecedentTests(unittest.TestCase):
    def test_calendar_and_explicit_coverage(self):
        self.assertEqual(len(set(a.KEYS)),104)
        self.assertEqual(a.MONTHS.count('2025-12'),1)
        self.assertNotIn('2026-01',a.MONTHS)
        self.assertNotIn('2025-02',a.MONTHS)
        stream = [r for group in a.DESIGNS for r in missing(*group)]
        for bad in (stream[:-1],stream+[stream[0]]):
            with self.assertRaises(ValueError):
                a.run(489,'A',bad,Path('unused'))
        with patch.object(a,'sources',return_value=[]),patch.object(a,'private_directory'),patch.object(
                a,'finish',side_effect=lambda folder,record,tables:tables):
            table = a.run(489,'B',missing,Path('unused'))['antecedents.csv']
        self.assertEqual(tuple((r['ix'],r['mode'],r['month']) for r in table),a.KEYS)
        self.assertEqual(a.summary(table)['outcomes']['missing_pair'],104)

    def test_assigned_prior_failure_does_not_suppress_incremental_screen(self):
        row = signed(budget='contradicted')
        self.assertEqual(row['outcome'],'complete')
        result = a.summary([row])
        self.assertEqual(result['prior_failed']['budget_added'],1)
        self.assertEqual(result['prior_compatible']['n'],0)
        self.assertEqual(result['status']['anchor']['contradicted'],1)
        self.assertEqual(result['all_signed']['either_excluded'],0)
        self.assertEqual(result['all_signed']['any_excluded'],1)
        self.assertEqual(signed(source=495)['outcome'],'prior_not_closed')
        self.assertEqual(signed(source=495,peak=0.)['outcome'],'complete')

    def test_private_message_and_numeric_details_do_not_enter_aggregate(self):
        failed = a.inspect(495,SimpleNamespace(ix=1,mode='near'),a.MONTHS[2],None,None,'private case')
        info = a.summary([failed,signed()])
        self.assertEqual(info['outcomes']['other_failure'],1)
        public = json.dumps(info)
        for field in ['private case','kappa_minus','spot_sup','toll_lower',a.MONTHS[2]]:
            self.assertNotIn(field,public)

    def test_near_limit_can_have_distinct_valuations(self):
        t,x,u = inherited()
        t.m.c0 = SimpleNamespace(q=1.,spot=1.)
        t.mode,t.volume,t.unit = 'near',.5,1.
        x[:,14:16] = [-.5,0.]
        x[:,16] = 1.5
        x[:,17] = 1.
        # Give I and F opposite price valuations, D stays exactly at F.
        u[:,10] = -u[:,8]
        v = a.prior(t,x,u)
        self.assertLess(v['peak'],a.reverse.EPS)
        t.mode = 'free'
        self.assertGreater(a.prior(t,x,u)['portfolio'],a.reverse.EPS)

    def test_compare_blocks_mixed_sources_and_mismatched_private_rows(self):
        table = [a.inspect(489,*r) for k in a.DESIGNS for r in reversed(list(missing(*k)))]
        logs = [dict(version=v,source=489,sha256_lf={},inputs=[],
                     local_sha256={'antecedents.csv':'same'}) for v in 'AB']

        def report(left,right):
            with patch.object(a,'read',side_effect=logs),patch.object(a,'digest',return_value='same'), \
                    patch.object(a,'rows',side_effect=[left,right]),patch.object(a,'sources',return_value=[]), \
                    patch.object(a,'fingerprints',return_value={}):
                return a.compare('A','B')

        self.assertEqual(report(table,table)['totals']['n'],104)
        changed = deepcopy(table)
        changed[0]['detail'] = 'different failure'
        with self.assertRaises(ValueError):
            report(table,changed)
        logs[1]['source'] = 495
        with self.assertRaises(ValueError):
            report(table,table)


if __name__=='__main__':
    unittest.main()
