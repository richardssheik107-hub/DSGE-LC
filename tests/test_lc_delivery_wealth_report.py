"""Synthetic #504/#505 ledger checks. No campaign outputs are accessed."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_wealth_report as report
from tests.test_lc_delivery_prior_resource import artificial


def example(shock=None):
    t,x,u = artificial()
    t.ix,t.mode,month = report.KEYS[0]
    if shock is not None:
        u[:,10] = shock
    result = report.w.resource.independent(t,x,u)
    record = dict(ix=str(t.ix),mode=t.mode,month=month,outcome='complete',
                  status=result['status'],history_status=result['history_status'],
                  registered_status=result['registered_status'],
                  evidence=json.dumps(result,sort_keys=True,allow_nan=False))
    return (t,month,x,u),record


def missing(i,m,d,cause='missing_pair'):
    entry = SimpleNamespace(ix=i,mode=m),d,None,None,cause
    before = dict(ix=str(i),mode=m,month=d,outcome=cause,status='not_tested',
                  history_status='not_tested',registered_status='not_tested',evidence='')
    return entry,before


class WealthReportTests(unittest.TestCase):
    def test_net_change_uses_the_same_alternative_set(self):
        # One case fails on signed histories alone, another already fails on all alternatives.
        cases = [report.probe(*example(v)) for v in (None,-1.,4.)]
        self.assertEqual([(row['resource'],row['resource_history']) for row in cases],
                         [('compatible','compatible'),('compatible','contradicted'),
                          ('contradicted','contradicted')])
        for row in cases:
            values = json.loads(row['evidence'])
            self.assertEqual(set(values['branches']),set(report.w.OPEN+report.w.HISTORY))
            self.assertEqual(values['status'],row['status'])
            self.assertEqual(values['history_status'],row['history_status'])
        stats = report.summarize(cases)
        self.assertEqual((stats['new_single'],stats['new_history']),(2,1))
        self.assertNotIn('old_face',json.dumps(stats))

    def test_changed_policy_date_or_signed_evidence_is_rejected(self):
        entry,row = example(-1.)
        for changes in ({'ix':'3'},{'mode':'near'},{'month':report.KEYS[1][2]},
                        {'history_status':'compatible'},{'status':'contradicted'}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                report.probe(entry,dict(row,**changes))
        for name in report.w.OPEN+report.w.HISTORY:
            altered = json.loads(row['evidence'])
            del altered['branches'][name]
            with self.subTest(missing=name),self.assertRaises(ValueError):
                report.probe(entry,dict(row,evidence=json.dumps(altered)))

    def test_failed_pairs_cannot_become_candidates(self):
        entry,row = missing(*report.KEYS[0])
        failed = report.probe(entry,row)
        self.assertTrue(all(failed[field]=='not_tested' for field in report.FIELDS))
        self.assertEqual(report.summarize([failed])['missing'],1)
        success,observed = example()
        with self.assertRaises(ValueError):
            report.probe(success,row)
        with self.assertRaises(ValueError):
            report.probe(entry,observed)
        with self.assertRaises(ValueError):
            report.probe((*entry[:2],success[2],None,'missing_pair'),row)

    def test_failure_cause_cannot_change_between_ledgers(self):
        entry,before = missing(*report.KEYS[0],cause='solver_failed')
        report.probe(entry,before)
        for cause in ('missing_pair','prior_condition','future_condition','verification_failed'):
            with self.subTest(cause=cause),self.assertRaises(ValueError):
                report.probe((*entry[:4],cause),before)

    def test_wealth_rows_cannot_relabel_resource_branch_or_budget(self):
        source,table = [],[]
        for i,k in enumerate(report.KEYS):
            entry,before = example(-1.) if i==0 else missing(*k)
            source.append(before)
            table.append(report.probe(entry,before))
        report.check(table,source)
        for changes in ({'resource_history':'compatible'},{'resource':'contradicted'},
                        {'status':'compatible'},{'mode':'near'}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                report.check([dict(table[0],**changes),*table[1:]],source)
        for name in report.w.OPEN+report.w.HISTORY:
            for field in ('resource_status','old_face'):
                altered = json.loads(table[0]['evidence'])
                branch = altered['branches'][name]
                if field=='resource_status':
                    branch[field] = ('compatible' if branch[field]=='contradicted' else 'contradicted')
                else:
                    branch[field] += .1
                wrong = dict(table[0],evidence=json.dumps(altered))
                with self.subTest(branch=name,field=field),self.assertRaises(ValueError):
                    report.check([wrong,*table[1:]],source)

    def test_prior_binds_both_checkpoint_tasks_and_family(self):
        base = Path('synthetic')
        old = base/'budgetsA',base/'budgetsB'
        new = base/'resourcesA',base/'resourcesB'
        with patch.object(report.job,'pair',side_effect=[old,new]) as fetch,patch.object(
                report.job.resource,'compare',return_value=dict(source=489)) as compare:
            with self.assertRaises(ValueError):
                report.prior(base,495)
            self.assertEqual([call.args for call in fetch.call_args_list],
                             [(base,'budgets',495),(base,'resources',495)])
            compare.assert_called_once_with(*new,antecedent_dirs=old)

    def test_reject_missing_or_duplicate_balance_even_when_all_failed(self):
        pairs = [missing(*item) for item in report.KEYS]
        entries = [x for x,_ in pairs]
        before = [x for _,x in pairs]
        self.assertEqual(len(entries),104)
        for forged in (entries[:-1],[entries[0],*entries[:-1]]):
            with patch.object(report,'prior',return_value=(Path('A'),Path('B'))), \
                    patch.object(report,'rows',return_value=before), \
                    patch.object(report.job.cv,'families',return_value=forged), \
                    patch.object(report,'finish') as commit:
                with self.assertRaises(ValueError):
                    report.run(Path('study'),Path('base'),Path('synthetic'),None,'B',489)
                commit.assert_not_called()

    def test_compare_rejects_swapped_replica_or_changed_source(self):
        records = [report.probe(*missing(*k)) for k in report.KEYS]
        parents = (Path('resourcesA'),Path('resourcesB'))
        before = [missing(*item)[1] for item in report.KEYS]
        logs = {v:dict(id=505,source=489,version=v,resource_sha256='same',sha256_lf={},
                       local_sha256={'wealth.csv':'stable'},summary=report.summarize(records)) for v in 'AB'}

        def compare(change):
            def read(path):
                v = path.parent.name[-1]
                return dict(deepcopy(logs[v]),**(change if v=='B' else {}))

            def rows(path,*args,**kwargs):
                return before if path.name=='resources.csv' else records

            with patch.object(report,'prior',return_value=parents),patch.object(report,'read',side_effect=read), \
                    patch.object(report,'sources',return_value={}),patch.object(report,'digest',return_value='same'), \
                    patch.object(report,'rows',side_effect=rows):
                return report.compare(Path('synthetic'),489)

        self.assertEqual(compare({})['summary']['missing'],104)
        for changed in ({'version':'A'},{'source':495},{'resource_sha256':'other'},{'id':504}):
            with self.subTest(changed=changed),self.assertRaises(ValueError):
                compare(changed)


if __name__=='__main__':
    unittest.main()
