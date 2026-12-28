from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from scripts.lc_evidence import dispatch_advance_release as release, dispatch_revoke_release as revoke


FOLDER = Path('synthetic_attempt')
START = {'limit': .02}


def attempt(num, depth):
    n = 8**depth
    parents = (4096-n)//7
    counts = dict(roots=n, depth=4-depth, parents=parents, signed_parents=2*parents,
                  edges=32*parents, leaves=4096, nodes=4*(parents+4096)-2*n, terminal_nodes=16384)
    fields = ['raw','scaled','ledger','transition','leaf_raw','leaf_scaled','dispatch_order']
    trial = dict(sha='synthetic', trace=[dict(alpha=0.,**START),dict(alpha=1.,limit=1.e-12)])
    audit = dict(counts=counts, passed=True, limit=1.e-12, failed={}, bad={},
                 minima=dict.fromkeys(('strict','collateral','debt_W','debt_I','wealth'),.1))
    if num == 664:
        prefix = (n-1)//7
        counts.update(option_endpoints=2*n,option_edges=32*n)
        audit.update(early=dict(roots=1,depth=depth,parents=prefix,signed_parents=2*prefix,
                                edges=32*prefix,leaves=n), choice=dict(lower=n-2,interior=1,upper=1))
        fields += ['advance_order_raw','advance_order_scaled','advance_multiplier','advance_stationarity',
                   'advance_allocation','defer_kkt','defer_reversal']
    else:
        fields += ['revoke_booked_delivery']
    audit['maxima'] = dict.fromkeys(fields,1.e-12)
    return FOLDER,dict(first=START),trial,audit


def panel(num):
    return {(d,k):attempt(num,1+int(d==21)) for d in range(22) for k in range(8)}


class AdvanceReleaseTests(TestCase):
    def validate(self, num, j, row):
        folder,head,trial,audit = row
        with (patch.object(release,'read',return_value=trial) as read,
              patch.object(release.solve,'receipt',return_value=audit) as receipt):
            result = release.validate(num,folder,head,j)
        read.assert_called_once_with(folder/'trial.json')
        receipt.assert_called_once_with(folder,head,4 if num==664 else 4-j)
        return result

    def test_validate_rebuilds_both_suffixes_and_announced_prefix(self):
        for num in (664,666):
            for j in (1,2):
                with self.subTest(num=num,j=j):
                    row = attempt(num,j)
                    self.assertEqual(self.validate(num,j,row),row[2:])
                    for field in ('roots','edges','leaves','nodes','terminal_nodes'):
                        with patch.dict(row[3]['counts'],{field:0}), self.assertRaisesRegex(ValueError,'signed suffixes'):
                            self.validate(num,j,row)
        row = attempt(664,2)
        for item,change in ((row[3]['early'],{'edges':0}),(row[3]['counts'],{'option_edges':0}),
                            (row[3]['choice'],{'interior':True})):
            with patch.dict(item,change), self.assertRaisesRegex(ValueError,'option census'):
                self.validate(664,2,row)

    def test_validate_keeps_exception_and_checks_submitted_verdict(self):
        folder,head,trial,audit = attempt(666,1)
        error = dict(error='FloatingPointError',trace=trial['trace'][:1])
        self.assertEqual(self.validate(666,1,(folder,head,error,dict(passed=False,error=error['error'])))[1],
                         dict(passed=False,error='FloatingPointError'))
        with self.assertRaisesRegex(ValueError,'Retained failure'):
            self.validate(666,1,(folder,head,error,dict(passed=False,error='RuntimeWarning')))
        with self.assertRaisesRegex(ValueError,'One trial'):
            self.validate(666,1,(folder,head,dict(trial,error='FloatingPointError'),audit))
        with self.assertRaisesRegex(ValueError,'One trial'):
            self.validate(666,1,(folder,head,dict(trial,trace=[dict(alpha=1.,**START)]),audit))
        hi = audit['maxima']
        hi['revoke_booked_delivery'] = 1.
        with self.assertRaisesRegex(ValueError,'Same verdict'):
            self.validate(666,1,(folder,head,trial,audit))
        audit.update(passed=False,failed={'revoke_booked_delivery':1.})
        self.assertFalse(self.validate(666,1,(folder,head,trial,audit))[1]['passed'])
        del hi['revoke_booked_delivery']
        with self.assertRaisesRegex(ValueError,'Audited fields'):
            self.validate(666,1,(folder,head,trial,audit))

    def test_tally_preserves_three_verdicts_and_no_partial_choices(self):
        rows = panel(664)
        folder,head,trial,audit = rows[0,0]
        rows[0,0] = folder,head,dict(error='FloatingPointError',trace=trial['trace'][:1]),dict(passed=False)
        failed = rows[0,1][3]
        failed.update(passed=False,failed={'advance_stationarity':.1},bad={'debt_W':0.})
        result = release.tally(rows)
        self.assertEqual((result['attempts'],result['passed'],result['numerical_errors']),(176,174,1))
        self.assertEqual(result['targets'],1856-8)
        self.assertEqual(result['terminal_checks'],175*16384)
        self.assertEqual(result['failed_checks'],['advance_stationarity','debt_W'])
        self.assertIsNone(result['choice'])
        release.check(result,664)
        for key in ('internal','targets','edges','terminal_checks'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                release.check(dict(result,**{key:176 if key=='internal' else result[key]+1}),664)
        with self.assertRaisesRegex(ValueError,'No partial comparison'):
            release.check(dict(result,choice={'lower':1856,'interior':0,'upper':0}),664)

    def test_check_distinguishes_full_announced_and_revoked_censuses(self):
        announced = release.tally(panel(664))
        revoked = release.tally(panel(666))
        release.check(announced,664)
        release.check(revoked,666)
        self.assertEqual(announced['edges'],32*585*176)
        self.assertEqual(revoked['edges'],32*((4096*176-1856)//7))
        self.assertEqual(sum(announced['choice'].values()),1856)
        self.assertIsNone(revoked['choice'])
        for key,bad in (('attempts',175),('edges',revoked['edges']),('targets',1857),
                        ('terminal_checks',0),('worst_residual',1.),('strict_min',0.)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                release.check(dict(announced,**{key:bad}),664)
        with self.assertRaisesRegex(ValueError,'All announced choices'):
            release.check(dict(announced,choice=dict(lower=1855,interior=True,upper=0)),664)
        with self.assertRaisesRegex(ValueError,'No partial comparison'):
            release.check(dict(revoked,choice=announced['choice']),666)

    def test_revoked_release_requires_complete_source_and_matching_control(self):
        old = dict(summary=release.tally(panel(664)))
        body = dict(id=666,source='code',summary=release.tally(panel(666)))
        with (patch.object(revoke,'read',return_value=old),patch.object(release,'verify'),
              patch.object(revoke,'signature',return_value='code')):
            self.assertEqual(revoke.verify(body),release.source.hash_object(body))
            with self.assertRaisesRegex(ValueError,'original trees accepted'):
                revoke.verify(dict(body,source='other code'))
            mismatched = deepcopy(body)
            mismatched['summary']['edges'] = old['summary']['edges']
            with self.assertRaisesRegex(ValueError,'Complete admissible panel'):
                revoke.verify(mismatched)
            old['summary']['passed'] = 175
            with self.assertRaisesRegex(ValueError,'original trees accepted'):
                revoke.verify(body)
