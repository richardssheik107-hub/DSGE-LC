"""Synthetic signed inputs for #655. No private archive or tree solver."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.lc_evidence import dispatch_warm_pool as job


def projected(k, mean):
    margins = [dict(month=j, n=8**j, net=1., gross=1., min_debt=1., binding=0, over=0,
                    nonpositive=0, zero=0) for j in range(7)]
    maxima = dict(budget=0., resources=0., settlement=0., raw=0., scaled=0.)
    maxima.update(dict.fromkeys(job.previous.alt.guard.leaf.WORKER_KEYS, 0.))
    checks = [dict(sign=s, fraction=1., branches=job.six.EDGES, passed=True,
                   margins=margins, maxima=maxima, minima=dict(collateral=1., strict=1., wealth=1.),
                   failed={}, bad={}, limit=0., worker_binding=int(k in (4, 5)))
              for s in (2*k+1, 2*k)]
    return dict(passed=True, after=dict(mean=mean), checks=checks)


class WarmPool(unittest.TestCase):
    def setUp(self):
        root = self.root = job.ROOT.parent/'synthetic655'
        cases, attempts = [], []
        files = self.files = {job.prior.INTERIOR: dict(attempts=attempts), job.old.PUBLIC: 'original',
                              root/'high636.json': dict(summary='original', market=None, cases=cases)}
        records = self.records = {}
        for k in range(8):
            folder = root/'runs636'/f'pair{k}' if k else root/'runs627/both/rank0'
            four, five, six = [1., -2., -1., 0.], [0., 2., 1., 1.], [k, -k, k-3, 1.e-10]
            after = projected(k, six)
            receipt = str(folder/'review.json')
            case = dict(pair=k, passed=k not in (4, 5), receipt=receipt)
            cases.append(case)
            head = dict(id=636, pair=k, reference=cases[0]['receipt'], four=dict(mean=four),
                        five=dict(mean=five)) if k else dict(id=627, rank=0, before=dict(mean=five))
            files[folder/'registration.json'] = dict(head, arm='both', sha256_lf='code')
            if case['passed']:
                records[folder] = (dict(passed=True, after=after['after']), f'original{k}')
                case.update(means=[four, five, six], paths=[[m]*8 for m in (four, five, six)])
                files[root/f'interior645_{k}.json'] = dict(after, id=645, pair=k, receipt=receipt,
                                                           sha256_lf='code')
                attempts.append(dict(pair=k, route='rechecked', passed=True, peak=0., bound=0,
                                     strict_min=1., worker=0.))
            else:
                records[folder] = (dict(passed=False), f'original{k}')
                folder = root/'runs654'/f'pair{k}'
                source = root/f'violation637_{k}.json'
                issues = dict(debt_W={'6': dict(rows=[2])})
                files[source] = dict(id=637, receipt=receipt, sha256_lf='code',
                                     results=[dict(sign=s, issues=issues) for s in (2*k+1, 2*k)])
                files[folder/'registration.json'] = dict(id=654, pair=k, source=str(source),
                                                          prior=receipt, offending=1, derivative=0.,
                                                          initialization=dict(converged=True),
                                                          parent_sha=f'original{k}', sha256_lf='code')
                records[folder] = (after, f'new{k}')

    def replay(self):
        with patch.object(job, 'read', side_effect=self.files.__getitem__), \
                patch.object(job, 'digest', side_effect=str), \
                patch.object(job, 'fingerprints', return_value='code'), \
                patch.object(job.prior, 'verify'), \
                patch.object(job.previous, 'record', side_effect=lambda d, h, k: self.records[d]) as calls:
            result = job.pool(self.root, [Path('warm')])
            self.assertEqual([c.args[2] for c in calls.call_args_list], [0, 1, 2, 3, 4, 4, 5, 5, 6, 7])
            return result

    def test_all_eight_and_private_mean(self):
        public, mean = self.replay()
        self.assertEqual(public['passed'], 8)
        self.assertEqual(public['uniform'], dict(signs=[[1,-1,-1,0], [0,1,1,1], [1,-1,1,0]],
                         changes=[[1.,4.,2.,1.], [3.5,5.5,.5,1.-1.e-10]], draws=[8,0,3]))
        self.assertEqual(mean, [3.5,-3.5,.5,1.e-10])
        self.assertNotIn('mean', json.dumps(public, allow_nan=False))
        self.assertNotIn('paths', json.dumps(public))

    def test_signed_numerical_failure_never_averaged(self):
        self.records[self.root/'runs654/pair4'] = dict(passed=False, error='numerical'), None
        public, mean = self.replay()
        self.assertEqual((public['passed'], public['uniform'], mean), (7, None, None))

    def test_signed_rejection_never_averaged(self):
        audit, _ = self.records[self.root/'runs654/pair5']
        audit.update(passed=False, after=None)
        for c in audit['checks']:
            c.update(passed=False, bad=dict(strict=-.2))
            c['minima']['strict'] = -.2
        public, mean = self.replay()
        self.assertEqual((public['passed'], public['uniform'], mean), (7, None, None))

    def test_missing_or_duplicate_pair(self):
        cases = self.files[self.root/'high636.json']['cases']
        cases.pop()
        with self.assertRaises(ValueError):
            self.replay()
        cases.append(cases[-1])
        with self.assertRaises(ValueError):
            self.replay()

    def test_stale_or_mismatched_correction(self):
        head = self.files[self.root/'runs654/pair5/registration.json']
        for key in ('id', 'pair', 'source', 'parent_sha', 'prior', 'offending', 'sha256_lf'):
            with self.subTest(key=key), patch.dict(head, {key:'stale'}), self.assertRaises(ValueError):
                self.replay()

    def test_altered_original_or_missing_sign(self):
        case = self.files[self.root/'high636.json']['cases'][0]
        with patch.dict(case, receipt='stale'), self.assertRaises(ValueError):
            self.replay()
        checks = self.records[self.root/'runs654/pair4'][0]['checks']
        checks[1]['branches'] -= 1
        with self.assertRaises(ValueError):
            self.replay()


if __name__ == '__main__':
    unittest.main()
