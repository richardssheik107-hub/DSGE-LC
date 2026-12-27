"""Synthetic #645 eligibility, projection and replay checks. No solved trees."""
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_uniform_solve as job


def example(pair):
    margins = [dict(month=j, n=8**j, net=1., gross=1., min_debt=1., binding=0, over=0,
                    nonpositive=0, zero=0) for j in range(7)]
    maxima = dict(budget=0., resources=0., settlement=0., raw=0., scaled=0.)
    minima = dict(collateral=1., strict=-.2, wealth=1.)
    checks, results = [], []
    for sign in (2*pair+1, 2*pair):
        checks.append(dict(sign=sign, fraction=1., branches=job.six.EDGES, passed=False,
                           margins=deepcopy(margins), maxima=maxima, minima=minima,
                           failed={}, bad=dict(strict=-.2), limit=0.))
        leaf = dict(rows=[1,3], worst=3, minimum=-.2)
        results.append(dict(sign=sign, minimum=-.2, issues={'debt_W':{'6':leaf}}))
    return dict(passed=False, checks=checks), dict(id=637, receipt='review', sha256_lf='code',
        results=results, summary=job.check.summarize(results))


class UniformSolve(unittest.TestCase):
    @patch.object(job, 'fingerprints', return_value='code')
    def test_only_nonreserved_pairs_with_both_negative_signs(self, _):
        for pair in (1,2,3,5,6,7):
            self.assertEqual(job.offending(pair, *example(pair), 'review'), [1,3])
        for pair in (0,4,8,True):
            with self.assertRaises(ValueError):
                job.offending(pair, *example(pair), 'review')
        for case in ('accepted','wrong_receipt','dynamic','other_margin','other_sign',
                     'address','nonpositive','numerical','incomplete','missing_tree'):
            with self.subTest(case=case), self.assertRaises(ValueError):
                audit, item = example(7)
                low = item['results'][1]
                if case == 'accepted':
                    audit['passed'] = True
                if case == 'wrong_receipt':
                    item['receipt'] = 'unrelated'
                if case == 'dynamic':
                    low['issues']['debt_W']['5'] = low['issues']['debt_W'].pop('6')
                if case == 'other_margin':
                    low['issues']['debt_I'] = low['issues'].pop('debt_W')
                if case == 'other_sign':
                    low['sign'] = 15
                if case == 'address':
                    low['issues']['debt_W']['6']['rows'] = [2,3]
                if case == 'nonpositive':
                    audit['checks'][0]['margins'][2]['nonpositive'] = 1
                if case == 'numerical':
                    audit['checks'][1]['limit'] = 2.e-8
                if case == 'incomplete':
                    audit['checks'][0]['branches'] -= 1
                if case == 'missing_tree':
                    del audit['checks']
                item['summary'] = job.check.summarize(item['results'])
                job.offending(7, audit, item, 'review')

    def test_prepare_uses_failed_controls_and_only_changes_worker_row(self):
        base, root = Path('old'), Path('new')
        audit, diagnostic = example(5)
        trial = dict(sha='tree', trace=[dict(limit=0.)])
        x, v = [np.zeros((4,27))], [np.ones((4,32))]
        key = dict(sign=11)
        original, projected = np.zeros((2,32)), np.zeros((2,32))
        projected[:,10] = [-.1,-.2]
        def load(file):
            return {'trial.json':trial, job.REG.name:{'id':645}, 'violation637_5.json':diagnostic}[file.name]
        for changed in (False, True):
            projected[0,9] = float(changed)
            t = SimpleNamespace(s=x[0][0], residual=lambda *args: None)
            with patch.object(job,'read', side_effect=load), patch.object(job,'fingerprints',return_value='code'), \
                    patch.object(job,'digest',side_effect=lambda p:'review' if p.name=='review.json' else 'report'), \
                    patch.object(job.high,'prepare',return_value=(t,key,None,{})), \
                    patch.object(job.six,'signed',return_value=audit), patch.object(job.six,'trace'), \
                    patch.object(job.six,'load',return_value=(x,v)), \
                    patch.object(job.six.d5.model,'installed',return_value=nullcontext()), \
                    patch.object(job.tp,'terminal',return_value=nullcontext()), \
                    patch.object(job.previous,'verify_projection',return_value=1.e-15) as verify, \
                    patch.object(t,'residual',side_effect=[original,projected]):
                if changed:
                    with self.assertRaises(AssertionError):
                        job.prepare(base, root, 5, 'B')
                    continue
                _, _, seed, header = job.prepare(base, root, 5, 'A')
                self.assertIs(seed,v)
                verify.assert_called_once_with(t,x[-1],v[-1],[1,3])
                self.assertEqual(header, dict(id=645,pair=5,source='report',sha256_lf='code',
                                              offending=2,derivative=1.e-15,initial_peak=.2))

    def test_guard_requires_pair_specific_signs_and_all_edges(self):
        checks = example(7)[0]['checks']
        trial = dict(sha='tree',trace=[dict(limit=0.)])
        with patch.object(job,'read',return_value=trial), patch.object(job,'digest',return_value='digest'), \
                patch.object(job.six,'trace'), patch.object(job.six,'load',return_value=([],[])), \
                patch.object(job.guard,'verify',return_value=checks), patch.object(job.six.d5,'snapshot') as snap:
            result = job.inspect(None, Path('new'), dict(sign=15))
            self.assertFalse(result['passed'])
            self.assertIsNone(result['after'])
            snap.assert_not_called()
            with self.assertRaises(ValueError):
                job.inspect(None, Path('new'), dict(sign=11))
            checks[1]['branches'] -= 1
            with self.assertRaises(ValueError):
                job.inspect(None, Path('new'), dict(sign=15))

    def test_verify_uses_B_and_never_corrects_or_replaces_A(self):
        head = dict(sha256_lf='code',source='report')
        record = dict(passed=False,error='numerical')
        base, root = Path('old'), Path('new')
        folder = root/'runs645/pair5'
        with patch.object(job,'prepare',return_value=(None,{},None,head)) as prepare, \
                patch.object(job,'inspect',return_value=record), patch.object(job.six,'correct') as solve, \
                patch.object(job.six.d5.model,'installed',return_value=nullcontext()), \
                patch.object(job.tp,'terminal',return_value=nullcontext()), patch.object(job.six,'signed') as signed, \
                patch.object(job,'read',side_effect=[head,record]), patch.object(job,'write_json') as save, \
                patch.object(job,'fingerprints',return_value='code'), patch.object(job,'digest',return_value='report'), \
                patch.object(Path,'exists',return_value=False), redirect_stdout(StringIO()):
            job.run(base, root, 5, 'verify', 6)
            prepare.assert_called_once_with(base,root,5,'B')
            solve.assert_not_called()
            save.assert_called_once_with(folder/'review.json',dict(edition='B',source='report',audit='report',passed=False))
            signed.assert_called_once_with(folder,head)
