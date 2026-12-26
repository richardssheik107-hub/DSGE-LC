"""Portable #489 tests built from synthetic trees and receipts."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_arrival as a, delivery_arrival_verify as verify
from scripts.lc_evidence.record import fingerprints, read, write_json


class FirstDecision(unittest.TestCase):
    def setUp(self):
        self.signs = np.array(list(product((-1.,1.),repeat=4)))
        self.scales = np.array([.02,.03,.04,.05])
        p = SimpleNamespace(inventory_survival=.95,shock_scales=self.scales,
                            shock_persistence=[.7,.8,.9,.6])
        m = SimpleNamespace(c0=SimpleNamespace(q=1.7,commitment=.5), p=p, e=.2, loss=.95,
                            usable=.8, ded=1., A=1., tau=1., eps=self.signs)
        center = np.zeros(27)
        center[5] = center[19] = m.c0.commitment
        self.t = SimpleNamespace(m=m,center=center,lam=1.,ix=1,mode='free',
                                 measure=lambda x,v: {'limit':1.e-12})

    def test_root_shock_loading_and_inherited_balance(self):
        m = self.t.m
        for k in range(16):
            for scale in (.5,1.):
                x = a.root(self.t,.65,k,scale)
                np.testing.assert_array_equal(x[:4],self.signs[k]*scale*self.scales)
                np.testing.assert_array_equal(x[23:25],0.)
                self.assertAlmostEqual(x[5],m.c0.commitment)
                self.assertAlmostEqual(x[19],m.c0.commitment)
                self.assertAlmostEqual(x[18]+m.e*x[19]/m.loss,.65*m.c0.q)
        for cover, k, scale in [(-1.,1,1.),(.65,-1,1.),(.65,16,1.),(.65,0,.25)]:
            with self.subTest(cover=cover,k=k,scale=scale), self.assertRaises(ValueError):
                a.root(self.t,cover,k,scale)
        self.t.lam = .5
        with self.assertRaisesRegex(ValueError,'Innovation'):
            a.root(self.t,.65,1,1.)

    def test_twins_differ_only_in_persistent_collateral(self):
        t = self.t

        def states(t0, choices):
            result = []
            for level in range(len(choices)):
                x = t0.s.copy()
                x[3] *= .6**level
                result.append(np.tile(x,(8**level,1)))
            return result

        def independent_audit(t0,x,v,cover,k,scale):
            self.assertAlmostEqual(x[0][0,3],self.signs[k,3]*self.scales[3]*scale)
            # The negative twin can fail with the same allocation witness.
            return {'failed':{},'bad':{'collateral':-1.} if k==0 else {}}

        t.s = a.root(t,.65,1,1.)
        v = [None]*5
        x = states(t,v)
        with patch.object(a.b,'states',states), patch.object(a,'audit',independent_audit), \
             patch.object(a.s.d,'margins',return_value=[]):
            rows = a.test(t,x,v,.65,1,1.)
            self.assertEqual([(r['sign'],r['passed']) for r in rows],[(1,True),(0,False)])
            x[2][0,2] += 1.e-7
            with self.assertRaises(AssertionError):
                a.test(t,x,v,.65,1,1.)

    def test_fallback_and_resume_replay(self):
        t = self.t
        t.stamp = {'ix':1,'mode':'free','depth':4}
        calendar = {
            '2025-11':dict(amount=.60,dates=['2026-01'],seed='seed_early'),
            '2025-12':dict(amount=.65,dates=['2026-02','2026-03'],seed='seed_shared'),
            '2026-01':dict(amount=.67,dates=['2026-04'],seed='seed_later')
        }
        calls = []
        def trial(t0,path,cover,k,f,seed,prior):
            calls.append((path.name,cover,k,f,seed,prior))
            success = (cover==.60 or (cover==.65 and path.name!='direct'))
            receipt = dict(passed=success,artifact=path.parent.name+'_'+path.name if success else None)
            write_json(path/'audit.json',receipt)
            return receipt,receipt['artifact']

        def load(t0,path,cover,k,f,prior,recheck):
            receipt = read(path/'audit.json')
            return receipt,receipt['artifact']

        with TemporaryDirectory() as tmp, patch.object(a,'one',trial), \
             patch.object(a,'load',load), patch.object(a,'reference',side_effect=lambda t0,b,i:i['seed']):
            archive = Path(tmp)
            r = a.walk(t,calendar,archive,archive,2,'run')
            self.assertEqual(calls,[
                ('direct',.60,5,1.,'seed_early','seed_early'),
                ('direct',.65,5,1.,'2025-11_direct','2025-11_direct'),
                ('half',.65,5,.5,'seed_shared','seed_shared'),
                ('retry',.65,5,1.,'2025-12_half','2025-12_half'),
                ('direct',.67,5,1.,'2025-12_retry','2025-12_retry'),
                ('half',.67,5,.5,'seed_later','seed_later')
            ])
            self.assertEqual(r['ledger']['2025-12']['dates'],['2026-02','2026-03'])
            self.assertEqual(r['ledger']['2025-12']['attempt'],'retry')
            self.assertIsNone(r['ledger']['2026-01']['attempt'])
            calls.clear()
            self.assertEqual(a.walk(t,calendar,archive,archive,2,'resume'),r)
            self.assertEqual(calls,[])
            index = a.group(archive,1,'free',2)/'index.json'
            altered = deepcopy(r)
            altered['ledger']['2025-12']['dates'].pop()
            index.write_text(json.dumps(altered),encoding='utf8')
            with self.assertRaises(ValueError):
                a.walk(t,calendar,archive,archive,2,'read')


class ArrivalReceipt(unittest.TestCase):
    def certificate(self):
        cases = []
        for ix,mode in verify.keys():
            for pair in range(8):
                cases.append(dict(ix=ix,mode=mode,pair=pair,index='1'*64,setting='2'*64,
                                  attempts=28,accepted_roots=26,dates=27,with_witness=27,
                                  failed={'ValueError':1},maxima=dict(raw=1.e-11,scaled=1.e-11,
                                                                     initial=1.e-13,limit=1.e-11),
                                  minimum=.5,accepted_dynamic_branches=26*2*9360,rows=272,
                                  sha256='3'*64,replicas=['4'*64,'5'*64]))
        totals = {h:sum(z[h] for z in cases) for h in
                  ('attempts','accepted_roots','accepted_dynamic_branches','dates','rows')}
        return dict(id=489,sha256_lf=fingerprints(verify.FILES),cases=cases,totals=totals)

    def test_portable_counts_and_tolerance_guard(self):
        original = self.certificate()
        self.assertEqual(verify.validate(original),original)
        for field,value in [('rows',271),('pair',1),('dates',26),('accepted_dynamic_branches',9360),
                            ('replicas',['4'*64,'4'*64]),('minimum',0.),
                            ('with_witness',26),('index','bad'),('setting','Z'*64),
                            ('replicas',['bad','ids']),('sha256','z'*64),
                            ('minimum',float('nan')),('minimum',float('inf'))]:
            with self.subTest(field=field,value=value):
                r = deepcopy(original)
                r['cases'][0][field] = value
                with self.assertRaises(ValueError):
                    verify.validate(r)
        for value in (-1.,float('nan'),float('inf'),1.e-7):
            with self.subTest(residual=value):
                r = deepcopy(original)
                r['cases'][0]['maxima']['raw'] = value
                with self.assertRaises(ValueError):
                    verify.validate(r)
        r = deepcopy(original)
        r['sha256_lf'].pop(next(iter(r['sha256_lf'])))
        with self.assertRaises(ValueError):
            verify.validate(r)

    def test_delayed_branch_indices_and_rejections(self):
        table = [dict(date=date,opening_month='2025-12',layer=str(layer),root_pair='3',
                      parent=str(i),branch=str(k)) for date,layer in [('2026-02',0),('2026-03',1)]
                 for i,k in product(range(8**layer),range(8))]
        verify.validate_rows(table,3)
        for field,value in [('date','2027-01'),('layer','0'),('root_pair','4'),('parent','8'),
                            ('branch','8')]:
            with self.subTest(field=field,value=value):
                candidate = deepcopy(table)
                candidate[-1][field] = value
                with self.assertRaises(ValueError):
                    verify.validate_rows(candidate,3)
        with self.assertRaises(ValueError):
            verify.validate_rows(table+[table[-1]],3)
        with self.assertRaises(ValueError):
            verify.validate_rows(table[:-1],3)

    @unittest.skipUnless(a.OUT.is_file(),'#489 portable result not generated yet')
    def test_published_certificate_when_present(self):
        self.assertEqual(verify.validate()['id'],489)


if __name__=='__main__':
    unittest.main()
