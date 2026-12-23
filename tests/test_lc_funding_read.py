"""Private, independent opening accounting and public two-by-two comparisons."""
import sys
import unittest
from pathlib import Path

import numpy as np

from scripts.lc_evidence import funding_read as fr
from scripts.lc_evidence.record import check_hashes,digest,read,require
from tests import test_lc_robust_read as check
from tests.test_lc_high_read import near


def response(job,i):
    a,b = [job['results'][f'i{i}_'+s]['dated'] for s in ('baseline','joint3')]
    return (b['0']['spot']/a['0']['spot']-1.,
            sum(t['q'] for t in b.values())/sum(t['q'] for t in a.values())-1.)


class Funding(unittest.TestCase):
    def test_accounting(self):
        audit = fr.validate(read(fr.OUT))
        self.assertEqual(fr.fs.PLAN['stocks'],[0,2])
        self.assertEqual(fr.fs.PLAN['transfer'],.36)
        for job in audit['jobs'].values():
            lo,hi = job['comparisons'].values()
            near(hi['net'],0.)
            near(lo['net'],-hi['goods'])
            self.assertLess(hi['producer'],0.)
            self.assertTrue(all(z['ore']==z['n']==z['mica'] for z in lo['exposed']))
            self.assertEqual(hi['exposed'][0]['either'],0)

    def test_paired_effect(self):
        control = read(fr.rr.OUT)['jobs']
        for key,job in read(fr.OUT)['jobs'].items():
            old = control[key]
            for i in (0,2):
                price,volume = response(job,i)
                self.assertGreater(price if i==0 else -price,0.)
                self.assertLess(volume,0.)
                before = response(old,i)
                self.assertLess(max(abs(price-before[0]),abs(volume-before[1])),1.e-6)
            self.assertLess(abs(response(job,2)[1]),.1*abs(response(job,0)[1]))

    def test_scope(self):
        for job in read(fr.OUT)['jobs'].values():
            for r in job['results'].values():
                self.assertTrue(r['finite'])
                self.assertEqual(sum(g['n'] for g in r['dated'].values()),273)
                self.assertFalse(r['continuation'])
                self.assertEqual(r['terminal_probe']['failed'],list(range(8)))


def local(base):
    audit = fr.validate(read(fr.OUT))
    root = base/'高库存持续降载_20261223'
    totals = np.zeros(3,dtype=int)
    for key,job in audit['jobs'].items():
        src,out = root/'高库存求解E'/key,root/'高库存复核E'/key
        ref = read(src/'solve.json')
        check_hashes(ref,fr.fs.FILES)
        require(job==read(out/'audit.json') and digest(out/'nodes.jsonl.gz')==job['nodes']
                and job['policy']==ref['policy']==digest(src/'funding.npz')
                and job['solve']==digest(src/'solve.json') and
                job['parent']==digest(root/'高库存求解B'/key/'centred.npz'),'Sources')
        record = check.check_archive(out/'nodes.jsonl.gz',job)
        m,_ = fr.ot.c.load(base/'夜间推进_20261223',fr.fs.hs.PLAN['roles'][job['role']])
        with np.load(src/'funding.npz',allow_pickle=False) as d:
            for i in (0,2):
                x = check.initial(m,job['sign'],i)
                delta = .36*m.c0.q*m.c0.spot
                x[:,12:14] += np.array([-delta,delta])
                near(x[0],d[f'i{i}_opening'])
                for sc in ('baseline','joint3'):
                    label = f'i{i}_{sc}'
                    state = x.copy()
                    rows = np.zeros(1,dtype=int)
                    for t in range(3):
                        mat = d[label][(8**t-1)//7+rows]
                        args = (.15,.99) if sc=='joint3' else (0.,None)
                        z = fr.ot.operating(m,state,mat,*args)
                        for raw in fr.fs.cr.hw.budgets(m,state,z):
                            near(raw,0.,1.e-8)
                        a = job['results'][label]['dated'][str(t)]
                        for name in ('q','inv','spot','forward','q_mica','q_sc'):
                            near(a[name],z[name].mean())
                        use = (z['q_sc']-z['toll_sc'])/m.feed0[0]
                        near(z['raw_end'][:,0],state[:,25]+z['raw_buy'][:,0]-use)
                        state = m.successors(state,z).reshape(-1,27)
                        rows = (8*rows[:,None]+np.arange(16)//2).ravel()
                    for data in record[label]:
                        near(state[data['index']],data['x'])
                    bank = [d[c] for c in ref['cases'][label]['curve']]
                    totals += check.probes(m,label,bank,record)
        print(key,'checked',flush=True)
    print('E35, inventory and E22 violations',totals.tolist())


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]))
    else:
        unittest.main()
