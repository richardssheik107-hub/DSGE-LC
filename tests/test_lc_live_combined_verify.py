"""#415. Target/scale checks, binding credit and a local replay of both worker regimes."""
import argparse
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import live_combined_verify as check, live_credit as credit, live_cap
from scripts.lc_evidence.record import digest, read, require
from tests.test_lc_live_cap_book import anchor


def system(n=1):
    old,x,_ = anchor(False,n)
    m = old.m
    t = SimpleNamespace(m=m,n=24,ns=27,nu=32,extra=False,closure='worker',
                        h=np.zeros(3),center=m.center.copy(),policy=np.zeros((24,27)),
                        fixed=np.delete(np.arange(26),[3,4,7]),consumption=9)
    def allocation(s,u):
        a = live_cap.t.Tree.allocation(t,s,u[:,:26])
        return live_cap.dispatch(m,a,u[:,26:]*m.c0.spot)
    t.allocation = allocation
    t.start = lambda s: np.c_[live_cap.t.Tree.start(t,s), np.zeros((len(s),6))]
    t.inner = MethodType(check.production.src.conditional,t)
    t.residual = MethodType(credit.residual,t)
    return t,x,np.zeros((n,32))


class Combined(unittest.TestCase):
    def test_anchor_and_quantity_scales(self):
        t,x,v = system(3)
        errors = check.leaf(t,x,v,t.allocation(x,v))
        self.assertLess(max(errors.values()),1.e-12)
        v[:,0] = [-.003,.002,.001]
        v[:,19:22] = [[-.001,.002,-.003],[.001,0.,0.],[.003,.002,.001]]
        v[0,27], v[2,31] = .0004,.0002
        z = t.allocation(x,v)
        actual = check.leaf(t,x,v,z)
        self.assertLess(actual['leaf_match'],1.e-12)
        self.assertGreater(actual['leaf_activity'],1.e-5)
        self.assertGreater(actual['leaf_quantity'],1.e-5)
        self.assertAlmostEqual(actual['leaf_quantity_scaled']*t.m.c0.spot,actual['leaf_quantity'])
        self.assertAlmostEqual(actual['leaf_activity_scaled']*t.m.marginal_scale,actual['leaf_activity'])
        # Simulate a wrong implementation which still pins log output.
        submit = t.residual
        def wrong(s,u,scaled):
            result = submit(s,u,scaled=scaled)
            result[:,3] = u[:,0]
            return result
        t.residual = wrong
        self.assertGreater(check.leaf(t,x,v,z)['leaf_match'],1.e-5)

    def test_borrower_can_hit_ceiling(self):
        t,x,v = system()
        m = t.m
        cap = check.credit.capacity(m,x,t.allocation(x,v))
        # Set a positive attainable consumption below its terminal log target.
        limit = .84*m.positive_anchor[9]
        x[:,13] += limit-cap
        v[:,9] = np.log(.84)
        z = t.allocation(x,v)
        self.assertAlmostEqual(check.credit.slack(m,z)[0],0.)
        r = check.leaf(t,x,v,z)
        for k in ('leaf_complement','leaf_cap','leaf_projection','leaf_row','leaf_fixed','leaf_match'):
            self.assertLess(r[k],1.e-12,k)
        # This is a local consumption test, not an admissible joint equilibrium.
        self.assertGreater(r['leaf_resources'],.001)
        v[:,9] += .001
        bad = check.leaf(t,x,v,t.allocation(x,v))
        self.assertGreater(bad['leaf_cap'],1.e-6)
        self.assertGreater(bad['leaf_complement'],1.e-6)

    def test_no_old_projection_and_all_twins(self):
        t,x,v = system(2)
        z = t.allocation(x,v)
        states = np.repeat(x,8,axis=0)
        decisions = np.repeat(v,8,axis=0)
        decisions[:,1] = np.arange(16)*1.e-5
        with patch.object(check.credit,'parent',side_effect=lambda *a: ({'raw':0.},{})) as replay, \
                patch.object(check,'leaf',return_value={'leaf_quantity':.01}) as probe:
            errors,_ = check.parent(t,x,z,states,decisions,True)
            self.assertIs(replay.call_args.args[-1],False)
            _,sx,sv,_ = probe.call_args.args
            self.assertEqual(sx.shape,(32,27))
            np.testing.assert_array_equal(sv,np.repeat(decisions,2,axis=0))
            self.assertTrue(np.all(sx[1::2,3]>sx[::2,3]))
            self.assertEqual(errors['leaf_quantity'],.01)
            check.parent(t,x,z,states,decisions,False)
            probe.assert_called_once()

    def test_rejects_other_closure(self):
        t,x,v = system()
        t.closure = 'shared'
        with self.assertRaises(ValueError):
            check.leaf(t,x,v,t.allocation(x,v))


def local(study,cases):
    for i in cases:
        t,old,_,_ = credit.build(study,i,'A')
        t.original_residual = t.inner
        t.inner = MethodType(check.production.src.conditional,t)
        d = len(old)-1
        folder = study/f'实据校核_20261225/末期调整A/{t.mode}_worker/d{d}'
        report = read(folder/'audit.json')
        require(report['artifact']==digest(folder/'solution.npz') and report['source']==t.artifact,
                'Original tree version')
        with np.load(folder/'solution.npz',allow_pickle=False) as f:
            x,v = [[f[f'{k}{j}'] for j in range(d+1)] for k in ('x','v')]
        results = check.tree(t,x,v)
        require(not results['failed'] and not results['bad'] and
                results['branches']==16*(8**d-1)//7 and results['maximum']<=1.e-8
                and results['dynamic_binding']==results['leaf_binding']==0, 'Original slack credit')
        prior = check.tree(t,t.state(old),old)
        require(prior['failed'].get('leaf_quantity',0.)>1.e-8 and
                'leaf_match' not in prior['failed'],'Reject the unchanged log-output rule')
        print(i,results['branches'],results['maximum'],prior['failed']['leaf_quantity'])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--local',type=Path)
    cli.add_argument('--cases',type=int,nargs='+',choices=range(4),default=[0,1])
    args,rest = cli.parse_known_args()
    if args.local:
        local(args.local,args.cases)
    else:
        unittest.main(argv=[__file__,*rest])
