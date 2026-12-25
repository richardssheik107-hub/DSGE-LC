"""#413. Mechanical sign/scaling tests and optional local #411 witness checks."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import live_credit_verify as verify
from scripts.lc_evidence.record import digest, read, require


def synthetic():
    p = SimpleNamespace(beta=.9, gamma=(1.,1.,2.,1.), debt_floors=(-.5,-.5,-.5),
                        inventory_survival=.8)
    return SimpleNamespace(c0=SimpleNamespace(output=4.), p=p, late=.25, e=.2,
                           positive_anchor=np.ones(24))


def decision(room, multiplier):
    n = len(room)
    c = np.ones((n,4))
    b = np.zeros((n,4))
    b[:,2] = np.array(room)-.5
    return dict(consumption=c,next_bonds=b,bond_price=.9+np.asarray(multiplier))


class TestDownstreamCredit(unittest.TestCase):
    def test_bond_direction_and_scaling(self):
        m = synthetic()
        # Last two rows exercise selection under different denominators.
        z = decision([.2,0.,.2,.7],[0.,.11,.12,.07])
        f = dict(consumption=np.ones((64,4)))
        eta,raw,scaled,peak = verify.debt(m,z,f)
        np.testing.assert_allclose(eta,[0.,.11,.12,.07],atol=1.e-14,rtol=0.)
        np.testing.assert_allclose(raw,[0.,0.,.2,.07],atol=1.e-14,rtol=0.)
        np.testing.assert_allclose(scaled,[0.,0.,.05,.07/.9],atol=1.e-14,rtol=0.)
        self.assertGreater(peak,.11)
        good = decision([.2,0.],[0.,.11])
        self.assertLess(verify.debt(m,good,dict(consumption=np.ones((32,4))))[-1],1.e-14)
        for b,eta0 in [(-.01,.2),(0.,-.02),(.4,.1)]:
            bad = decision([b],[eta0])
            gap = verify.debt(m,bad,dict(consumption=np.ones((16,4))))[-1]
            self.assertGreater(gap,1.e-3)

    def test_all_sixteen_successors_and_own_discount(self):
        m = synthetic()
        z = decision([0.],[.1])
        children = np.ones((16,4))
        children[0,2] = .25
        f = dict(consumption=children)
        target = 1.-.9*(15.+16.)/16.
        self.assertAlmostEqual(verify.debt(m,z,f)[0][0],target)
        children[:,[0,1,3]] = 2.
        self.assertAlmostEqual(verify.debt(m,z,f)[0][0],target)
        children[0,2],children[1,2] = 1.,.25
        self.assertAlmostEqual(verify.debt(m,z,f)[0][0],target)

    def test_terminal_cap_and_sign(self):
        m = synthetic()
        z = decision([0.,.25,0.,.1],[.1]*4)
        target = np.array([.1,0.,-.08,.25])
        cap = 1.+verify.slack(m,z)
        residual,errors = verify.terminal(m,z,target,cap)
        np.testing.assert_allclose(residual,[0.,0.,.08,-.025],atol=1.e-14,rtol=0.)
        self.assertGreater(errors['leaf_cap'],.09)
        self.assertGreater(errors['leaf_complement'],.09)
        desired = np.array([.1,0.,.03,0.])
        _,ok = verify.terminal(m,z,desired,cap)
        self.assertLess(max(ok.values()),1.e-14)
        # A fabricated cash ceiling must be detected even with zero complementarity error.
        _,bad = verify.terminal(m,z,desired,cap-.1)
        self.assertGreater(bad['leaf_cap'],.09)

    def test_cap_uses_the_inherited_D_position(self):
        m = synthetic()
        x = np.zeros((1,27))
        x[0,[5,13,14,15,16]] = [.3,.1,.07,-.3,1.05]
        z = {key:np.array([value]) for key,value in dict(
            c=.4,spot=1.2,ds=.25,point_price=1.1,advance_price=1.,pb=2.,yb=1.,
            nd=.3,w=.9,ac=.02,bond_price=.95).items()}
        x[0,19] = .45
        expected = (.1-.3*.15+2.-.3*.9-.02-1.2*.25-.8*.45*1.1
                    -(.75*.4+.25*.3)*.2/.8+.95*.5)
        self.assertAlmostEqual(verify.capacity(m,x,z)[0],expected)
        x[0,14] += .4
        self.assertAlmostEqual(verify.capacity(m,x,z)[0],expected)
        x[0,15] += .4
        self.assertAlmostEqual(verify.capacity(m,x,z)[0],expected+.4*.15)


def witnesses(study):
    from scripts.lc_evidence import live_roll as previous
    for index in (0,1):
        t,v,_,_ = previous.prepare(study,index,'A')
        x = t.state(v)
        old = previous.check_tree(t,x,v)
        fresh = verify.tree(t,x,v)
        require(not old['failed'] and not old['bad'] and not fresh['failed'] and not fresh['bad']
                and fresh['dynamic_binding']==fresh['leaf_binding']==0
                and fresh['branches']==old['branches']==1168, 'Original interior witness')
        np.testing.assert_allclose([fresh['raw'],fresh['scaled']],[old['raw'],old['scaled']],
                                   atol=1.e-11,rtol=0.)
        print(t.mode,'interior',fresh,flush=True)
        # Ensure each collateral twin is checked even when the compressed child is unchanged.
        states = x[1].copy()
        states[7,13] += .001
        result,_ = verify.parent(t,x[0],t.allocation(x[0],v[0]),states,v[1],False)
        require(result['transition']>.0009, 'Corrupted debt inheritance')
        if index:
            continue
        # Preserved #411 solution with small unconstrained residual but a strict-margin failure.
        path = study/'实据校核_20261225/逐月延续A/c0/011/subtree'
        r = read(path/'audit.json')
        require(r['depth']==3 and not r['accepted'] and r['limit']<1.e-8 and
                r['policy']==t.artifact and digest(path/'solution.npz')==r['artifact'], 'Original failure')
        with np.load(path/'solution.npz',allow_pickle=False) as data:
            states,controls = [[data[f'{k}{i}'] for i in range(4)] for k in ('x','v')]
        t.s = states[0][0].copy()
        bad = verify.tree(t,states,controls)
        require(bad['failed']['debt_floor']>.01 and bad['failed']['leaf_cap']>.01 and
                bad['leaf_peak']>.01 and bad['dynamic_peak']<=1.e-8 and
                abs(bad['failed']['debt_floor']+r['check']['minimum'])<=1.e-12,
                'Locate and reject the old terminal breach independently')
        print('Original failure',bad,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    witnesses(cli.parse_args().study)
