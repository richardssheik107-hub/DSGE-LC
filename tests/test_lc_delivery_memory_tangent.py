"""Synthetic #557 checks with an explicit nonlinear state law and linear policies."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import delivery_memory_tangent as mt


class Tree:
    def __init__(self):
        p = SimpleNamespace(shock_scales=(.05,.1,.1,.1),shock_persistence=(.5,.65,.4,.4),
                            depreciation=.1)
        a = np.ones(24)
        a[[0,4,5,16]] = [1.,.7,1.2,1.5]
        self.m = SimpleNamespace(ns=27,p=p,now=.5,later=.5,end=0.,late=.2,primitive=(.1,)*4,
                                 positive_anchor=a,prob=np.full(16,.0625),
                                 eps=np.array(list(product((-1.,1.),repeat=4))))
        self.lam,self.extra,self.prob = 1.,False,np.full(8,.125)
        self.mistimed,self.misreported = False,False

    def policy(self,n):
        H = np.zeros((n,32,27))
        H[:,0,[0,1]] = [.3,.1]
        H[:,16,23] = .9+.1*(np.arange(n)%8)
        H[:,16,[1,4]] = [.4,.2]
        H[:,4,[0,1]] = [.2,-.4]
        H[:,5,[23,1,16]] = [-.4,.2,.5]
        return H

    def allocation(self,x,v):
        n = len(x)
        y = self.m.positive_anchor*np.exp(v[:,:24])
        one = np.ones(n)
        z = dict(q=y[:,0],spot=y[:,4],forward=y[:,5],planned=y[:,16],
                 c=one,j=one,inv=one,a_sc=one,a_mica=one,a_salt=one,h=np.zeros((n,3)),
                 raw_buy=np.ones((n,2)),raw_use=np.ones((n,2)),next_bonds=np.zeros((n,4)),
                 error=v-np.einsum('nas,ns->na',self.policy(n),x))
        if self.misreported:
            z['spot'] *= 2.
        return z

    def move(self,x,z):
        fixed = np.zeros_like(x)
        fixed[:,0] = fixed[:,23] = 1.5*x[:,0]-x[:,23]+x[:,24]
        if self.mistimed:
            fixed[:,23] = fixed[:,23].real
        fixed[:,1:4] = x[:,1:4]*[.65,.4,.4]
        fixed[:,4],fixed[:,5] = z['q'],z['c']
        fixed[:,6:11] = np.column_stack([.9*(x[:,6]+x[:,10]),x[:,8],z['j'],x[:,7],.9*x[:,9]])
        fixed[:,16:19] = np.column_stack([z['forward'],z['planned'],z['inv']])
        fixed[:,19] = .8+.2*x[:,5]
        fixed[:,20:23] = 1.
        fixed[:,25:27] = x[:,25:27]
        children = np.repeat(fixed[:,None,:],8,axis=1)
        children[:,:,:4] += self.m.eps[1::2]*self.m.p.shock_scales
        return children

    def equations(self,x,z,f,scaled):
        return z['error']+.1*f['error'].reshape(len(x),8,32).mean(1)


def artificial():
    t = Tree()
    root = np.zeros((1,27))
    root[0,:4] = t.m.eps[1]*t.m.p.shock_scales
    root[0,4] = 1.
    x,v,update = [root],[],[]
    for k in range(3):
        H = t.policy(len(x[k]))
        value = np.einsum('nas,ns->na',H,x[k])
        v.append(value)
        update.append((np.full_like(value,17.),H))
        if k<2:
            x.append(t.move(x[k],t.allocation(x[k],value)).reshape(-1,27))
    for k in (3,4):
        x.append(np.broadcast_to(0.,(8**k,27)))
        v.append(np.broadcast_to(0.,(8**k,32)))
        update.append((v[k],np.broadcast_to(0.,(8**k,32,27))))
    return t,x,v,update


def actual(t,root,j):
    state = root
    for k in range(j):
        v = np.einsum('nas,ns->na',t.policy(len(state)),state)
        z = t.allocation(state,v)
        if k==j-1:
            return np.array([np.mean(np.log(z['planned']/z['q'])),
                             np.mean(np.log(z['forward']/z['spot']))])
        state = t.move(state,z).reshape(-1,27)


class TangentTests(unittest.TestCase):
    def test_root_and_nonzero_affine_correction(self):
        t,x,v,update = artificial()
        m,J = mt.tangent(t,x,v,1,update)
        np.testing.assert_allclose(m,actual(t,x[0],1),atol=1.e-14)
        np.testing.assert_allclose(J,[[.6,.3],[-.6,.6]],atol=1.e-14)
        update[0][0][:] = -700.
        np.testing.assert_array_equal(J,mt.tangent(t,x,v,1,update)[1])

    def test_delayed_heterogeneous_branches(self):
        t,x,v,update = artificial()
        m,J = mt.tangent(t,x,v,2,update)
        np.testing.assert_allclose(m,actual(t,x[0],2),atol=1.e-14)
        for n,columns in enumerate(([0,23],[1])):
            delta = np.zeros_like(x[0])
            delta[0,columns] = 1.e-5
            fd = (actual(t,x[0]+delta,2)-actual(t,x[0]-delta,2))/2.e-5
            np.testing.assert_allclose(J[:,n],fd,atol=2.e-10,rtol=0.)
        self.assertFalse(np.allclose(J,mt.tangent(t,x,v,1,update)[1]))

    def test_wrong_child_policy_breaks_homogeneous_residual(self):
        t,x,v,update = artificial()
        update[2][1][0,0,1] += 1.
        with self.assertRaisesRegex(ValueError,'residual derivative'):
            mt.tangent(t,x,v,2,update)

    def test_wrong_transition_or_output(self):
        t,x,v,update = artificial()
        t.mistimed = True
        with self.assertRaisesRegex(ValueError,'transition derivative'):
            mt.tangent(t,x,v,1,update)
        t.misreported,t.mistimed = True,False
        with self.assertRaisesRegex(ValueError,'Log-level'):
            mt.tangent(t,x,v,1,update)

    def test_probability_mass_and_branch_order(self):
        t,x,v,update = artificial()
        x[1] = x[1][::-1]
        with self.assertRaisesRegex(ValueError,'order'):
            mt.tangent(t,x,v,1,update)
        t.prob[0] = .1
        with self.assertRaisesRegex(ValueError,'equal weights'):
            mt.tangent(t,x,v,1,update)


if __name__=='__main__':
    unittest.main()
