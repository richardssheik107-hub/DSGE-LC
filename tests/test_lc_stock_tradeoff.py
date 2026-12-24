"""Independent finite-window checks, no licensed arrays needed for portable tests."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import stock_tradeoff as t
from scripts.lc_evidence.record import digest, read, require, rows


def gram(h,start,col,omit):
    # Shift a unit pulse at each issue date, first obtain all 16 levels, then difference.
    v = np.zeros((16,start+16,3,6))
    for n in range(start+16):
        loc = np.arange(start,start+16)-n
        v[loc>=0,n] = h[loc[loc>=0]]
    y = np.diff(v[:,:,:,[0,1,col,4]],axis=0)
    y[:,:,:,3] = v[1:,:,:,4]-v[1:,:,:,0]
    if omit is not None:
        y = np.delete(y,omit,axis=0)
    y = y-y.mean(0)
    return np.array([z.T@z/(len(y)-1) for z in
                     (y[:,:,j].reshape(-1,4) for j in range(3))])


def match(v, x):
    # Solve for convex weights on the three price-variance contributions
    # by explicitly intersecting edges of a polygon in w0,w1 coordinates.
    A = v[:,0,1:]/v[:,0,:1]
    signs = np.array([-1,1,1])
    M = np.vstack([(A[:2]-A[2]).T*signs[:,None],[-1,0],[0,-1],[1,1]])
    rhs = np.column_stack([(x-A[2])*signs,np.zeros((len(x),2)),np.ones(len(x))])
    ok = np.zeros(len(x),bool)
    for i in range(len(M)):
        for j in range(i):
            m = M[[i,j]]
            if abs(np.linalg.det(m)) > 1.e-12:
                p = np.linalg.solve(m,rhs[:,[i,j]].T)
                ok |= (M@p <= rhs.T+1.e-8).all(axis=0)
    return ok


def independent(folder):
    result = t.validate(read(folder/'audit.json'))
    require(digest(folder/'linear.npz') == result['linear'],'Input fingerprint')
    records = rows(folder/'limits.csv',result['local_sha256']['limits.csv'])
    require(len(records)==17*3*16,'All cases')
    with np.load(folder/'linear.npz',allow_pickle=False) as data:
        h,obs,signs = (data[k] for k in ('responses','obs','signs'))
    np.testing.assert_array_equal(signs,np.random.default_rng(202612241651).choice(
        [-1.,1.],(8192,68,4))[:,:,:3])
    for r in records:
        drop = int(r['drop']) if r['drop'] else None
        o = obs if drop is None else np.delete(obs,drop,axis=1)
        x = np.array([np.cov(w.T)[0,1:]/np.var(w[:,0],ddof=1) for w in o])
        np.testing.assert_allclose([float(r[k]) for k in 'qib'],
                                   [x[:,0].min(),x[:,1].max(),x[:,2].max()],rtol=0,atol=1.e-12)
        pulse = h[round(float(r['s'])*4)]
        ok = np.zeros(len(x),bool)
        for j,field in enumerate(('free','full'),2):
            v = gram(pulse,int(r['start']),j,drop)
            b = v[:,0]/v[:,0,:1]
            for k in (2,3):
                opt = linprog(b[:,k],A_ub=[-b[:,1]],b_ub=[-x[:,0].min()],
                              A_eq=[[1.,1.,1.]], b_eq=[1.],method='highs')
                require(opt.success,'LP')
                np.testing.assert_allclose(opt.fun,float(r[field if k==2 else 'lower_b']),
                                           rtol=0,atol=1.e-8)
            ok |= match(v,x)
        require(int(ok.sum())==int(r['matched']),'Same-date screen')
    # Direct shock recursion by summing lagged effects, independently of the design matrix.
    for j,item in enumerate(result['cases']):
        counts=[]
        for start in (20,36):
            z = np.stack([np.einsum('sti,tik->sk',signs[:,:m+1],h[j,m::-1])
                          for m in range(start,start+16)],axis=1)
            v = np.diff(z[:,:,[0,1,5,4]],axis=1)
            v[:,:,3] = z[:,1:,4]-z[:,1:,0]
            p = v[:,:,0]-v[:,:,0].mean(1,keepdims=True)
            q,i,b = (np.einsum('ijk,ij->ik',v[:,:,1:],p)/(p*p).sum(1,keepdims=True)).T
            a0,a1,a2 = result['bounds']
            counts.append(int(((q>=a0)&(i<=a1)&(b<=a2)).sum()))
        require(counts==item['counts'],'Independent convolution')
    print('Verified',len(records),'designs including all omitted months and 8192 paths per coefficient.')


class TestStockTradeoff(unittest.TestCase):
    def test_release(self):
        doc = t.validate(read(t.OUT))
        self.assertEqual(sum(j['coverage']['excluded'] for j in doc['cases']),51)
        self.assertEqual(sum(j['leave_one']['excluded'] for j in doc['cases']),741)
        self.assertEqual(sum(j['leave_one']['matched'] for j in doc['cases']),0)
        self.assertTrue(all(0 < n < 8192 for j in doc['cases'] for n in j['counts']))

    def test_gram(self):
        h = np.random.default_rng(92).normal(size=(68,3,6))
        for start in (20,36,52):
            for col in (2,3):
                z = t.blocks(h,start,col)
                for drop in (None,0,7,14):
                    keep = np.arange(15)!=drop
                    np.testing.assert_allclose(t.moments(z[keep]),gram(h,start,col,drop),
                                               rtol=1.e-12,atol=1.e-12)

    def test_vertices(self):
        m = np.array([[-.2,-2,.5],[.4,1,.8],[0.,-1.,.2]])
        np.testing.assert_allclose(t.floor(m,.2),[.2,0.,.5],atol=1.e-12)
        np.testing.assert_allclose(t.floor(m,.4),[.4,1.,.8])
        with self.assertRaises(ValueError):
            t.floor(m,.41)

    def test_linked_calendar(self):
        a = np.broadcast_to(np.eye(4),(2,3,4,4)).copy()
        a[:,:,0,1:] = np.array([[.1,-1.,.3],[.2,-.2,.1],[.5,.4,.9]])
        y = np.array([[.1,-.9,.4],[.5,-.2,.1]])
        self.assertEqual(t.same_clock(a,y),1)
        self.assertEqual(match(a[0],y).tolist(),[True,False])

    def test_design_restoration(self):
        original = t.fit.fj.CASES
        for s in t.fit.FACTORS:
            with t.fit.design(s) as key:
                self.assertEqual(t.fit.fj.model(t.fit.fj.CASES[key]).factor,s)
            self.assertIs(t.fit.fj.CASES,original)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        independent(Path(sys.argv[2]))
    else:
        unittest.main()
