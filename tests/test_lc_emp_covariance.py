"""QR-based spectral checks in a separate process for the unrestricted mixture test."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scripts.lc_evidence import emp_covariance as c
from scripts.lc_evidence.record import read,require

e = c.e


class Unit(unittest.TestCase):
    def test_complete(self):
        v = c.validate(read(c.OUT))
        self.assertEqual({(r['period'],r['block'],r['target']) for r in v['reports']},
                         {(p,b,t) for p in ('prior','extended') for b in c.PLAN['blocks']
                          for t in ('primary','wide')})

    def test_rank(self):
        with self.assertRaises(ValueError):
            c.tensors(np.ones((4,3,6,2)),'market')

    def test_identity(self):
        rng = np.random.default_rng(408)
        x = rng.normal(size=(15,10,6,4))
        for b in c.PLAN['blocks']:
            matrices,L,_ = c.tensors(x,b)
            direct,R = qr_map(x,b)
            for _ in range(6):
                z = rng.normal(size=4)
                a,t = np.linalg.solve(L,z),R@z
                left = np.einsum('i,kij,j->k',a,matrices,a)/(a@a)
                right = np.einsum('i,kij,j->k',t,direct,t)/(t@t)
                np.testing.assert_allclose(left,right,atol=1.e-12,rtol=0)


def qr_map(x,b):
    select = e.PLAN['sets']['all' if b=='dynamic' else b]
    d = len(select)
    Z = x[:,:,select]
    L = (Z-Z.mean(0)).reshape(-1,Z.shape[-1])
    # Different orthogonal coordinate system from the original singular vectors.
    R = np.linalg.qr(L,mode='r')/np.sqrt(d*(len(x)-1))
    U = Z@np.linalg.inv(R)
    def sym(a,q):
        aa,qq = [(r-r.mean(0)).reshape(-1,r.shape[-1]) for r in (a,q)]
        return (aa.T@qq+qq.T@aa)/(2*(len(a)-1))
    G = [sym(U[:,:,i],U[:,:,j]) for i in range(d) for j in range(i,d)]
    if b=='dynamic':
        G.extend(sym(U[:-1,:,i],U[1:,:,j]) for i,j in [(2,1),(0,0),(3,0),(1,1)])
    return np.stack(G),R


def generate(folder,sd,n):
    for i in range(37):
        _,z = e.S.sp.load(folder,i)
        # Propagate observation rows backward through T instead of advancing W.
        T,M,W = z['T'],z['M'],np.delete(z['W'],3,axis=1)
        for stock in [7,8,9]:
            H = M[[5,4,stock,6,0,1]].copy()
            H[[3,4,5]] -= M[[5,3,2]]
            Q = []
            for j in range(n+86):
                Q.append(H@W)
                H = H@T
            Q = np.stack(Q)
            for t in [20,42,64,86]:
                a = np.zeros((n,n+t,6,W.shape[1]))
                for k in range(n):
                    a[k,:k+t+1] = Q[k+t::-1]
                u = a[1:]-a[:-1]
                u[:,:,3] = a[1:,:,3]
                yield u/sd[None,None,:,None]


def verify(folder,src,key):
    cert = c.validate(read(c.OUT))
    data = c.source(src,key)
    rows = [r for r in cert['reports'] if r['period']==key]
    bounds = {}
    points = {}
    for r in rows:
        b,t = r['block'],r['target']
        X,j = e.unit(data['M'],b)
        direct = dict(zip(j,X,strict=True))
        points[b,t] = sum((direct[d['index']]*d['mass'] for d in r['x'] if 'index' in d),
                          start=np.zeros(len(r['w'])))
        bounds[b,t] = np.inf
    for j,x in enumerate(generate(folder,data['sd'],e.pair.VIEWS[key])):
        forms = {b:qr_map(x,b) for b in ('priced','market','dynamic')}
        forms['all'] = forms['dynamic'][0][:-4],forms['dynamic'][1]
        for r in rows:
            b,t = r['block'],r['target']
            A,R = forms[b]
            h = np.einsum('k,kij->ij',r['w'],A)
            bounds[b,t] = min(bounds[b,t],np.linalg.eigvalsh(h)[0])
            for v in r['x']:
                if v.get('operator')==j:
                    u = R@v['direction']
                    points[b,t] += v['mass']*np.einsum('i,kij,j->k',u,A,u)/(u@u)
    require(j==443,'Every response')
    for r in rows:
        b,t = r['block'],r['target']
        Y,_ = e.unit(data[t],b)
        X,_ = e.unit(data['M'],b)
        q = sum(Y[k]*v for k,v in r['y'])
        w = r['w']
        np.testing.assert_allclose([bounds[b,t],np.max(abs(points[b,t]-q)),max(Y@w),min(X@w)],
               [r['eigen_min'],r['upper'],r['empirical'],r['finite']],atol=2.e-7,rtol=0.)
        print(key,b,t,r['result'],flush=True)


if __name__=='__main__':
    if '--local' not in sys.argv:
        unittest.main()
    else:
        for horizon in ['prior','extended']:
            verify(Path(sys.argv[-2]),Path(sys.argv[-1]),horizon)
