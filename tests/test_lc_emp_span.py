"""Independently reconstruct sample covariances, mixtures and the separating score."""
from pathlib import Path
import sys
import unittest
import numpy as np

from scripts.lc_evidence import emp_span as e
from scripts.lc_evidence.record import digest,read,require


class Tests(unittest.TestCase):
    def test_record(self):
        v = e.validate(read(e.OUT))
        self.assertEqual(len(v['cases']),90)
        self.assertEqual(len(set(v['labels'])),25)
        for r in v['cases']:
            self.assertTrue(all(w>=0. for i,w in r['x']+r['y']))

    def test_overlap(self):
        Y = np.array([[0.,0.],[1.,2.]])
        a,b,c,l,h,u = e.separate(np.array([[.5,1.]]),Y)
        self.assertLess(u,1.e-8)
        np.testing.assert_allclose(c,[.5,.5])
        a,b,c,l,h,u = e.separate(np.array([[.5,3.]]),Y)
        self.assertAlmostEqual(l-h,1.)
        self.assertAlmostEqual(u,1.)

    def test_lead(self):
        z = np.random.default_rng(98).normal(size=(21,6))
        j = np.r_[0:10,12:21]
        flat = e.trace(z[:,:,None,None],np.ones(6),j)[0]
        np.testing.assert_allclose(flat,empirical(z,j))

    def test_reporting_shock(self):
        # A unit spot level error produces variance 2 in growth, variance 1 in
        # the basis, and a negative contemporaneous and positive lead covariance.
        v = e.recording(22,np.ones(6))
        self.assertAlmostEqual(v[0,0],2.*22/21)
        self.assertAlmostEqual(v[0,3],-22/21)
        self.assertAlmostEqual(v[0,e.DIAG[3]],1.)
        self.assertAlmostEqual(v[0,-2],21/20)
        np.testing.assert_allclose(v[1,e.DIAG],[0.,0.,0.,1.,0.,0.],atol=1.e-13,rtol=0)

    def test_revisions(self):
        for n in [22,26]:
            selections = e.pair.excludes(n)
            self.assertEqual([len(x) for x in selections],[n-1,n-2]+[n-3]*(n-2)+[n-2])


def empirical(d,j):
    C = np.cov(d[j].T)
    lo = [x for x in j if x+1 in j]
    hi = [x+1 for x in lo]
    return np.r_[[C[a,b] for a,b in e.PAIRS],
                 [np.cov(d[lo,a],d[hi,b])[0,1] for a,b in e.LAG]]


def independent(z,w,start,n,sd):
    # Cumulative impulse covariance. For levels collect the linear maps
    # one date of innovation at a time rather than indexing a Toeplitz table.
    T,M,W = z['T'],z['M'],np.delete(z['W'],3,axis=1)
    D = M[[5,4,7+w,6,0,1]].copy()
    D[3] -= M[5]
    D[4] -= M[3]
    D[5] -= M[2]
    H = np.zeros((n,start+n,6,W.shape[1]))
    for lag in range(start+n):
        a = max(0,lag-start)
        H[np.arange(a,n),np.arange(start+a-lag,start+n-lag)] = D@W
        W = T@W
    y = np.diff(H,axis=0)
    y[:,:,3] = H[1:,:,3]
    y /= sd[None,None,:,None]
    def mat(x,b):
        x,b = (u-u.mean(0) for u in (x,b))
        x,b = (u.reshape(-1,6,u.shape[-1]).transpose(2,1,0) for u in (x,b))
        return x@b.transpose(0,2,1)
    same = mat(y,y)/(n-2)
    lag = mat(y[:-1],y[1:])/(n-3)
    return np.column_stack([same[:,a,b] for a,b in e.PAIRS]+[lag[:,a,b] for a,b in e.LAG])


def verify(folder,z,root,report,key):
    n = e.pair.VIEWS[key]
    f = z/(key+'.npz')
    require(digest(f)==report['archive'][key],'Archive')
    with np.load(f,allow_pickle=False) as archive:
        ar = dict(archive)
    M,keys,sd = ar['M'],ar['tags'],ar['sd']
    raw = e.S.historic(root,key)[0]
    r1,r2 = np.diff(raw[:,0]-raw[:,3]),np.diff(raw[:,1]-raw[:,2])
    actual = []
    for date,p in e.pair.panels(root,key):
        panel = np.column_stack([p,r1,r2])/sd
        for j in range(-1,n):
            choose = [k for k in range(n-1) if j not in (k,k+1)]
            xy = empirical(panel,choose)
            actual.append(xy)
            if date==(10,'close') and j==-1:
                np.testing.assert_allclose(ar['primary'][0],xy,atol=1.e-11,rtol=0)
    np.testing.assert_allclose(ar['wide'],actual,atol=1.e-11,rtol=0)
    np.testing.assert_allclose(ar['clocks'],actual[::n+1],atol=1.e-11,rtol=0)
    for j in range(37):
        _,source = e.S.sp.load(folder,j)
        for w in range(3):
            for t in (20,42,64,86):
                mask = (keys[:,:3]==[j,w,t]).all(1)
                expected = independent(source,w,t,n,sd)
                np.testing.assert_allclose(M[mask],expected,atol=1.e-15,rtol=2.e-11)
    for r in report['cases']:
        if r['period']!=key:
            continue
        def mixture(raw,terms):
            return sum(raw[i]*q for i,q in terms)
        idx,den = e.indices(r['block'])
        def norm(A):
            div = np.mean(A[:,den],1)
            return A[:,idx]/np.where(div>0,div,1.)[:,None]
        X,Y = norm(M),norm(ar[r['data']])
        ix = {'common':keys[:,0]==0,'independent':keys[:,0]>=0,'recording':keys[:,0]>=-1}[r['mode']]
        ix &= np.any(X!=0,axis=1)
        require(ix.sum()==r['sources'] and all(ix[i] for i,q in r['x']),'Weights')
        top = np.max(abs(mixture(X,r['x'])-mixture(Y,r['y'])))
        w = np.array(r['weight'])
        low = min(X[ix]@w)-max(Y@w)
        np.testing.assert_allclose([low,top],[r['lower'],r['upper']],rtol=0.,atol=2.e-10)
    print(key,len(M),len(actual),'45 gaps independently checked',flush=True)


if __name__=='__main__':
    if '--local' not in sys.argv:
        unittest.main()
    else:
        root,folder,z = map(Path,sys.argv[-3:])
        report = e.validate(read(e.OUT))
        require(report==read(z/'audit.json'),'Published')
        for key in ('prior','extended'):
            verify(folder,z,root,report,key)
