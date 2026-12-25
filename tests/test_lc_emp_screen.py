"""Independent covariance recursion, synthetic classification and market checks."""
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from scripts.lc_evidence import emp_screen as s
from scripts.lc_evidence.record import months,read,rows,require


def compare(a,b,tol=2.e-10):
    np.testing.assert_allclose(a,b,rtol=1.e-10,atol=tol)


def covariance(z,n):
    # Var(diff) sums minus variance of telescoped endpoint difference / # increments.
    # Use the full covariance recursion with neutral states, no stationarity assumption.
    T,W,C = (z[k] for k in ('T','W','M'))
    A = np.vstack([C[0]-C[3],C[1]-C[2],C[4]])
    V = np.zeros_like(T)
    S = W@W.T
    D = A@(T-np.eye(len(T)))
    total = np.zeros(3)
    for i in range(s.B+n):
        old = V
        V = T@V@T.T+S
        if i==s.B:
            start = V.copy()
        if i>s.B:
            total += np.diag(D@old@D.T+A@S@A.T)
    x = np.linalg.matrix_power(T,n-1)@start
    total -= np.diag(A@(V+start-x-x.T)@A.T)/(n-1)
    return np.sqrt(total[:2]/total[2])


def direct(z,i,tape):
    # Independently convolve with each dated physical innovation.
    T,W,C = (z[k] for k in ('T','W','M'))
    active = [*range(4),*[4+j for j in s.sp.PLAN['families'][s.KEYS[i]]]]
    sel = tape[:,:,active]
    length = tape.shape[1]
    out = np.zeros((len(sel),length,10))
    step = W
    for lag in range(length):
        out[:,lag:] += sel[:,:length-lag]@(C[:10]@step).T
        step = T@step
    return out[:,s.B:]


def diagnostic(x):
    d = np.diff(x,axis=1)
    axes = np.stack([d[:,:,0]-d[:,:,3],d[:,:,1]-d[:,:,2],d[:,:,4]],axis=-1)
    g = np.linalg.norm(axes-axes.mean(1,keepdims=True),axis=1)
    return g[:,:2]/g[:,2,None]


def metrics(z,k):
    dd = np.diff(z,axis=0)
    a,b,q,p,i = dd[:,0],dd[:,3],dd[:,4],dd[:,5],dd[:,7+k]
    h = z[1:,6]-z[1:,5]
    # Partial correlation via precision matrix in an independent scalar implementation.
    C = np.corrcoef([p,q,i,h])
    L = np.linalg.inv(C)
    return np.r_[diagnostic(z[None])[0],C[0,1],C[0,2],-L[2,3]/(L[2,2]*L[3,3])**.5,
                 np.corrcoef(i[:-1],q[1:])[0,1],np.corrcoef(a,b)[0,1],(a*b<0).mean(),
                 np.std([p,q,i,h,a-b,dd[:,1]-dd[:,2]],axis=1,ddof=1)]


def local(root,folder,out):
    v = s.validate(read(s.OUT))
    require(v==read(out/'audit.json'),'Summary')
    c = rows(out/'confusion.csv',v['local_sha256']['confusion.csv'])
    d = rows(out/'comparison.csv',v['local_sha256']['comparison.csv'])
    require(len(c)==148 and len(d)==3108,'Full coverage')
    tape = np.random.default_rng(s.P['seed']).choice([-1.,1.],size=(1024,62,8))
    counters = np.zeros((4,37,37),int)
    for i in range(37):
        audit,z = s.sp.load(folder,i)
        require({k:a for k,a in audit.items() if k!='sha256_lf'}==v['records'][i],'Record')
        sim = direct(z,i,tape)
        for j,h in enumerate(s.H):
            ref = np.array(v['targets'][str(h)])
            compare(covariance(z,h),ref[i])
            scores = diagnostic(sim[:,:h])
            idx = np.argmin(np.linalg.norm(np.log(scores[:,None,:]/ref[None,:,:]),axis=2),axis=1)
            counts = np.bincount(idx,minlength=37)
            r = c[i*4+j]
            compare(counts,[int(r['as_'+str(b)]) for b in range(37)],0)
            require(counts[i]==int(r['correct']) and counts[np.array(s.KEYS)==s.KEYS[i]].sum()
                    ==int(r['family']),'Correct choice')
            counters[j,i] = counts
        if i in (0,9,21,v['chosen']):
            for h,index in [(22,'prior'),(26,'extended')]:
                for k,w in enumerate([0,.5,1]):
                    sample = [metrics(a[:h],k) for a in sim]
                    tab = [r for r in d if int(r['index'])==i and r['period']==index
                           and float(r['inventory'])==w]
                    compare(np.quantile(sample,[.05,.5,.95],axis=0),
                            [[float(r[name]) for r in tab] for name in ('p05','median','p95')],1.e-8)
    for j,r in enumerate(v['recovery']):
        vals = counters[j]
        correct = np.diag(vals)
        fam = np.array([sum(vals[i,k] for k in range(37) if s.KEYS[k]==s.KEYS[i]) for i in range(37)])
        require((r['minimum_joint'],r['minimum_family'],r['pass_joint'],r['pass_family'])==
                (correct.min(),fam.min(),sum(correct>=.8*1024),sum(fam>=.8*1024)),'Coverage')
    for key in ('calibration','prior','extended'):
        dates = months(*s.cal.PLAN['periods'][key])
        r = [a for a in s.cal.source(root,'routes') if a['month'] in dates]
        a,b,c = np.array([[float(a[x]) for x in ('sc_t','mica_t','salt_t')] for a in r]).T
        cols = [a,b,c,b+c,a+b+c]
        if key=='calibration':
            compare(diagnostic(np.log(np.column_stack(cols))[None])[0],v['training'])
        else:
            panel = [row for row in s.cal.source(root,'market') if row['month'] in dates]
            p,f,defl,inv = np.array([[float(r[k]) for k in ('spot','close','cpi','mysteel')]
                                    for r in panel]).T
            obs = np.log(np.column_stack(cols+[p/defl,f/defl,inv,inv,inv]))
            compare(metrics(obs,1),v['market'][key])
    print('Verified all 148 response targets and 151552 grid recoveries, including shared draws.')


class Screen(unittest.TestCase):
    def test_manifest(self):
        v = s.validate(read(s.OUT))
        self.assertEqual(len(s.sp.CASES),37)
        self.assertFalse(any(r['pass_family']==37 for r in v['recovery']))

    def test_no_shortcut(self):
        v = deepcopy(read(s.OUT))
        v['records'][1]['branches'] = 16
        with self.assertRaises(ValueError):
            s.validate(v)

    def test_distinct_signal_groups(self):
        self.assertEqual(len({tuple(row) for row in s.sp.CASES}),37)
        self.assertEqual(s.KEYS.count('arrivals'),12)
        self.assertEqual(s.KEYS.count('slots'),12)
        self.assertEqual(s.KEYS.count('both'),12)

    def test_centering_at_finite_horizon(self):
        rng = np.random.default_rng(72)
        z = dict(M=rng.normal(size=(5,4)),T=np.diag([1.,.63,.9,.02]),W=np.eye(4))
        for n in s.H:
            compare(covariance(z,n),s.targets(z,n))

    def test_rank(self):
        with self.assertRaises(ValueError):
            s.stats(np.ones((2,16,10)))


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()

