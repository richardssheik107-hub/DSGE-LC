"""Verify the source perturbation on the underlying dated quotes, not fitted coefficients."""
import unittest
from pathlib import Path
import sys
import numpy as np

from scripts.lc_evidence import emp216_source as s
from scripts.lc_evidence.record import read,require,rows


def flat(x,i):
    u = x[i]
    full = np.cov(u.T)
    k = np.flatnonzero(np.diff(i)==1)
    cross = np.cov(np.column_stack([u[k],u[k+1]]).T)[:6,6:]
    return np.r_[full[np.triu_indices(6)], [cross[p] for p in s.e.LAG]]


class Unit(unittest.TestCase):
    def test_record(self):
        v = s.validate(read(s.OUT))
        self.assertTrue(all(r['interval']>s.PLAN['epsilon'] for r in v['certificates']))
        self.assertEqual([r['flips'] for r in v['primary']],[0]*4+[1]*4)

    def test_interval(self):
        rng = np.random.default_rng(111)
        for n in (22,26):
            a = rng.standard_normal((n,n))
            u = rng.uniform(-1.,1.,(500,n))
            u[:,0] = 1.
            self.assertLessEqual(np.max(((u@a)*u).sum(axis=1)),s.upper(a))
            self.assertEqual(s.upper(-np.eye(n)),-1.)

    def test_quad(self):
        rng = np.random.default_rng(211)
        x = rng.standard_normal((21,6,23))
        i = np.r_[0:5,7:21]
        mat = s.coef(x,i)
        for _ in range(6):
            u = np.r_[1,rng.uniform(-1.,1.,22)]
            np.testing.assert_allclose(np.einsum('i,kij,j->k',u,mat,u),flat(x@u,i),
                                       atol=1.e-11,rtol=0.)


def local(join,out):
    v = s.validate(read(s.OUT))
    require(v==read(out/'audit.json'),'Source audit')
    table = rows(join/'clocks.csv',read(s.layer.OUT)['local_sha256']['clocks.csv'])
    ref = read(s.cov.OUT)['reports']
    weights = {(r['period'],r['target'],r['block']):r for r in ref if r['result']=='separated'}
    sd = read(s.e.OUT)['scales']
    rng = np.random.default_rng(61225)
    lookup = {(u['period'],int(u['rank']),u['quote'],int(u['omit']),u['block'],u['target']):u
              for u in rows(out/'bounds.csv',v['local_sha256']['bounds.csv'])}
    observed = 0
    for period,n in [('prior',22),('extended',26)]:
        for j in range(1,(14 if n==22 else 10)+1):
            q = [w for w in table if int(w['rank'])==j][:n]
            p,w,c,f,g,i,a,b,d = np.log([[float(r[k]) for r in q] for k in
                  ['spot','p216_lc_battery_wind','cpi','close','settle','mysteel','sc','mica','salt']])
            for field,F in zip(['close','settle'],(f,g),strict=True):
                for label,spot in [('original',p),('wind',w),('interior',p+rng.random(n)*(w-p))]:
                    panel = np.c_[np.diff(spot-c),np.diff(np.logaddexp(a,np.logaddexp(b,d))),
                                  np.diff(i),(F-spot)[1:],np.diff(a-np.logaddexp(b,d)),np.diff(b-d)]
                    if j==10 and label!='interior':
                        r = next(x for x in v['primary'] if x['period']==period and
                                 x['quote']==field and x['source']==label)
                        err = np.diff(spot-c)-(F-spot)[:-1]
                        require(r['outside']==int((abs(err)>v['local_bound']).sum()),'Gap support')
                        Q = np.c_[np.ones(n-1),panel[:,:2]]
                        Z = panel[:,2:4]
                        q0 = Z-Q@np.linalg.solve(Q.T@Q,Q.T@Z)
                        require(abs(np.corrcoef(q0.T)[0,1]-r['partial_ib_pq'])<1.e-11,'Partial')
                    for m in range(-1,n):
                        ix = np.array([k for k in range(n-1) if m not in (k,k+1)])
                        g0 = flat(panel/sd[period],ix)
                        for target in ['primary','wide']:
                            if target=='primary' and (m!=-1 or j!=10 or field!='close'):
                                continue
                            for name in ['market','all','dynamic']:
                                if (period,target,name) not in weights:
                                    continue
                                h = weights[period,target,name]
                                cols,den = s.e.indices(name)
                                diff = min(h['eigen_min'],h['finite'])-(g0[cols]@h['w'])/g0[den].mean()
                                row = lookup[period,j,field,m,name,target]
                                if label!='interior':
                                    require(abs(diff-float(row[label]))<1.e-10,'Original / alternate')
                                require(diff>=float(row['interval'])-1.e-10,'Interior bound')
                                observed += 1
    require(observed==3*len(lookup),'All profiles')
    print('Source checks',observed,len(lookup))


if __name__=='__main__':
    if '--local' in sys.argv:
        local(*map(Path,sys.argv[-2:]))
    else:
        unittest.main()
