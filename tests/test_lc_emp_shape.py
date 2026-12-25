"""Reconstruct finite-history scores with nonorthogonal differences and covariance propagation."""
import sys
from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np
from scipy.linalg import eigh

from scripts.lc_evidence import emp_shape as s
from scripts.lc_evidence.record import read,require,rows


def arrays(z,h):
    T,M,W = z['T'],z['M'][:3],z['W']
    V = np.zeros_like(T)
    S = W@W.T
    A = np.empty((h,3,h,3))
    for t in range(h+20):
        V = T@V@T.T+S
        if t>=20:
            B = V@M.T
            for j in range(t-20,h):
                A[j,:,t-20,:] = M@B
                A[t-20,:,j,:] = (M@B).T
                B = T@B
    A = A.reshape(h*3,h*3)
    center = np.eye(h-1)-1./(h-1)
    G = np.kron(center@np.diff(np.eye(h),axis=0),np.eye(3))
    return A,np.trace(G@A@G.T)/(6*(h-2))


def audit(root,folder,out):
    v = s.validate(read(s.OUT))
    require(v==read(out/'audit.json'),'Frozen comparison')
    table = rows(out/'scores.csv',v['local_sha256']['scores.csv'])
    cm = rows(out/'confusion.csv',v['local_sha256']['confusion.csv'])
    z = [s.sc.sp.load(folder,i)[1] for i in range(37)]
    rng = np.random.default_rng(s.PLAN['seed'])
    tape = rng.choice([-1.,1.],size=(1024,62,8))
    errors = rng.choice([-1.,1.],size=(1024,42,3))
    # Direct moving-average convolution using the actual drawing columns.
    sims = []
    for i,m in enumerate(z):
        e = [0,1,2,3]+[k+4 for k in s.sc.sp.PLAN['families'][s.sc.KEYS[i]]]
        draw = tape[:,:,e]
        g = m['W']
        p = np.zeros((1024,62,3))
        for j in range(62):
            p[:,j:] += draw[:,:62-j]@(m['M'][:3]@g).T
            g = m['T']@g
        sims.append(p[:,20:])
    sims = np.stack(sims)
    n = 0
    for h,key in s.HORIZONS.items():
        moments = [arrays(m,h) for m in z]
        dates = s.sc.cal.months(*s.sc.cal.PLAN['periods'][key])
        sample = [a for a in s.sc.cal.source(root,'routes') if a['month'] in dates]
        q = np.array([[float(a[k+'_t']) for k in ('sc','mica','salt')] for a in sample])
        days = np.array([float(a['days']) for a in sample])
        history = np.stack([np.log(q),np.log(q/days[:,None])])
        # Remove constant growth by taking second differences. These are an
        # invertible transform on the Helmert subspace. Score gaps are invariant.
        for spec in [t for t in v['designs'] if t['levels']==h]:
            if spec['bad']:
                raise ValueError('Unexpected invalid design')
            R = np.eye(3) if spec['view']=='routes' else np.array([[1,-1,0],[0,1,-1]])
            D = np.kron(np.diff(np.eye(h),n=2,axis=0),R)
            noise = spec['noise']
            sample_noise = np.sqrt([b for _,b in moments])[:,None,None,None]*errors[None,:,:h]*noise
            data = sims[:,:,:h]+sample_noise
            x = np.vstack([history,data.reshape(-1,h,3)]).reshape(-1,h*3)@D.T
            score = []
            for V,b in moments:
                Y = D@(V+np.eye(3*h)*(b*noise**2))@D.T
                eig,U = eigh(Y,driver='evd')
                require(min(eig)>0,'Covariance must be positive')
                qf = np.mean((x@(U/np.sqrt(eig)))**2,axis=1)
                score.append(np.log(eig).sum()+len(eig)*np.log(qf))
            scores = np.stack(score,axis=1)
            off = n*37
            old = np.array([[float(r[k]) for r in table[off:off+37]] for k in ('monthly','daily')])
            np.testing.assert_allclose(scores[:2]-scores[:2,:1],old-old[:,:1],rtol=5e-8,atol=2.e-5)
            fitted = np.argmin(scores,axis=1)
            require(list(fitted[:2])==[spec['monthly'],spec['daily']],'Actual ranking')
            hits = np.stack([np.bincount(r,minlength=37) for r in fitted[2:].reshape(37,1024)])
            stored = np.array([[int(r['as_'+str(k)]) for k in range(37)] for r in cm[off:off+37]])
            np.testing.assert_array_equal(stored,hits)
            joint = np.diag(hits)
            names = np.array(s.sc.KEYS)
            fam = (hits*(names[:,None]==names)).sum(1)
            for name,b in [('joint',joint),('family',fam)]:
                require(spec['min_'+name]==min(b) and spec['pass_'+name]==sum(b>=819.2)
                        and abs(spec['mean_'+name]-b.mean()/1024)<1.e-12,'Recovery')
            n += 1
            print('Verified',h,spec['view'],noise,flush=True)
    require(n*37==len(table)==len(cm),'All tables')
    print('Verified',n,'designs and',len(cm)*1024,'classifications')


class Shape(unittest.TestCase):
    def test_record(self):
        v = s.validate(read(s.OUT))
        self.assertEqual(len(v['designs']),18)
        self.assertTrue(all(not d['bad'] for d in v['designs']))

    def test_unstable_case(self):
        W = np.ones((15,1))
        kernel,cond = s.weights(W,s.contrast(5),np.eye(3),0.)
        self.assertIsNone(kernel)

    def test_contrast(self):
        for n in s.HORIZONS:
            D = s.contrast(n)
            np.testing.assert_allclose(D@np.arange(n),0.,atol=2.e-13)
            self.assertEqual(np.linalg.matrix_rank(D),n-2)

    def test_common_scale(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(50,4))
        kernels = [(rng.normal(size=(4,4)),0.,0.) for _ in range(4)]
        old,new = [s.scores(t*x,kernels) for t in [1.,70.]]
        np.testing.assert_allclose(new-old,8.*np.log(70.))

    def test_omit(self):
        v = deepcopy(read(s.OUT))
        v['designs'].pop(3)
        with self.assertRaises(ValueError):
            s.validate(v)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        audit(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
