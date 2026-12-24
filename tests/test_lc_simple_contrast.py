"""Check the five-term contrast using generalized eigenvalues in original coordinates."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.linalg import eigvalsh

from scripts.lc_evidence import simple_contrast as s
from scripts.lc_evidence.record import digest,read,require,rows


def covariance_ratio(y):
    p,q,i,b = y.T
    C = np.cov([p,q,i,b])
    lag = np.cov(i[:-1],q[1:])[0,1]
    return (-6*C[0,1]+4*C[3,3]+6*C[3,0]+2*C[2,3]+lag)/C[0,0],C[0,0]


def local(night):
    v = s.validate(read(s.OUT))
    out = night/'简约对照A'
    require(v==read(out/'audit.json'),'Record')
    tab = rows(out/'checks.csv',v['local_sha256']['checks.csv'])
    src = night/'矩约束B/operators.npz'
    require(digest(src)==v['inputs'],'Earlier operators')
    with np.load(src,allow_pickle=False) as f:
        for tag in ('primary','clock','envelope'):
            Y = f[tag]
            T = -6*Y[:,2]+4*Y[:,3]+6*Y[:,4]+2*Y[:,8]+Y[:,9]
            np.testing.assert_allclose(v['scores'][tag],[min(T),max(T)],atol=1.e-13,rtol=0.)
        M = f['raw']
        A = -6*M[:,2]+4*M[:,3]+6*M[:,4]+2*M[:,8]+M[:,9]
        test = [eigvalsh(a,p)[0] for a,p in zip(A,M[:,0],strict=True)]
        np.testing.assert_allclose(test,[float(r['lower']) for r in tab if int(r['start']) in (20,42,64,86)],
                                   rtol=0.,atol=2.e-10)
    require(len(tab)==5256,'Whole grid')
    limit = v['scores']['envelope'][1]
    for j in range(0,len(tab),4*219):
        h = tab[j]
        rule = s.native(int(h['s']),h['label'])
        for k,H in enumerate(rule):
            lag = np.arange(21,-1,-1)[:,None]
            ix = np.arange(240)-lag
            data = np.zeros((22,240,4,3))
            data[ix>=0] = H[ix[ix>=0]]
            p,q,i = np.diff(data[:,:,:3],axis=0).transpose(2,0,1,3)
            b = data[1:,:,3]
            def moments(x,y):
                u,w = x-x.mean(0),y-y.mean(0)
                z = u.transpose(1,2,0)@w.transpose(1,0,2)/(len(x)-1)
                return (z+z.transpose(0,2,1))*.5
            P = moments(p,p)
            T = moments(b,4*b+6*p+2*i)-6*moments(q,p)+moments(i[:-1],q[1:])
            D = T-limit*P
            e,Q = np.linalg.eigh(D)
            negative = (Q*np.maximum(-e[:,None,:],0))@Q.transpose(0,2,1)
            for lo in [0,20]:
                trial = (D-(.05 if lo==0 else .10)*negative).cumsum(0)[21+lo:]
                require(np.linalg.eigvalsh(trial).min()>0,'Robust sufficient certificate')
            for t,row in enumerate(tab[j+k*219:j+(k+1)*219]):
                require(int(row['start'])==t and int(row['corner'])==k and row['s']==h['s'] and
                        row['label']==h['label'],'Ordered cells')
                p0 = P[:t+22].sum(0)
                true = eigvalsh(T[:t+22].sum(0),p0)[0]
                rate = 1+(true-limit)/eigvalsh(negative[:t+22].sum(0),p0)[-1]
                require(abs(float(row['lower'])-true)<1.e-9 and abs(float(row['ratio'])-rate)<1.e-8,'Every start')
    series = rows(out/'score.csv',v['local_sha256']['score.csv'])
    scores = []
    for key in ('first','fresh','reference'):
        folder = night/'交互A/ratio_paths/s4_separate'/key
        blocks = []
        for t in range(0,120,12):
            with np.load(folder/f't{t}.npz',allow_pickle=False) as f:
                levels = [f['spot'],f['q'],.5*(f['inv']+f['physical'])]
                blocks.append(np.stack([*np.log(levels),np.log(f['forward']/f['spot'])],axis=-1))
        z = np.concatenate(blocks)
        for t in (20,42,64,86):
            for j in range(16):
                U = np.c_[np.diff(z[t:t+22,j,:3],axis=0),z[t+1:t+22,j,3]]
                scores.append(covariance_ratio(U))
    np.testing.assert_allclose(scores,[[float(r['score']),float(r['p'])] for r in series],atol=1.e-10,rtol=0.)
    require((np.array(scores)[:,0]<=limit).sum()==v['windows']['below'],'Realization counts')
    print('Verified all 5256 contrasts, both variance bounds and 192 realized scores')


class SimpleContrastTest(unittest.TestCase):
    def test_evidence(self):
        v = s.validate(read(s.OUT))
        self.assertGreater(v['tests']['all']['sufficient'],1.05)
        self.assertGreater(v['tests']['after20']['sufficient'],1.10)
        self.assertTrue(0<v['windows']['below']<192)

    def test_convolution(self):
        H = np.random.default_rng(2524).normal(size=(240,4,3))
        P,A = s.series(H)
        for t in (0,17,81,218):
            G = s.ms.operators(H,t)
            np.testing.assert_allclose(P[:22+t].sum(0),G[0],atol=1.e-10,rtol=0.)
            np.testing.assert_allclose(A[:22+t].sum(0),np.einsum('j,jkl->kl',s.W,G),atol=1.e-10,rtol=0.)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(Path(sys.argv[2]))
    else:
        unittest.main()
