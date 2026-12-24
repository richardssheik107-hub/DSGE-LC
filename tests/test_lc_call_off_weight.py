"""Independent bisection and signed endpoint checks for the local inventory exercise."""
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from scripts.lc_evidence import call_off_weight as cw
from scripts.lc_evidence.record import digest,read,require,rows


class Weight(unittest.TestCase):
    def test_design(self):
        d = cw.validate(read(cw.OUT))
        self.assertEqual(sum(x['n'] for u in d['cases'] for x in u['samples']),6000)
        for fn in [lambda a:a.update(common=2,price_q=3),
                   lambda a:a.update(separate=1000),lambda a:a.update(wide_pair=-1)]:
            v = deepcopy(d)
            fn(v['cases'][0]['samples'][0])
            self.assertRaises(ValueError,cw.validate,v)

    def test_singletons_and_wrong_sign(self):
        # x/sqrt(1+x^2) at x=0, plus a non-grid tangency 1/sqrt(1+(x-r)^2).
        r = .3117
        c = np.array([[[0.,1.,1.,0.,1.],[1.,0.,1+r*r,-r,1.],[0.,1.,1.,0.,1.]]])
        w,_,ok = cw.solve(c,np.array([[0.,1.,-.5],[0.,1.,-.4]]))
        self.assertEqual(w[0,ok[0,:,0]].max(),0.)
        self.assertLess(min(abs(w[0,ok[0,:,1]]-r)),1.e-13)
        self.assertFalse(ok[0,:,2].any())

    def test_constant_and_linear(self):
        c = np.array([[[.5,0.,1.,0.,0.],[0.,1.,1.,0.,0.],[1.,0.,1.,1.,0.]]])
        h = 1./np.sqrt(3)
        w,_,ok = cw.solve(c,np.array([[.5,.17,h],[.5,.37,h]]))
        self.assertTrue(ok[0,:,0].all())
        np.testing.assert_allclose([w[0,ok[0,:,1]].min(),w[0,ok[0,:,1]].max()],[.17,.37])
        self.assertAlmostEqual(w[0,ok[0,:,2]].min(),1.)

    def test_interior_flat_rejected(self):
        rng = np.random.default_rng(26)
        p,q,b,i = rng.normal(size=(4,2,15))
        with self.assertRaises(ValueError):
            cw.coefficients(p,q,b,i,-2*i,1.,1.)


def independent(X,Y,Z,limits):
    """Use signed correlations and bisection on monotone segments, without polynomial roots."""
    dot = lambda a,b:np.sum(a*b,axis=2)
    x = X/np.linalg.norm(X,axis=2,keepdims=True)
    a,b = dot(x,Y),dot(x,Z)
    A,B,C = dot(Y,Y),dot(Y,Z),dot(Z,Z)
    den = b*B-a*C
    stationary = np.divide(a*B-b*A,den,out=np.zeros_like(den),where=den!=0)
    stationary = np.clip(stationary,0,1)

    def metric(weights):
        return (a+weights*b)/np.sqrt(A+weights*(2*B+C*weights))

    left = np.stack([np.zeros_like(A),stationary],axis=0)
    right = np.stack([stationary,np.ones_like(A)],axis=0)
    start,stop = metric(left),metric(right)
    knots = [left[0],stationary,right[1]]
    for target in limits:
        lo,hi = left.copy(),right.copy()
        valid = (start-target)*(stop-target)<=0
        for _ in range(50):
            mid = .5*(lo+hi)
            choose = (metric(mid)<target)==(stop>start)
            lo = np.where(choose,mid,lo)
            hi = np.where(choose,hi,mid)
        knots.extend(np.where(valid,.5*(lo+hi),left))
    pts = np.sort(np.hstack(knots),axis=1)
    pts = np.sort(np.hstack([pts,.5*(pts[:,1:]+pts[:,:-1])]),axis=1)
    # Evaluate signed correlations from centered physical vectors at all admissible breakpoints.
    g = Y[:,None]+Z[:,None]*pts[:,:,None,None]
    z = (x[:,None]*g).sum(3)/np.linalg.norm(g,axis=3)
    return pts,z


def audit(level,anchor,ref,sample,observed,lines):
    w = np.concatenate([level[:,i:i+16] for i in (20,36,60,76,92)])
    first = np.diff(w[:,:,8])
    half = np.exp(anchor[2])
    ready = np.diff(2*(w[:,:,2]-anchor[2])*half-2*(w[:,:,8]-anchor[8]))
    P,Q,B = np.diff(w[:,:,0]),np.diff(w[:,:,1]),(w[:,:,3]-w[:,:,0])[:,1:]
    er = np.stack([B,first,ready],axis=2)
    controls = np.stack([np.ones_like(Q),P,Q],axis=2)
    residual = er-controls@(np.linalg.pinv(controls)@er)
    lag = lambda x:np.column_stack([x-x.mean(1)[:,None],np.zeros(len(x))])
    center = lambda x:x-x.mean(1)[:,None]
    X = np.stack([center(P),center(Q),residual[:,:,0],lag(Q[:,1:]),center(B)],axis=1)
    Y = np.stack([center(first),center(first),residual[:,:,1],lag(first[:,:-1]),center(first)],axis=1)
    Z = np.stack([center(ready),center(ready),residual[:,:,2],lag(ready[:,:-1]),center(ready)],axis=1)
    bounds = np.asarray(observed['full'])[:,[1,3,6,3,5]].copy()
    bounds[:,3] = np.asarray(observed['lag'])[:,3]
    wgt,v = independent(X,Y,Z,bounds)
    ok = (v>=bounds[0]-1.e-10)&(v<=bounds[1]+1.e-10)
    mask = np.array([[int(s) for s in r['mask'][:5]] for r in lines])
    np.testing.assert_array_equal(mask,ok.any(1))
    np.testing.assert_array_equal(mask.sum(0),sample['individual'][:5])
    counts = lambda subset:ok[:,:,subset].all(2).any(1).sum()
    np.testing.assert_array_equal([counts([i,j]) for i in range(4) for j in range(i+1,4)],sample['pair'])
    np.testing.assert_array_equal([counts([j for j in range(4) if j!=i]) for i in range(4)],sample['omit'])
    require(counts([0,1,2,3])==sample['common'] and mask[:,:4].all(1).sum()==sample['separate'],
            'Common and separate weights')
    pair = ok[:,:,0]&ok[:,:,2]
    low = np.where(pair,wgt,2).min(1)
    high = np.where(pair,wgt,-1).max(1)
    ix = np.flatnonzero(pair.any(1))
    for i,r in zip(ix,sample['survivors'],strict=True):
        require(int(lines[i]['path'])==r['path'] and int(lines[i]['start'])==r['start'],'Survivor key')
        np.testing.assert_allclose([low[i],high[i]],[r['left'],r['right']],rtol=0.,atol=1.e-9)
        np.testing.assert_allclose([v[i,:,1].min(),v[i,:,1].max()],r['qi'],rtol=0.,atol=1.e-10)
        np.testing.assert_allclose([v[i,:,3].min(),v[i,:,3].max()],r['lag'],rtol=0.,atol=1.e-10)
    # SD is a norm of a convex combination of endpoint growth vectors.
    sd_max = max(np.std(first/anchor[8],axis=1,ddof=1).max(),
                 np.std((first+ready)/(2*half-anchor[8]),axis=1,ddof=1).max())
    np.testing.assert_allclose([sd_max,v[:,:,0].min(),v[:,:,2].min()],
                               [sample['max_sd_i'],sample['minimum_pi'],sample['minimum_partial']],
                               atol=1.e-10,rtol=0)
    require(sd_max<observed['full'][0][9] and sample['individual'][-1]==0 and
            not any(int(r['common']) for r in lines) and ref.shape==(len(lines),14),'Scale or joint finding')


def local(src,out):
    d = cw.validate(read(out/'audit.json'))
    require(d==read(cw.OUT) and digest(src/'audit.json',True)==d['screen'],'Certificates')
    panel = rows(out/'support.csv',d['local_sha256']['support.csv'])
    ref = read(src/'audit.json')
    offset = 0
    for u,v in zip(d['cases'],ref['cases'],strict=True):
        file = src/v['file']
        require(digest(file)==u['sha256'],'Screen input')
        with np.load(file,allow_pickle=False) as bank:
            for j,a in enumerate(u['samples']):
                selected = panel[offset:offset+a['n']]
                for i,r in enumerate(selected):
                    require((int(r['s']),float(r['kappa']),int(r['batch']),int(r['start']),int(r['path']))==
                            (u['s'],u['kappa'],j,(20,36,60,76,92)[i//(a['n']//5)],i%(a['n']//5)),
                            'Window identity')
                audit(bank[f'values{j}'],bank['base'],bank[f'windows{j}'],a,ref['range'],selected)
                offset += a['n']
    require(offset==len(panel)==6000,'Coverage')
    print('Checked all 6,000 windows by independent signed bisection and SD endpoint bounds.')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
