"""Leave-out masks, a signed cone with interior extrema, and private OLS re-evaluation."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize import minimize

from scripts.lc_evidence import late_signs as ls
from scripts.lc_evidence.record import read,require,rows


class Signs(unittest.TestCase):
    def test_stated_scope(self):
        v = ls.validate(read(ls.OUT))
        self.assertEqual(len(v['plan']['evaluation']),6)
        self.assertEqual(v['plan']['evaluation'][-1],'2026-02')
        for edit in [lambda z:z['plan'].update(session=11),
                     lambda z:z['quotes']['close']['drop_pair']['pq'].update(n=4),
                     lambda z:z['quotes']['settle']['drop_month']['pi'].update(plus=7)]:
            z = deepcopy(v)
            edit(z)
            self.assertRaises(ValueError,ls.validate,z)

    def test_windows(self):
        cuts = list(ls.masks())
        self.assertEqual([len(ids) for _,_,ids in cuts],[5]+[4]*5+[4,3,3,3,3,4])
        for mode,j,ids in cuts[6:]:
            self.assertEqual(mode,'drop_month')
            self.assertNotIn(j,set(ids)|set(ids+1))

    def test_extrema_inside(self):
        # In direction (1,0), both vertices yield sqrt(.5) but the interior reaches 1.
        design = np.eye(2,6)
        low,high = np.zeros(6),np.ones(6)
        low[:2] = [1,-1]
        for target,expect,sgn in [([1.,0.],[2**-.5,1.],1),([-1.,0.],[-1.,-2**-.5],-1),
                                  ([0.,1.],[-2**-.5,2**-.5],0)]:
            a,b,s,f = ls.bound(np.array(target),design,low,high)
            np.testing.assert_allclose([a,b],expect,atol=2.e-10,rtol=0)
            self.assertEqual(s,sgn)
            self.assertGreater(f,0.)

    def test_flat_possible(self):
        r = ls.bound(np.ones(2),np.eye(2,6),-np.ones(6),np.ones(6))
        self.assertEqual(r,(-1.,1.,0,0.))


def correlations(y,stock):
    y = y/np.linalg.norm(y)
    return stock@y/np.linalg.norm(stock,axis=1)


def projected(controls,z):
    return z-controls@np.linalg.lstsq(controls,z,rcond=None)[0]


def stock_test(rec,rows0,idx,x,chart):
    controls = np.ones((len(idx),1))
    if rec['metric']=='partial_ib_pq':
        controls = np.column_stack([controls,x[:,:2]])
    direction = projected(controls,x[:,{'pi':0,'qi':1,'ib':3,'partial_ib_pq':3}[rec['metric']]])
    direction /= np.linalg.norm(direction)
    delta = np.log([float(r['chart_hi'])/float(r['chart_lo']) for r in rows0])
    lower = np.log([float(r['chart_lo']) for r in rows0])
    values = lower+chart*delta
    scores = projected(controls,np.diff(values)[:,idx].T).T
    projections = scores@direction
    signed = 1 if min(projections[:64])>1.e-10 else -1 if max(projections[:64])<-1.e-10 else 0
    require(signed==int(rec['sign']),'Sign at all level corners')
    val = correlations(direction,scores)
    low,high = float(rec['lo']),float(rec['hi'])
    require(low<=val.min()+2.e-10 and val.max()<=high+2.e-10,'Sample escaped bound')
    # Check continuous attainable limits by optimizing over six independent reading coordinates,
    # rather than projecting onto a cone of normalized vertices.
    a = projected(controls,np.diff(lower)[idx])
    b = projected(controls,np.diff(np.diag(delta),axis=0)[idx])
    gaps = []
    for sign,target in [(1.,low),(-1.,high)]:
        def objective(w):
            r = a+b@w
            scale = np.linalg.norm(r)
            h = sign*direction@r/scale
            return h, b.T@(sign*direction/scale-h*r/scale**2)
        best = np.argmin(val*sign)
        err = abs(val[best]-target)
        if err>1.e-8:
            ans = minimize(objective,chart[best],jac=True,method='SLSQP',bounds=[(0.,1.)]*6,
                           options=dict(ftol=1.e-13,maxiter=300))
            require(ans.success and ans.x.min()>=0 and ans.x.max()<=1,'Bounded witness')
            err = abs(sign*ans.fun-target)
        gaps.append(err)
    require(max(gaps)<2.e-7,'Independent endpoint recovery')
    return max(gaps)


def local(original,new,folder):
    v = ls.validate(read(folder/'audit.json'))
    require(v==read(ls.OUT),'Result mismatch')
    old = [r for r in rows(original/'calendar.csv',v['data'][0]) if r['slot']=='10']
    fresh = rows(new/'levels.csv',v['data'][1])
    require(old[-1]['month']==fresh[0]['month']=='2025-09' and fresh[-1]['month']=='2026-02','Holdout')
    panel = rows(folder/'profiles.csv',v['local_sha256']['profiles.csv'])
    require(len({tuple(r[k] for k in ('origin','quote','mode','index','metric')) for r in panel})==
            len(panel)==482,'Output keys')
    chart = np.vstack([np.array(list(product([0.,1.],repeat=6))),
                       np.random.default_rng(202612250239).uniform(size=(2000,6))])
    checked = []
    for rec in panel:
        key,index,mode = rec['metric'],int(rec['index']),rec['mode']
        survey = rec['origin']
        src = fresh if survey=='chart' else old[:16]
        stock = 'chart_mid' if survey=='chart' else survey
        col = lambda k:np.array([float(r[k]) for r in src])
        rate = lambda a:np.log(a[1:]/a[:-1])
        x = np.stack([rate(col('spot')/col('cpi')),rate(col('q')),rate(col(stock)),
                      np.log(col(rec['quote'])[1:]/col('spot')[1:])],axis=1)
        ids = [k for k in range(len(x)) if (mode not in ('drop_pair','drop_month') or k!=index)
               and (mode!='drop_month' or k+1!=index) and (mode!='rolling' or index<=k<index+5)]
        x = x[ids]
        require(len(x)==int(rec['n']),'No cross-gap difference')
        if key=='partial_ib_pq':
            z = projected(np.column_stack([np.ones(len(x)),x[:,:2]]),x[:,2:])
            value = np.corrcoef(z.T)[0,1]
        else:
            j,k = ['pqib'.index(char) for char in key]
            value = np.corrcoef(x[:,j],x[:,k])[0,1]
        np.testing.assert_allclose(float(rec['value']),value,atol=1.e-10,rtol=0)
        if survey=='chart' and key in ['pi','qi','ib','partial_ib_pq']:
            checked.append(stock_test(rec,src,ids,x,chart))
        else:
            require(float(rec['lo'])==float(rec['hi'])==float(rec['value']),'Exact fields')
    require(len(checked)==74,'Chart comparisons')
    print('Independent 482 correlations, 74 interval checks, 64 vertices + 2000 interiors each,',
          'endpoint error',max(checked))


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
