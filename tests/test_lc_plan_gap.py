"""Independent plan FOC and basis audit. No re-solving or branch subsetting.

--local RESPONSES GAP reopens the lower/upper controls from the inventory reset
and all their equally probable children. Producer weights are archived inputs;
individual future consumptions are not present in the two input archives.
"""
from copy import deepcopy
from math import fsum, sqrt
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import plan_gap as pg
from scripts.lc_evidence.record import digest, read, require
from tests import test_lc_inventory_reset as reset


COLS = ('planned expected stock_step interaction discount residual basis '
        'anticipated_price_change premium spot forward next_spot').split()
COMPARE = 'planned q inv spot forward expectation premium basis peak floor settlement'.split()
EPS = 1.e-10
H = .002*reset.Q


def near(a,b,tol=2.e-12):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0.,equal_nan=False)


def identities(a,L,tol):
    p,q,m,i,d,r,b,g,h,s,f,u = np.moveaxis(np.asarray(a),-1,0)
    near(p-q,i+d+r,tol)
    near(i,L*m,tol)
    near(g-h,b,tol)
    near(b,f-s,tol)
    near(g,u-s,tol)
    near(h,u-f,tol)


def public(v):
    pg.validate(v)
    earlier = read(pg.ir.OUT)
    archives = read(pg.ir.rj.OUT)['cases'][6:]
    require(v['plan']['eps']==EPS and v['columns']==COLS and not v['local_sha256']
            and earlier['plan']['times']==reset.DATES.tolist() and earlier['plan']['small']==.001
            and earlier['plan']['arms'][-2:]==['lower','upper'],'Common design')
    for t,a,b,source in zip(reset.CASES,v['cases'],earlier['cases'],archives,strict=True):
        require(t==(a['s'],a['label']) and source['design']=='long'
                and source['archive']==b['audit']['archive'] and len(bytes.fromhex(a['file']))==32
                and a['peak']>=a['plan_peak']>=0 and set(a['gap'])==set(COMPARE)
                and min(a['gap'].values())>=0 and a['failed']==sum(b['failed'][2:]),'Files and flags')
        rho = {'separate':0.,'plus':.5,'minus':-.5}[a['label']]
        near(a['coefficient'],rho*sqrt(source['h']/source['k']),1.e-13)
        near(a['peak'],max(b['peak'][2:]))
        slopes = a['slopes']
        avg,low,high,pos,neg = [np.asarray(slopes[k]) for k in ('avg','low','high','positive','negative')]
        require(low.shape==avg.shape==high.shape==pos.shape==neg.shape==(len(COLS),)
                and np.isfinite([low,avg,high]).all() and (low<=avg+1.e-11).all()
                and (high>=avg-1.e-11).all() and (pos>=0).all() and (neg>=0).all()
                and (pos+neg<=320).all() and 0<=slopes['opposite']<=320
                and 0<=slopes['stable_sign']<=320,'Unfiltered slopes')
        identities(avg,a['coefficient'],1.e-10)
        np.testing.assert_array_equal(high>EPS,pos>0)
        np.testing.assert_array_equal(low< -EPS,neg>0)
        for k in ('planned','expected','basis','premium','spot','forward'):
            i = COLS.index(k)
            j = earlier['columns'].index('expectation' if k=='expected' else k)
            for x,key in [(avg,'mean'),(low,'low'),(high,'high')]:
                near(x[i],b['summary'][key][j],1.e-8)
        # Opposite and stable status can sometimes be determined directly from interval endpoints.
        if low[0]>EPS or high[0]<-EPS:
            require(slopes['opposite']==(neg[1] if low[0]>EPS else pos[1]),'Opposite sign counts')
            if low[1]+low[3]>EPS or high[1]+high[3]<-EPS:
                same = (low[0]>EPS)==(low[1]+low[3]>EPS)
                require(slopes['stable_sign']==320*int(same),'Stable sign counts')
    return v


def direct(z,L):
    """Use the covariance of the nominal output target and unnormalized weights."""
    shape = z['planned'].shape
    flat = {k:np.asarray(z[k]).reshape(-1,16) for k in ('q_next','inv_next','spot_next','w')}
    require(all(np.asarray(z[k]).shape==shape+(16,) for k in flat) and
            all(np.isfinite(u).all() and u.min()>0 for u in flat.values()),'Positive 16-way archive')
    result,raw = [],[]
    for j,(plan,stock,s,f) in enumerate(zip(*(z[k].ravel() for k in ('planned','inv','spot','forward')),
                                            strict=True)):
        q,di,r,w = flat['q_next'][j],flat['inv_next'][j]-stock,flat['spot_next'][j],flat['w'][j]
        eq,ei,ep,ew = [fsum(x)/16 for x in (q,di,r,w)]
        # Cov(w,Q+L*dI)/E(w), separate from the ordinary equal-weight means.
        adjustment = fsum((w-ew)*((q-eq)+L*(di-ei)))/(16*ew)
        residual = fsum(w*(plan-q))-L*fsum(w*di)
        result.append([plan,eq,ei,L*ei,adjustment,residual/(16*ew),f-s,ep-s,ep-f,s,f,ep])
        raw.append(residual)
    return np.array(result).reshape(*shape,len(COLS)),np.array(raw).reshape(shape)


def check_slopes(x,d):
    a = x.reshape(320,-1)
    require(a.shape==(320,len(COLS)) and np.isfinite(a).all(),'All paired histories and times')
    p,q,_,inv = a.T[:4]
    opposite = ((p>EPS)&(q< -EPS))|((p< -EPS)&(q>EPS))
    same = ((p>0)&(q+inv>EPS))|((p<0)&(q+inv< -EPS))
    require(d['opposite']==np.count_nonzero(opposite) and
            d['stable_sign']==np.count_nonzero(same),'Paired slope signs')
    near(d['avg'],[fsum(x)/320 for x in a.T],1.e-11)
    np.testing.assert_array_equal(d['low'],a.min(0))
    np.testing.assert_array_equal(d['high'],a.max(0))
    np.testing.assert_array_equal(d['positive'],np.count_nonzero(a>EPS,axis=0))
    np.testing.assert_array_equal(d['negative'],np.count_nonzero(a< -EPS,axis=0))


def local(folder,out):
    v = public(read(pg.OUT))
    old = read(pg.ir.OUT)
    require(read(out/'audit.json')==v,'Stored gap report')
    for row,ref in zip(v['cases'],old['cases'],strict=True):
        tag = f"s{row['s']}_{row['label']}"
        base = folder/tag
        new = out/(tag+'.npz')
        require(read(base/'audit.json')==ref['audit'] and digest(base/'responses.npz')==ref['audit']['data']
                and digest(new)==row['file'],'Source identity '+tag)
        with np.load(base/'responses.npz',allow_pickle=False) as a:
            before = dict(a)
        with np.load(new,allow_pickle=False) as a:
            z = dict(a)
        flags = reset.residual_flags(before)[2:]
        reset.balances(before)
        np.testing.assert_array_equal(z['state'],before['state'][2:])
        x = z['state']
        require(x.shape==(2,32,10,27) and np.isfinite(x).all(),'All perturbations')
        near(x[1,...,18]-x[0,...,18],H,1.e-14)
        ix = np.arange(27)!=18
        np.testing.assert_array_equal(x[0,...,ix],x[1,...,ix])
        require(all(z[k].shape==(2,32,10) and np.isfinite(z[k]).all()
                    for k in ('planned','q','inv','spot','forward','raw','settlement','peak','floor')),
                'Current values and residuals')
        failed = (z['peak']>1.e-8)|(z['settlement']>1.e-12)|(z['floor']<=0.)
        np.testing.assert_array_equal(failed,flags)
        require(failed.sum()==row['failed'] and z['peak'].max()==row['peak']
                and abs(z['raw']).max()==row['plan_peak'],'Every failure included')
        L = row['coefficient']
        terms,foc = direct(z,L)
        near(z['terms'],terms,1.e-13)
        near(z['raw'],foc,1.e-15)
        columns = before['columns'].tolist()
        baseline = before['raw'][2:]
        near(foc,baseline[...,columns.index('plan_foc')],1.e-13)
        near(foc,-baseline[...,columns.index('mean_decomposition')],1.e-13)
        near(z['raw'],z['terms'][...,5]*z['w'].sum(-1),1.e-15)
        near(terms[...,1],before['expectation'][2:])
        near(terms[...,1]-z['planned'],before['expected_miss'][2:])
        near(terms[...,11],before['forecast'][2:])
        identities(terms,L,1.e-13)
        for k in COMPARE:
            level = z[k] if k in z else z['terms'][...,COLS.index('expected' if k=='expectation' else k)]
            error = abs(before[k][2:]-level).max()
            require(error==row['gap'][k] and error<=2.e-12,'Level replay '+k)
        near(z['slopes'],(terms[1]-terms[0])/H,1.e-11)
        identities(z['slopes'],L,1.e-10)
        check_slopes(z['slopes'],row['slopes'])
    print('6 cases, 1,920 slope pairs, 3,840 current states and 61,440 next branches verified.')



def fixture():
    def halves(low,high):
        return np.array([[low]*8+[high]*8],float)
    return dict(planned=np.array([4.]),inv=np.array([2.]),spot=np.array([2.]),forward=np.array([2.75]),
                q_next=halves(2,4),spot_next=halves(1,5),inv_next=halves(3,4),w=halves(1/16,3/16))


class PlanGap(unittest.TestCase):
    def test_public(self):
        public(read(pg.OUT))

    def test_mutations(self):
        cert = read(pg.OUT)
        for key in ('rate','identity','failures','label','signs'):
            v = deepcopy(cert)
            r = v['cases'][0]
            if key=='rate':
                r['coefficient'] += .2
            elif key=='identity':
                r['slopes']['avg'][-1] += .1
            elif key=='failures':
                r['failed'] += 1
            elif key=='label':
                v['columns'][2] = 'stock_level'
            else:
                r['slopes']['stable_sign'] = -1
            with self.subTest(key=key),self.assertRaises((AssertionError,ValueError)):
                public(v)

    def test_probability_and_foc(self):
        for L in (0.,-.5,.5):
            z = fixture()
            y,foc = pg.terms(z,L)
            # E q'=3, normalized tilted mean 3.5. E spot'=3 even under unequal w.
            gap = .5-1.75*L
            near(y[0],[4.,3.,1.5,1.5*L,.5+.25*L,gap,.75,1.,.25,2.,2.75,3.])
            near(foc,[2*gap])
            independent,raw = direct(z,L)
            near(y,independent)
            near(foc,raw)
            z['w'] *= 3.
            weighted,scaled = pg.terms(z,L)
            near(y,weighted)
            near(scaled,3*raw)
            z['w'][:] = 1/16
            plain,_ = pg.terms(z,L)
            near(plain[...,4],0.)
            near(plain[...,5],1.-1.5*L)
            near(plain[...,6:],y[...,6:])

    def test_branch_integrity(self):
        a = fixture()
        y,foc = pg.terms(a,.25)
        for k in ('q_next','inv_next','spot_next','w'):
            a[k] = a[k][:,::-1]
        b,raw = pg.terms(a,.25)
        near(b,y)
        near(raw,foc)
        for weights in (np.zeros((1,16)),np.ones((1,15))):
            a['w'] = weights
            with self.assertRaises(ValueError):
                pg.terms(a,.25)

    def test_signs(self):
        slopes = np.zeros((32,10,12))
        # Stable sign compares p with q+interaction; opposite uses p versus q alone.
        a = slopes.reshape(320,12)
        a[:5,0] = [1.,-1.,EPS,2*EPS,0.]
        a[:5,1] = [-1.,1.,-2.,-EPS,-1.]
        a[:5,3] = [2.,-2.,0.,0.,0.]
        a[:,4] = a[:,0]-a[:,1]-a[:,3]
        stats = pg.summary(slopes)
        check_slopes(slopes,stats)
        self.assertEqual((stats['opposite'],stats['stable_sign']),(2,2))
        slopes[0,1,8] += .01
        with self.assertRaises(AssertionError):
            pg.summary(slopes)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
