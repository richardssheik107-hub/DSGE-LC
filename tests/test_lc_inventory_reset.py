"""Independent audit of the four one-period opening-inventory changes.

--local ROOT RESPONSES OUT reads the original long histories and archived conditions.
Unstored successor controls are not reconstructed or treated as fresh solutions.
"""
from copy import deepcopy
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import inventory_reset as ir
from scripts.lc_evidence.record import VERIFY, digest, read, require, rows
from tests import test_lc_joint_comparison as original


DATES = np.arange(24,223,22)
CASES = list(product((4,1),('separate','plus','minus')))
ARMS = ['lag','lag_funded','lower','upper']
FIELDS = 'q spot forward inv physical planned expectation ds basis premium'.split()
LIMIT = 1.e-10
Q,P = read(VERIFY/'lc_evidence_notice_read_20261223.json')['groups']['reference_0']['anchor']


def near(x,y,tol=2.e-12):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0.,equal_nan=False)


def check_union(count,*parts):
    require(max(parts)<=count<=min(320,sum(parts)),'Union of failed observations')


def public(v):
    ir.validate(v)
    p = v['plan']
    require(p['cases']==list(map(list,CASES)) and p['arms']==ARMS and p['times']==DATES.tolist()
            and p['limits']==dict(residual=1.e-8,cash=1.e-12,slack='strictly positive',classification=LIMIT)
            and p['small']==.001 and v['columns']==FIELDS,'Registered resets')
    failed = 0
    for a,case in zip(v['cases'],CASES,strict=True):
        m = a['audit']
        require((m['s'],m['label'])==case and m['plan']==p and len(bytes.fromhex(m['data']))==32,
                'Response identity')
        near([m['q'],m['p']],[Q,P],1.e-14)
        for peak,cash,floor,n in zip(a['peak'],a['cash'],a['floor'],a['failed'],strict=True):
            require(peak>=0 and cash>=0 and np.isfinite([peak,cash,floor]).all() and
                    (n==0)==(peak<=1.e-8 and cash<=1.e-12 and floor>0),'All three limits')
            failed += n
        b = a['summary']
        require(0<=b['baseline']<=320 and 0<=b['mean_movement']<=b['max_movement'] and
                len(b['reset'])==2,'All paired levels')
        check_union(b['local_flags'],b['baseline'],*a['failed'][2:])
        for j,r in enumerate(b['reset']):
            check_union(r['flagged'],b['baseline'],a['failed'][j])
            scores = np.asarray(r['scores'])
            require(scores.shape==(2,3,3) and np.isfinite(scores).all() and
                    abs(scores[:,0]).max()<=1.+1.e-12 and
                    min(r['opposite'],r['flat'],r['same'])>=0,'Two stocks and three outcomes')
            near(scores[:,0],scores[:,1]+scores[:,2])
            if j:
                near(scores[:,0],np.asarray(b['reset'][0]['scores'])[:,0])
        mean,lo,hi,neg,pos = [np.array(b[k]) for k in ('mean','low','high','negative','positive')]
        require(mean.shape==lo.shape==hi.shape==neg.shape==pos.shape==(10,) and
                (lo<=mean+1.e-11).all() and (hi>=mean-1.e-11).all() and
                (neg>=0).all() and (pos>=0).all() and (neg+pos<=320).all(),'Local slopes')
        require(np.array_equal(lo< -LIMIT,neg>0) and np.array_equal(hi>LIMIT,pos>0),'Slope signs')
        near(mean[0]+.99,mean[4]+mean[7],1.e-9)
        near(mean[8],mean[2]-mean[1],1.e-9)
    require(set(v['local_sha256'])==({'issues.csv'} if failed else set()),'Complete issue ledger')
    return v


def opening(z):
    """Time-major reference archive. State at t-1 already holds the free amount for t-2."""
    base = z['state'][DATES].transpose(1,0,2)
    prior = z['state'][DATES-1,:,18].T
    near(base[...,17],z['planned'][DATES-1].T,1.e-13)
    near(base[...,18],z['inv'][DATES-1].T,1.e-13)
    near(prior,z['inv'][DATES-2].T,1.e-13)
    chosen = np.repeat(base[None],4,axis=0)
    chosen[:2,...,18] = prior
    amount = P*(prior-base[...,18])
    chosen[1,...,12] -= amount
    chosen[1,...,13] += amount
    chosen[2,...,18] -= Q/1000.
    chosen[3,...,18] += Q/1000.
    return chosen


def verify_states(z,x):
    require(x.shape==(4,32,10,27) and x[...,18].min()>0.,'All opening states')
    near(x,opening(z),1.e-14)
    base = z['state'][DATES].transpose(1,0,2)
    fixed = [j for j in range(27) if j not in (12,13,18)]
    np.testing.assert_array_equal(x[...,fixed],np.broadcast_to(base[...,fixed],(4,32,10,24)))
    near(x[...,12]+x[...,13],np.broadcast_to(base[...,12]+base[...,13],(4,32,10)),1.e-13)
    near(x[1,...,12]+P*x[1,...,18],base[...,12]+P*base[...,18],1.e-13)
    near(x[1,...,13]-P*x[1,...,18],base[...,13]-P*base[...,18],1.e-13)
    near((x[2,...,18]+x[3,...,18])/2,base[...,18],1.e-14)


def residual_flags(d):
    raw,cols = d['raw'],d['columns'].tolist()
    require(raw.shape==(4,32,10,560) and np.isfinite(raw).all() and
            sha256('\n'.join(cols).encode()).hexdigest()==original.RAW_SHA,'All 560 conditions')
    for j in range(16):
        for prefix,n in [('E10_E12_E29_E30.transition_branch_',20),('E39.successor_debt_floor_',3)]:
            require(all(f'{prefix}{j}[{k}]' in cols for k in range(n)),'Missing successor condition')
    peak = abs(raw).max(-1)
    cash = raw[...,cols.index('settlement')]
    near(raw[...,cols.index('plan_foc')],-raw[...,cols.index('mean_decomposition')],1.e-13)
    np.testing.assert_array_equal(cash,d['settlement'])
    np.testing.assert_array_equal(peak,d['peak'])
    require(np.isfinite(d['floor']).all() and cash.min()>=0,'Cash and feasibility')
    return ~((peak<=1.e-8)&(cash<=1.e-12)&(d['floor']>0))


def balances(d):
    x = d['state']
    near(d['expectation'],d['planned']+d['expected_miss'])
    near(d['basis'],d['forward']-d['spot'])
    near(d['premium'],d['forecast']-d['forward'])
    near(d['delivered'],d['q']+.99*x[...,18]-d['inv'])
    near(.99*(d['physical']-d['inv']),.25*(.75*d['c']+.25*x[...,5]))
    near(d['ds']+.75*x[...,19]+d['physical'],d['q']+.99*x[...,18])


def covariance(x,actual,previous,adjusted):
    """Direct sample covariance of all 320 cells, always scaled by actual outcome variation."""
    u = x.ravel()
    results = []
    for j in range(3):
        now,old,new = [np.log(a[...,j].ravel()) for a in (actual,previous,adjusted)]
        c = np.cov(np.stack([u,now-old,new-old,now-new]),ddof=1)
        results.append(c[0,1:]/np.sqrt(c[0,0]*c[1,1]))
    return np.array(results).T



def check_summary(z,d,failed,summary):
    # Flatten time first, independently of the saved (path,time) arm arrays.
    bad = ~np.stack([z['passed'][DATES-j] for j in range(3)]).all(0)
    require(summary['baseline']==bad.sum() and
            summary['local_flags']==np.count_nonzero(bad|failed[2].T|failed[3].T),'Inherited flags')
    prior,real = [np.stack([z[k][DATES-j] for k in FIELDS[:3]],-1) for j in (1,0)]
    movement = z['inv'][DATES-1]-z['inv'][DATES-2]
    near(summary['max_movement'],np.max(abs(movement)/Q))
    near(summary['mean_movement'],np.mean(abs(movement)/Q))
    half = z['inv']+.5*(z['client']+z['earmarked'])
    for j,arm in enumerate(summary['reset']):
        alt = np.stack([d[k][j].T for k in FIELDS[:3]],-1)
        delta = real[...,0]-alt[...,0]
        code = lambda a:np.where(abs(a)<=LIMIT,0,np.sign(a))
        direction = code(movement)*code(delta)
        require(arm['opposite']==(direction<0).sum() and arm['flat']==(direction==0).sum()
                and arm['same']==(direction>0).sum() and
                arm['flagged']==np.count_nonzero(bad|failed[j].T),'Unfiltered pair classes')
        for stock,observed in zip((z['inv'],half),arm['scores'],strict=True):
            growth = np.log(stock[DATES-1])-np.log(stock[DATES-2])
            near(covariance(growth,real,prior,alt),observed,2.e-11)
    slopes = np.array([(d[k][3]-d[k][2]).T.ravel()/(.002*Q) for k in FIELDS])
    near(slopes[0]+.99,slopes[4]+slopes[7],1.e-9)
    near(slopes[2]-slopes[1],slopes[8],1.e-9)
    near(slopes[6],slopes[5]+(d['expected_miss'][3]-d['expected_miss'][2]).T.ravel()/(.002*Q),1.e-9)
    for k,fn in [('mean',np.mean),('low',np.min),('high',np.max)]:
        near(summary[k],fn(slopes,axis=1),1.e-11)
    np.testing.assert_array_equal(summary['positive'],(slopes>LIMIT).sum(1))
    np.testing.assert_array_equal(summary['negative'],(slopes< -LIMIT).sum(1))


def local(root,folder,out):
    record = public(read(ir.OUT))
    require(record==read(out/'audit.json'),'Published report')
    originals = read(ir.rj.OUT)['cases'][6:]
    issues = []
    for (s,l),case,res in zip(CASES,originals,record['cases'],strict=True):
        require(original.key(case)==('ratio',s,l,'long'),'Long R6 tapes')
        path = folder/f's{s}_{l}'
        meta = read(path/'audit.json')
        require(meta==res['audit'] and digest(path/'responses.npz')==meta['data'] and
                digest(root/'ratio'/f's{s}_{l}'/'rule.npz')==case['correction'],'Signed responses')
        # Verify every time, seed, transition, original residual and preceding control.
        z,_ = original.archive(root,case)
        with np.load(path/'responses.npz',allow_pickle=False) as a:
            data = dict(a)
        for k in FIELDS+['expected_miss','forecast','delivered','c','settlement','floor','peak']:
            require(data[k].shape==(4,32,10) and np.isfinite(data[k]).all(),'Response field '+k)
        verify_states(z,data['state'])
        balances(data)
        bad = residual_flags(data)
        np.testing.assert_array_equal(bad.sum((1,2)),res['failed'])
        for col,key,op in [('peak','peak',np.max),('settlement','cash',np.max),('floor','floor',np.min)]:
            near(op(data[col],axis=(1,2)),res[key],0.)
        check_summary(z,data,bad,res['summary'])
        for i,j,k in np.argwhere(bad):
            raw = data['raw'][i,j,k]
            binding = data['columns'][abs(raw).argmax()]
            issues.append((s,l,ARMS[i],j,DATES[k],binding,abs(raw).max(),
                           data['settlement'][i,j,k],data['floor'][i,j,k]))
    file = out/'issues.csv'
    require(file.is_file()==bool(issues),'Failure file')
    archived = rows(file,record['local_sha256']['issues.csv']) if issues else []
    for observed,expected in zip(archived,issues,strict=True):
        key = ('s','label','arm','path','t','binding')
        require([observed[k] for k in key]==list(map(str,expected[:6])),'Binding state')
        near([float(observed[k]) for k in ('peak','cash','floor')],expected[6:],0.)
    print('Checked 46,080 original rows, 7,680 reset states, 560 conditions per row,',
          len(issues),'perturbed states flagged.')


def artificial():
    rng = np.random.default_rng(20261225)
    z = {k:rng.uniform(.4,1.5,(240,32)) for k in ('inv','client','earmarked','q','spot','forward','planned')}
    z['physical'] = z['inv']+z['earmarked']+z['client']
    z['passed'] = np.ones((240,32),dtype=bool)
    z['passed'][[22,46,221,223],[0,1,2,3]] = False
    z['state'] = rng.normal(size=(240,32,27))
    z['state'][1:,:,17] = z['planned'][:-1]
    z['state'][1:,:,18] = z['inv'][:-1]
    return z


class InventoryReset(unittest.TestCase):
    def test_published(self):
        public(read(ir.OUT))

    def test_mutations(self):
        cert = read(ir.OUT)
        for which in ('arm','funding','scores','counts','flags'):
            v = deepcopy(cert)
            group = v['cases'][0]
            stat = group['summary']
            if which=='arm':
                group['audit']['plan']['times'][0] += 1
            elif which=='funding':
                group['audit']['p'] *= 2
            elif which=='scores':
                stat['reset'][1]['scores'][0][1][1] += 1
            elif which=='counts':
                stat['negative'][0] = 321
            else:
                stat['local_flags'] = -1
            with self.subTest(which=which),self.assertRaises((AssertionError,ValueError)):
                public(v)

    def test_funding(self):
        z = artificial()
        tape = {k:v.swapaxes(0,1) for k,v in z.items()}
        x = ir.states(tape,P,Q)
        verify_states(z,x)
        for k in (12,13,17,18,19):
            damaged = x.copy()
            damaged[1,2,3,k] += 1.e-5
            with self.subTest(k=k),self.assertRaises(AssertionError):
                verify_states(z,damaged)
        tape['state'][0,24,17] += 1.e-4
        with self.assertRaises(AssertionError):
            ir.states(tape,P,Q)

    def test_joint_flags_and_scores(self):
        z = artificial()
        rng = np.random.default_rng(123)
        d = {k:rng.uniform(.6,1.4,(4,32,10)) for k in FIELDS}
        d['state'] = opening(z)
        d['basis'] = d['forward']-d['spot']
        d['expected_miss'] = d['expectation']-d['planned']
        d['ds'] = d['q']+.99*d['state'][...,18]-d['physical']
        d['q'][0,3,4] = z['q'][DATES[4],3]
        d['peak'] = np.full((4,32,10),1.e-8)
        d['settlement'] = np.full_like(d['peak'],1.e-12)
        d['floor'] = np.ones_like(d['peak'])
        d['peak'][0,0,0] = 1.1e-8
        d['settlement'][1,3,0] = 1.1e-12
        d['floor'][2,1,1] = 0.
        d['floor'][3,3,1] = -.1
        failed = np.zeros_like(d['peak'],dtype=bool)
        failed[[0,1,2,3],[0,3,1,3],[0,0,1,1]] = True
        np.testing.assert_array_equal(ir.ii.flags(d),failed)
        stats = ir.summarize({k:v.swapaxes(0,1) for k,v in z.items()},d,Q)
        check_summary(z,d,failed,stats)
        self.assertEqual((stats['baseline'],stats['local_flags']),(3,4))
        self.assertEqual([r['flagged'] for r in stats['reset']],[3,4])
        self.assertEqual(stats['reset'][0]['flat'],1)

    def test_covariance_denominator(self):
        rng = np.random.default_rng(12)
        old = rng.uniform(.4,1.5,(32,10,3))
        level = rng.uniform(.4,1.5,old.shape)
        x = rng.normal(size=old.shape[:-1])
        new = old*(level/old)**.2
        out = ir.decompose(x,level,old,new)
        near(out,covariance(x,level,old,new))
        near(np.asarray(out)[1],.2*np.asarray(out)[0])
        with self.assertRaises(ValueError):
            ir.decompose(np.ones_like(x),level,old,new)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
