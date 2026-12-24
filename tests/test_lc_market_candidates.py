"""Independent archive and paired-moment checks for the six market candidates.

python -B -m tests.test_lc_market_candidates --local ROOT OUT
No training, downloading, or re-evaluation of the policy.
"""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import market_candidates as mc
from scripts.lc_evidence.record import digest, read, require, rows


SPEC = {'first':(16,120,202612250001), 'long':(32,240,202612250002)}
STARTS = {'first':[20,42,64,86], 'long':[20,42,64,86,108,130,152,174,196]}
CASES = [(s,l,d) for d in SPEC for s in (4,1) for l in ('separate','plus','minus')]
WEIGHTS = [.5,0.,1.]
EARLY = 'pq pi partial_ib_pq lag_qi qi ib pb sd_p sd_q sd_i sd_b'.split()
POST = 'pq pi pb qi qb ib lag_qi'.split()
COLUMNS = EARLY+['post_'+k for k in POST]+['score','variance','flag','post_flag']


def near(x,y,atol=2.e-10):
    np.testing.assert_allclose(x,y,atol=atol,rtol=0.,equal_nan=False)


def key(row):
    return int(row['s']),row['label'],row['design'],float(row['weight'])


def public():
    require(mc.OUT.is_file() and mc.rj.OUT.is_file(),'Both final market and ratio-policy reports required')
    v = mc.validate(read(mc.OUT))
    archives = mc.rj.validate(read(mc.rj.OUT))['cases']
    p = v['plan']
    require(p['weights']==WEIGHTS and p['baseline']==.5 and p['starts']==STARTS and
            p['early']==EARLY and p['follow']==POST and set(v['local_sha256'])=={'windows.csv'},'Design')
    require([(r['s'],r['label'],r['design']) for r in archives]==CASES and
            all(r['rule']=='ratio' for r in archives),'Frozen R6 rules')
    require([key(r) for r in v['reports']]==[c+(w,) for c in CASES for w in WEIGHTS], 'All mappings')
    total = 0
    for j,r in enumerate(v['reports']):
        s,l,d,w = key(r)
        a = r['stats']
        n = SPEC[d][0]*len(STARTS[d])
        total += n
        require(a['n']==n and len(a['inside'])==len(a['delta_positive'])==len(a['delta_mean'])==11
                and len(a['follow_sign'])==len(a['follow_median'])==7 and len(a['bad'])==2
                and max(a['bad'])<=archives[j//3]['failures'] and a['joint_bad']<=a['bad'][0] and
                a['joint']-a['joint_bad']<=n-a['bad'][0], 'Window counts and flags')
        counts = [*a['inside'],*a['delta_positive'],*a['follow_sign'],*a['bad'],a['below']]
        require(min(counts)>=0 and max(counts)<=n and a['bad']==v['reports'][3*(j//3)]['stats']['bad'] and
                a['joint']<=a['other_three']<=a['price_pair']<=min(a['inside'][:2]) and
                a['other_three']<=a['inside'][3] and a['stock_pair']<=min(a['inside'][2:4]) and
                0<=a['dispersion']<=min(a['inside'][7:]), 'Set relations')
        if l=='separate':
            require(not any(a['delta_positive']) and not any(a['delta_mean']), 'Self-pairing')
        lo,mid,hi = (np.asarray(a[k]) for k in ('low','median','high'))
        require(lo.shape==mid.shape==hi.shape==(11,) and (lo<=mid).all() and (mid<=hi).all() and
                min(lo[:7])>=-1.-1.e-12 and max(hi[:7])<=1.+1.e-12 and min(lo[7:])>0. and
                np.isfinite(a['ratio']) and max(abs(np.asarray(a['follow_median'])))<=1.+1.e-12,
                'Correlations and dispersions')
    require(total==6336,'All price, quantity, survey and post windows')
    return v


def targets():
    market = read(mc.rm.OUT)['market']['relaxed']
    recent = read(mc.recent.OUT)['summary']['followup']
    contrast = read(mc.sc.OUT)
    require(market['n']==644 and contrast['plan']['coefficients']==[0,0,-6,4,6,0,0,0,2,1,0,0,0],
            'Observed envelope and contrast')
    return market,contrast['scores']['envelope'][1],recent


def covariance(x):
    centered = x-x.mean(axis=1,keepdims=True)
    return centered.swapaxes(1,2)@centered/(x.shape[1]-1)


def correlation(c):
    sd = np.sqrt(np.diagonal(c,axis1=1,axis2=2))
    return c/sd[:,:,None]/sd[:,None,:]


def moments(levels):
    # Columns are spot, output, inventory and futures. The two blocks only share level 21.
    def panel(x):
        assert x.shape[2]==4
        changes = np.log(x[:,1:,:3]/x[:,:-1,:3])
        basis = np.log(x[:,1:,3])-np.log(x[:,1:,0])
        m = np.concatenate([changes,basis[:,:,None]],axis=2)
        lag = np.stack([changes[:,:-1,2],changes[:,1:,1]],axis=2)
        return covariance(m),covariance(lag)
    require(levels.shape[1:]==(26,4) and np.all(levels>0.), 'Window levels')
    c, lag = panel(levels[:,:22])
    late, late_lag = panel(levels[:,21:])
    r, f = correlation(c), correlation(late)
    # Schur complement removes p, q from the pooled within-window i, b covariance.
    residual = c[:,2:,2:]-c[:,2:,:2]@np.linalg.solve(c[:,:2,:2],c[:,:2,2:])
    early = np.column_stack([r[:,0,1],r[:,0,2],correlation(residual)[:,0,1],correlation(lag)[:,0,1],
                             r[:,1,2],r[:,2,3],r[:,0,3],np.sqrt(np.diagonal(c,axis1=1,axis2=2))])
    post = np.column_stack([f[:,0,1],f[:,0,2],f[:,0,3],f[:,1,2],f[:,1,3],f[:,2,3],
                            correlation(late_lag)[:,0,1]])
    # Lag covariance has 20 pairs and divisor 19. All contemporaneous terms have divisor 20.
    numerator = -6*c[:,0,1]+4*c[:,3,3]+6*c[:,0,3]+2*c[:,2,3]+lag[:,0,1]
    return np.column_stack([early,post,numerator/c[:,0,0],c[:,0,0]])


def independent(z,d,w):
    # Intentionally path-major; compare actual rows on explicit (path,start) keys.
    ids = list(product(range(len(z['q'])),STARTS[d]))
    i = np.array([j for j,t in ids])[:,None]
    t = np.array([t for j,t in ids])[:,None]+np.arange(26)
    inventory = z['inv']+w*(z['client']+z['earmarked'])
    levels = np.stack([x[i,t] for x in (z['spot'],z['q'],inventory,z['forward'])],axis=2)
    flagged = ~z['passed'][i,t]
    return ids,np.column_stack([moments(levels),flagged[:,:22].any(1),flagged[:,21:].any(1)])


def aggregate(x,observed,limit,new):
    a,b = x[:,:11],x[:,11:18]
    inside = (a>=observed['low']) & (a<=observed['high'])
    valid = np.flatnonzero(inside[:,:4].all(1))
    return dict(n=len(x),low=a.min(0),median=np.median(a,0),high=a.max(0),inside=inside.sum(0),
                joint=len(valid),joint_bad=x[valid,20].sum(),bad=x[:,20:22].sum(0),
                dispersion=inside[:,7:].all(1).sum(),other_three=inside[:,[0,1,3]].all(1).sum(),
                stock_pair=(inside[:,2]&inside[:,3]).sum(),price_pair=(inside[:,0]&inside[:,1]).sum(),
                below=(x[:,18]<=limit).sum(),ratio=x[:,18]@x[:,19]/x[:,19].sum(),
                follow_median=np.median(b,axis=0),follow_sign=(np.sign(b)==np.sign(new['primary'])).sum(0))


def archive(root,case):
    s,l,d = case['s'],case['label'],case['design']
    folder = root/'ratio_paths'/f's{s}_{l}'/d
    file = folder/'audit.json'
    run = read(file)
    n,T,seed = SPEC[d]
    require(case['rule']=='ratio' and case['archive']==digest(file) and len(run['blocks'])*12==T and
            all(run['meta'][k]==case[k] for k in ('s','label','design','policy','correction')),
            'Same frozen rule and history')
    chunks = {k:[] for k in 'q spot forward inv physical earmarked client passed sign'.split()}
    for j,block in enumerate(run['blocks']):
        part = folder/f't{12*j}.npz'
        require(block['time']==12*j and digest(part)==block['sha'],'Block identity')
        with np.load(part,allow_pickle=False) as b:
            peak = abs(b['raw']).max(2)
            passed = (peak<=1.e-8)&(b['floor']>0.)&(b['settlement']<=1.e-12)
            require(passed.shape==(12,n) and np.array_equal(passed,b['passed']) and
                    (~passed).sum()==block['failures'],'Failed states retained')
            for k in chunks:
                chunks[k].append(b[k])
    z = {k:np.concatenate(v).T for k,v in chunks.items()}
    tape = np.column_stack([np.arange(n)%16,np.random.default_rng(seed).integers(16,size=(n,T-1))])
    np.testing.assert_array_equal(z['sign'],tape)
    require((~z['passed']).sum()==case['failures'] and z['passed'].all(1).sum()==case['complete'],
            'Failed paths retained')
    near(z['inv']+z['client']+z['earmarked'],z['physical'],1.e-13)
    return z


def check_one(z,d,w):
    ids,expected = independent(z,d,w)
    order = sorted(range(len(ids)), key=lambda j:ids[j][::-1])
    actual = mc.windows(z,d,w)
    near(actual,expected[order])
    args = targets()
    stats = mc.summarize(actual,*args)
    for k,a in aggregate(expected,*args).items():
        near(a,stats[k])


class MarketCandidates(unittest.TestCase):
    def test_public(self):
        public()

    def test_boundary_and_overlap(self):
        rng = np.random.default_rng(202612252604)
        z = {k:rng.uniform(.5,1.5,(3,240)) for k in ['spot','q','inv','client','earmarked','forward']}
        z['physical'] = z['inv']+z['client']+z['earmarked']
        z['passed'] = np.ones((3,240),dtype=bool)
        z['passed'][0,41] = False  # shared level 21
        z['passed'][1,42] = False  # first new change; next window's initial level
        z['passed'][2,46] = False  # only next window
        for d,w in product(SPEC,WEIGHTS):
            check_one(z,d,w)
        reference = mc.windows(z,'first',.5)
        near(reference[:6,-2:],[[1,1],[0,1],[0,0],[0,0],[1,0],[1,0]])
        # A change wholly in the second block cannot alter early scores or the five-term statistic.
        z['q'][0,42] *= 1.5
        altered = mc.windows(z,'first',.5)
        near(reference[0,:11],altered[0,:11])
        near(reference[0,18:],altered[0,18:])
        self.assertGreater(np.max(abs(reference[0,11:18]-altered[0,11:18])),1.e-5)

    def test_flagged_observations_not_excluded(self):
        x = np.zeros((3,22))
        x[:,18:22] = [[3.,.5,1,0],[-1.,.25,0,1],[1.,.25,1,1]]
        result = mc.summarize(x,dict(low=[0.]*11,high=[0.]*11),1.,dict(primary=[0.]*7))
        self.assertEqual((result['joint'],result['joint_bad'],result['below']),(3,2,2))
        self.assertEqual(result['bad'],[2,2])
        self.assertEqual(result['ratio'],1.5)


def local(root,out):
    v = public()
    require(v==read(out/'audit.json'),'Public report differs')
    entries = rows(out/'windows.csv',v['local_sha256']['windows.csv'])
    ledger = {(*key(u),int(u['path']),int(u['start'])):u for u in entries}
    require(len(ledger)==len(entries)==6336,'Unique keyed windows')
    stats = {key(r):r['stats'] for r in v['reports']}
    args = targets()
    paired = {}
    for case in read(mc.rj.OUT)['cases']:
        s,l,d = case['s'],case['label'],case['design']
        z = archive(root,case)
        for w in WEIGHTS:
            ids,x = independent(z,d,w)
            tag = s,l,d,w
            batch = [ledger.pop(tag+idx) for idx in ids]
            near([[float(r[k]) for k in COLUMNS] for r in batch],x)
            if l=='separate':
                paired[s,d,w] = dict(zip(ids,x[:,:11],strict=True))
            delta = x[:,:11]-np.stack([paired[s,d,w][idx] for idx in ids])
            result = aggregate(x,*args)
            result.update(delta_mean=delta.mean(0),delta_positive=(delta>0).sum(0))
            require(set(result)==set(stats[tag]),'Every aggregate')
            for name,value in result.items():
                near(stats[tag][name],value)
    require(not ledger,'Extra windows')
    print('12 paired histories, 36 summaries, 6336 windows with distinct 21- and 4-change blocks')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
