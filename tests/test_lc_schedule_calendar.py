"""Independent audit of paired schedule windows and displayed inventory ages.

Run as python -B -m tests.test_lc_schedule_calendar --local ROOT OUT.
Read only signed monthly tables and stored path arrays; never evaluate the policy.
"""
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import schedule_calendar as sc
from scripts.lc_evidence import available_stocks as av, ratio_joint as rj
from scripts.lc_evidence.record import digest, read, require, rows
from tests.test_lc_available_stocks import TAGS, calendar


STARTS = dict(first=(20,42,64,86),long=tuple(range(20,197,22)))
TAPES = dict(first=(16,120,202612250001),long=(32,240,202612250002))
CASES = [(s,l,d) for d in STARTS for s in (4,1) for l in ('separate','plus','minus')]
WEIGHTS = (.5,0.,1.)
CLOCKS = ('prior','stamp')


def near(a,b,tol=2.e-11):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0.,equal_nan=False)


def ages():
    ledger = calendar()
    observed = {c:[ledger[t,c]['age'] for t in TAGS] for c in CLOCKS}
    require(observed['prior']==[1]*24 and observed['stamp']==
            [2]*6+[1,1,2,1]+[2]*10+[3,2,2,2],'Full article clock')
    return observed


def inputs(root,case):
    """Rebuild the raw 12-month blocks in calendar order. Each row is a time, not a path."""
    s,l,d = case['s'],case['label'],case['design']
    folder = root/'ratio_paths'/f's{s}_{l}'/d
    report = read(folder/'audit.json')
    n,T,seed = TAPES[d]
    folder2 = root/'ratio'/f's{s}_{l}'
    require(case['metadata']==digest(folder2/'metadata.json',True) and
            case['correction']==digest(folder2/'rule.npz') and
            case['ratio']==read(folder2/'metadata.json')['ratio'],'R6 correction identity')
    require(digest(folder/'audit.json')==case['archive'] and case['rule']=='ratio' and
            case['paths']==n and case['points']==n*T and len(report['blocks'])==T//12 and
            all(report['meta'][k]==case[k] for k in ('s','label','design','policy','correction')),
            'Archive provenance')
    fields = 'q planned expected_miss state inv physical client earmarked passed sign'.split()
    blocks = {k:[] for k in fields}
    last = None
    for j,record in enumerate(report['blocks']):
        path = folder/f't{12*j}.npz'
        require(record['time']==12*j and digest(path)==record['sha'],'Monthly block')
        with np.load(path,allow_pickle=False) as part:
            peak = abs(part['raw']).max(axis=2)
            ok = (peak<=1.e-8)&(part['floor']>0)&(part['settlement']<=1.e-12)
            require(peak.shape==(12,n) and np.array_equal(ok,part['passed']) and
                    (~ok).sum()==record['failures'],'Reconstructed failure flags')
            if last is not None:
                np.testing.assert_array_equal(last,part['state'][0])
            last = part['last']
            for k in fields:
                blocks[k].append(part[k])
    z = {k:np.vstack(v) for k,v in blocks.items()}
    require((~z['passed']).sum()==case['failures'] and z['passed'].all(0).sum()==case['complete'],
            'Unfiltered paths')
    draw = np.random.default_rng(seed).integers(16,size=(n,T-1))
    np.testing.assert_array_equal(z['sign'][0],np.arange(n)%16)
    np.testing.assert_array_equal(z['sign'][1:],draw.T)
    near(z['physical'],z['inv']+z['client']+z['earmarked'],1.e-13)
    near(z['state'][1:,:,17],z['planned'][:-1],1.e-13)
    near(z['state'][1:,:,4],z['q'][:-1],1.e-13)
    return z


def contributions(x,g,a,e):
    """Covariance with the ordinary stock change, scaled by SDs of stock and log output."""
    def centered(y):
        return y-y.mean(axis=-1,keepdims=True)
    x,g,a,e = map(centered,(x,g,a,e))
    s = np.sqrt((x*x).sum(-1)*(g*g).sum(-1))
    require((s>1.e-16).all(),'Nonconstant stocks and production')
    return np.column_stack([(x*y).sum(-1)/s for y in (a,e)])


def empirical(root):
    ref = read(av.OUT)
    csv = rows(root.parent/'库存可见A/release_pairs.csv',ref['local_sha256']['release_pairs.csv'])
    actual = {(r['clock'],r['month']):r for r in csv}
    require(len(actual)==len(csv)==96,'Complete observed calendar')
    expected = {}
    for clock,delay in ages().items():
        panel = [actual[clock,t] for t in TAGS]
        require([int(r['age']) for r in panel]==delay,'Article date order')
        for name,group in [('early',panel[:14]),('primary',panel[14:])]:
            x,y,a,e = [np.array([[float(r[k]) for r in group]])
                       for k in ('x','y','plan_to_plan','current_miss')]
            row = contributions(x,np.log1p(y),a,e)[0]
            survey = ref['windows'][name][clock]['scores']['raw']['full']
            near(row,[survey['plan_change'],survey['execution']])
            expected[name,clock] = row
    return expected



VERSIONS = ('planned','expectation')
FIELDS = 'prior_early prior_late prior_error_early prior_error_late stamp_early stamp_late stamp_error_early stamp_error_late'.split()


def independent(z,design,weight,version,delays):
    """Use the plan carried in state 17, then add the archived conditional mean deviation."""
    pairs = list(product(range(z['q'].shape[1]),STARTS[design]))
    ids = np.array(pairs,dtype=int)
    i,t0 = ids[:,0,None],ids[:,1,None]
    t = t0+np.arange(2,26)
    amount = z['state'][t,i,17].copy()
    earlier = z['state'][t-1,i,17].copy()
    if version=='expectation':
        amount += z['expected_miss'][t-1,i]
        earlier += z['expected_miss'][t-2,i]
    output = z['q'][t,i]
    lagged = z['state'][t,i,4]
    stock = z['inv']+weight*(z['client']+z['earmarked'])
    require(min(np.min(y) for y in (amount,earlier,output,lagged,stock))>0.,'Positive calendar levels')
    g = np.log(output)-np.log(lagged)
    a = np.log(amount)-np.log(earlier)
    e = np.log(output)-np.log(amount)
    # The stamped first pair reads a level from one month before the normal 26-level window.
    failed = ~z['passed'][t0+np.arange(-1,26),i].all(axis=1)
    columns = []
    for clock in CLOCKS:
        end = t-np.array(delays[clock])
        b,c = stock[end-1,i],stock[end,i]
        x = (c-b)/b
        scores = [contributions(x[:,s],g[:,s],a[:,s],e[:,s]) for s in (slice(14),slice(14,24))]
        columns.extend((scores[0][:,0],scores[1][:,0],scores[0][:,1],scores[1][:,1]))
    return pairs,np.column_stack(columns),failed


def summary(x,failed,obs):
    """Intersect row indices, so the two clocks must agree on the very same path and start."""
    bad = set(np.flatnonzero(failed))
    result = dict(n=len(x),flagged=len(bad))
    def count(events):
        return dict(counts=[len(u) for u in events],bad=[len(u&bad) for u in events])
    groups,changes = [],[]
    for j,c in enumerate(CLOCKS):
        panel = x[:,4*j:4*j+4]
        a,b,e,f = panel.T
        swap = set(np.flatnonzero((a>0)&(b<0)))
        drop = set(np.flatnonzero(b-a<=obs[c]['drop']))
        miss = set(np.flatnonzero((e<0)&(f<0)))
        events = [swap,drop,swap&drop,miss,swap&drop&miss]
        changes.append(b-a)
        groups.append(events)
        result[c] = dict(**count(events),mean=panel.mean(0),mean_change=b.mean()-a.mean())
    result['both'] = count([i&j for i,j in zip(*groups,strict=True)])
    prior,stamp = changes
    result['clock_effect'] = stamp.mean()-prior.mean()
    result['smaller_abs'] = np.count_nonzero(abs(stamp)<abs(prior))
    return result


def compare(actual,want):
    require(set(actual)==set(want),'All summary fields')
    for key,value in want.items():
        if isinstance(value,dict):
            compare(actual[key],value)
        else:
            near(actual[key],value)


def tag(r):
    return int(r['s']),r['label'],r['design'],float(r['weight']),r['version']


def public(v):
    sc.validate(v)
    p = v['plan']
    require(p['columns']==FIELDS and p['starts']=={k:list(t) for k,t in STARTS.items()} and
            p['versions']==list(VERSIONS) and p['weights']==list(WEIGHTS) and
            set(v['local_sha256'])=={'windows.csv'},'Plan and ledger')
    for c,values in ages().items():
        obs = v['observed'][c]
        require(obs['ages']==values and obs['early']>0>obs['late'],'Observed dates and signs')
        near(obs['drop'],obs['late']-obs['early'])
    expected = [case+(w,name) for case in CASES for w in WEIGHTS for name in VERSIONS]
    require([tag(r) for r in v['reports']]==expected,'All paired reports')
    flags = {}
    total = 0
    for record in v['reports']:
        case = tag(record)[:3]
        d = case[-1]
        r = record['stats']
        n = TAPES[d][0]*len(STARTS[d])
        total += n
        require(n==r['n'] and r['flagged']==flags.setdefault(case,r['flagged']),'Matched failure mask')
        for c in CLOCKS:
            early,late,_,_ = r[c]['mean']
            near(late-early,r[c]['mean_change'])
        near(r['stamp']['mean_change']-r['prior']['mean_change'],r['clock_effect'])
        for c in (*CLOCKS,'both'):
            counts,bad = np.array(r[c]['counts']),np.array(r[c]['bad'])
            for sub,limit in [(bad,r['flagged']),(counts-bad,n-r['flagged'])]:
                a,b,h,k,m = sub
                require(0<=a<=limit and 0<=b<=limit and 0<=k<=limit and
                        max(0,a+b-limit)<=h<=min(a,b) and max(0,h+k-limit)<=m<=min(h,k),
                        'Within-clock event intersections')
        for field,limit in [('counts',n),('bad',r['flagged'])]:
            a,b,t = [np.array(r[c][field]) for c in (*CLOCKS,'both')]
            require(np.all(t>=a+b-limit) and np.all(t<=np.minimum(a,b)),'Same path intersection')
    require(total==12672,'All schedules including flagged rows')
    return v



class ScheduleCalendar(unittest.TestCase):

    def test_public(self):
        public(read(sc.OUT))

    def test_corrupt(self):
        certificate = read(sc.OUT)
        for key in ('ages','pairing','effect','mean','counts'):
            v = deepcopy(certificate)
            r = v['reports'][0]['stats']
            if key=='ages':
                v['observed']['stamp']['ages'][0] = 1
            elif key=='pairing':
                v['reports'][1]['version'] = v['reports'][0]['version']
            elif key=='effect':
                r['clock_effect'] -= .5
            elif key=='mean':
                r['stamp']['mean'][1] -= .5
            else:
                r['both']['counts'][0] = r['prior']['counts'][0]+1
            with self.subTest(key=key),self.assertRaises((ValueError,AssertionError)):
                public(v)

    def test_boundaries(self):
        obs = {c:dict(drop=-.5) for c in CLOCKS}
        A,B,C = [.25,-.25,-.1,-.1],[0.,-.5,-.1,-.1],[.25,-.125,0.,-.1]
        x = np.array([A+A,B+A,C+B,A+C])
        flag = np.array([1,0,0,1],bool)
        result = sc.report(x,flag,obs)
        compare(result,summary(x,flag,obs))
        self.assertEqual(result['both']['counts'],[2,2,1,2,1])
        self.assertEqual(result['both']['bad'],[2,1,1,1,1])

    def test_synthetic_timing(self):
        rng = np.random.default_rng(20261225)
        z = {k:rng.uniform(.5,2.,(120,3)) for k in ('q','planned','inv','client','earmarked')}
        z['expected_miss'] = rng.uniform(-.1,.1,(120,3))
        z['physical'] = z['inv']+z['client']+z['earmarked']
        z['state'] = np.zeros((120,3,27))
        z['state'][1:,:,4] = z['q'][:-1]
        z['state'][1:,:,17] = z['planned'][:-1]
        z['passed'] = np.ones((120,3),bool)
        z['passed'][19,0] = False
        z['passed'][18,1] = False
        z['passed'][111,2] = False
        designs = ages()
        obs = {k:dict(ages=v) for k,v in designs.items()}
        series = {k:v.swapaxes(0,1) for k,v in z.items()}
        batches = list(sc.sample(series,'first',obs))
        self.assertEqual([(b[0],b[1]) for b in batches],list(product(WEIGHTS,VERSIONS)))
        for w,name,values,flags,times,paths in batches:
            keys,x,bad = independent(z,'first',w,name,designs)
            idx = dict(zip(zip(paths,times,strict=True),range(len(times)),strict=True))
            order = [idx[k] for k in keys]
            self.assertEqual(set(k for k,f in zip(keys,bad,strict=True) if f),{(0,20),(2,86)})
            near(values[order],x)
            np.testing.assert_array_equal(flags[order],bad)
        series['state'][0,22,17] += .01
        with self.assertRaises(AssertionError):
            list(sc.sample(series,'first',obs))


def local(root,out):
    info = public(read(sc.OUT))
    require(info==read(out/'audit.json'),'Same signed report')
    empirical_values = empirical(root)
    delays = ages()
    for c in CLOCKS:
        early,late = [empirical_values[g,c][0] for g in ('early','primary')]
        near([info['observed'][c][k] for k in ('early','late','drop')],[early,late,late-early])
    table = rows(out/'windows.csv',info['local_sha256']['windows.csv'])
    ledger = {tag(r)+(int(r['path']),int(r['start'])):r for r in table}
    require(len(ledger)==len(table)==12672,'Missing or repeated rows')
    reports = {tag(r):r['stats'] for r in info['reports']}
    sources = read(rj.OUT)['cases']
    require([(a['s'],a['label'],a['design']) for a in sources]==CASES,'Frozen cases')
    for key,case in zip(CASES,sources,strict=True):
        z = inputs(root,case)
        for w,version in product(WEIGHTS,VERSIONS):
            idx = key+(w,version)
            keys,x,failed = independent(z,case['design'],w,version,delays)
            batch = [ledger.pop(idx+k) for k in keys]
            near([[float(row[k]) for k in FIELDS] for row in batch],x)
            require([r['flagged'] for r in batch]==[str(bool(f)) for f in failed],'Every flagged row')
            compare(reports[idx],summary(x,failed,info['observed']))
    require(not ledger,'Unexpected rows remaining')
    print('Checked both clocks, 12 raw archives, 72 paired summaries and 12,672 windows.')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
