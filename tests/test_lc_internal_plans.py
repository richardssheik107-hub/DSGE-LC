"""Independent date and contribution checks for internal plans. No new solves.

python -B -m tests.test_lc_internal_plans --local ROOT OUT
ROOT is the signed ratio run directory, OUT holds audit.json and windows.csv.
"""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import internal_plans as ip
from scripts.lc_evidence.record import digest, months, read, require, rows


STARTS = {'first':[20,36,60,76,92], 'long':[20+16*k for k in range(14)]}
DIMS = {'first':(16,120), 'long':(32,240)}
CASES = [(s,l,d) for d in DIMS for s in (4,1) for l in ('separate','plus','minus')]
OPTIONS = list(product([.5,0.,1.], ['raw','quoted']))
FIELDS = 'plan miss total changes base error log_total'.split()


def close(a, b, tol=1.e-11):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0.,equal_nan=False)


def tag(r):
    return int(r['s']), r['label'], r['design'], float(r['weight']), r['mode']


def bounds(obs, mode):
    keys = ['raw'] if mode == 'raw' else ['close','settlement']
    ranges = [obs[k]['omit']['plan_change'] for k in keys]
    return [min(x[0] for x in ranges),max(x[1] for x in ranges)]


def public():
    require(ip.OUT.is_file() and ip.rj.OUT.is_file(), 'Both published certificates are required')
    v = ip.validate(read(ip.OUT))
    base = read(ip.rj.OUT)['cases']
    obs = ip.pl.validate(read(ip.pl.OUT))['results']['primary']
    require(v['plan']['windows']==STARTS and v['plan']['length']==10 and
            v['plan']['metrics']==FIELDS and set(v['local_sha256'])=={'windows.csv'}, 'Design')
    require([(r['s'],r['label'],r['design']) for r in base]==CASES and
            all(r['rule']=='ratio' for r in base), 'Paired rule design')
    expected = [case+op for case in CASES for op in OPTIONS]
    require([tag(u) for u in v['reports']]==expected, 'Policies, stock weights and modes')
    total = 0
    for j,u in enumerate(v['reports']):
        a = u['stats']
        d = u['design']
        n = len(STARTS[d])*DIMS[d][0]
        require(n==a['n'] and a['bounds']==bounds(obs,u['mode']) and a['bounds'][1]<0., 'Window count and range')
        total += n
        require(0 <= a['bad'] <= min(n,base[j//6]['failures']) and
                a['bad']==v['reports'][6*(j//6)]['stats']['bad'] and
                a['inside']<=a['negative_change'] and a['inside']-a['inside_with_bad']<=n-a['bad'] and
                a['negative_change']+a['negative_miss']-a['negative_both']<=n, 'Set counts')
        lo,hi,mid,mean = [np.asarray(a[k]) for k in ('min','max','median','mean')]
        require(lo.shape==hi.shape==mid.shape==mean.shape==(7,) and
                np.all(lo<=mid) and np.all(mid<=hi) and np.all(lo<=mean+1.e-13) and
                np.all(mean<=hi+1.e-13) and np.all(lo[[2,6]]>=-1.-1.e-12) and
                np.all(hi[[2,6]]<=1.+1.e-12), 'Seven scores')
        close([sum(mean[:2]),sum(mean[3:6])], mean[[2,6]])
    require(total==19008, 'Expected every path and window in all six views')
    return v


def empirical(root):
    # Use the registered ten outcomes; no CPI and no early survey observations.
    source = read(ip.pl.OUT)
    sha = source['local_sha256']['terms.csv']
    files = sorted(f for f in root.parent.glob('预告水平*/terms.csv') if digest(f)==sha)
    require(files, 'Signed plan-level terms missing')
    data = rows(files[0],sha)[-10:]
    require([u['month'] for u in data]==months('2025-09','2026-06'), 'Survey months')
    def column(k):
        return np.array([float(r[k]) for r in data])
    x = column('x')
    y = np.log1p(column('y'))
    f = column('plan_to_plan')
    close(y,f+column('remove_last_miss')+column('current_miss'))
    obs = source['results']['primary']
    for quote in ('raw','close','settlement'):
        design = np.ones((10,1))
        if quote!='raw':
            design = np.column_stack([design,column('nominal'),column(quote+'_basis')])
        scores = []
        for j in range(10):
            keep = np.arange(10)!=j
            a = design[keep]
            m = np.column_stack([x,y,f])[keep]
            xx, yy, ff = (m-a@np.linalg.pinv(a)@m).T
            scores.append(xx@ff/np.sqrt((xx@xx)*(yy@yy)))
        close([min(scores),max(scores)],obs[quote]['omit']['plan_change'])
    return obs


def independent(z, d, weight, mode):
    # Order by path first, so no positional assumption about the output CSV.
    ids = list(product(range(len(z['q'])),STARTS[d]))
    p = np.array([i for i,t in ids])[:,None]
    t = np.array([t for i,t in ids])[:,None]+np.arange(2,12)
    # A_t is the decision at t-1 carried into the target month's state slot 17.
    A = z['state'][p,t,17]
    old_A = z['state'][p,t-1,17]
    close(A,z['planned'][p,t-1],1.e-13)
    close(old_A,z['planned'][p,t-2],1.e-13)
    q = z['q'][p,t]
    old_q = z['q'][p,t-1]
    stock = z['inv']+weight*(z['client']+z['earmarked'])
    x = (stock[p,t-1]-stock[p,t-2])/stock[p,t-2]
    y = (q-old_q)/old_q
    f = (A-old_q)/old_q
    e = (q-A)/old_q
    a = np.log(A)-np.log(old_A)
    b = np.log(old_A)-np.log(old_q)
    h = np.log(q)-np.log(A)
    g = np.log(q)-np.log(old_q)
    M = np.stack([x,f,e,y,a,b,h,g],axis=-1)
    if mode == 'quoted':
        dp = np.log(z['spot'][p,t-1])-np.log(z['spot'][p,t-2])
        basis = np.log(z['forward'][p,t-1])-np.log(z['spot'][p,t-1])
        design = np.stack([np.ones_like(dp),dp,basis],axis=-1)
        require((np.linalg.matrix_rank(design)==3).all(), 'Quote rank')
        M -= design@(np.linalg.pinv(design)@M)
    else:
        M -= M.mean(1,keepdims=True)
    cov = (M.transpose(0,2,1)@M)/9.
    out = np.column_stack([cov[:,0,j]/np.sqrt(cov[:,0,0]*cov[:,k,k])
                           for j,k in enumerate([3,3,3,7,7,7,7],start=1)])
    close(out[:,0]+out[:,1],out[:,2])
    close(out[:,3:6].sum(1),out[:,6])
    flags = np.array([not z['passed'][i,k:k+12].all() for i,k in ids])
    return ids,out,flags


def aggregates(matrix, flags, interval):
    left, right = interval
    change, miss = matrix[:,3], matrix[:,1]
    inside = (change>=left)&(change<=right)
    return dict(n=len(matrix), bad=flags.sum(), min=matrix.min(0), max=matrix.max(0),
                mean=matrix.mean(0), median=np.median(matrix,0), negative_change=(change<0).sum(),
                negative_miss=(miss<0).sum(), negative_both=((change<0)&(miss<0)).sum(),
                inside=inside.sum(), inside_with_bad=flags[inside].sum(), bounds=interval)


def load_archive(root, case):
    s,l,d = case['s'],case['label'],case['design']
    folder = root/'ratio_paths'/f's{s}_{l}'/d
    meta = read(folder/'audit.json')
    require(case['archive']==digest(folder/'audit.json') and case['rule']=='ratio' and
            all(meta['meta'][k]==case[k] for k in ['s','label','design','policy','correction']),
            'Archive and policy identity')
    n,T = DIMS[d]
    require(len(meta['blocks'])*12==T and case['paths']==n and case['points']==n*T, 'Complete horizon')
    keys = 'q planned spot forward inv physical client earmarked state passed'.split()
    chunks = {k:[] for k in keys}
    for j,block in enumerate(meta['blocks']):
        file = folder/f't{12*j}.npz'
        require(block['time']==12*j and block['sha']==digest(file), 'Block digest and order')
        with np.load(file,allow_pickle=False) as b:
            peak = abs(b['raw']).max(2)
            ok = (peak<=1.e-8) & (b['floor']>0.) & (b['settlement']<=1.e-12)
            require(ok.shape==(12,n) and np.array_equal(ok,b['passed']) and
                    int((~ok).sum())==block['failures'], 'Unfiltered raw flags')
            for k in keys:
                chunks[k].append(b[k])
    z = {k:np.concatenate(batch,axis=0).swapaxes(0,1) for k,batch in chunks.items()}
    require((~z['passed']).sum()==case['failures'] and z['passed'].all(1).sum()==case['complete'],
            'Full-path counts')
    close(z['inv']+z['client']+z['earmarked'],z['physical'],1.e-13)
    close(z['state'][:,1:,4],z['q'][:,:-1],1.e-13)
    close(z['state'][:,1:,17],z['planned'][:,:-1],1.e-13)
    return z


def check_case(z,d,obs):
    batches = list(ip.sample(z,d))
    require([(w,m) for w,m,_,_ in batches]==OPTIONS, 'Weight and control sequence')
    for w,m,values,flags in batches:
        ids,a,b = independent(z,d,w,m)
        lookup = {(i,start):j for j,(start,i) in enumerate(product(STARTS[d],range(len(z['q']))))}
        perm = [lookup[key] for key in ids]
        close(values[perm],a)
        np.testing.assert_array_equal(flags[perm],b)
        stats = ip.summary(values,flags,m,obs)
        for k,u in aggregates(a,b,bounds(obs,m)).items():
            close(stats[k],u)


class InternalPlans(unittest.TestCase):
    def test_public(self):
        public()

    def test_flagged_values_at_inclusive_bounds(self):
        obs = read(ip.pl.OUT)['results']['primary']
        for mode in ('raw','quoted'):
            limits = bounds(obs,mode)
            matrix = np.zeros((5,7))
            matrix[:,3] = [*limits,1.,-1.,0.]
            matrix[:,1] = [-.1,.1,-.3,.1,0.]
            flags = np.array([True,False,True,False,False])
            actual = ip.summary(matrix,flags,mode,obs)
            self.assertEqual((actual['inside'],actual['inside_with_bad'],actual['negative_both']),(2,1,1))
            for k,value in aggregates(matrix,flags,limits).items():
                close(actual[k],value)

    def test_lag_and_both_initial_levels(self):
        obs = read(ip.pl.OUT)['results']['primary']
        rng = np.random.default_rng(20261225)
        for d,(_,T) in DIMS.items():
            z = {k:rng.uniform(.5,2.,size=(2,T)) for k in
                 ['q','planned','inv','client','earmarked','spot','forward']}
            z['physical'] = z['inv']+z['client']+z['earmarked']
            z['state'] = np.zeros((2,T,27))
            z['state'][:,1:,17] = z['planned'][:,:-1]
            z['passed'] = np.ones((2,T),dtype=bool)
            start = STARTS[d][-1]
            z['passed'][0,[19,20,21,32]] = False
            z['passed'][1,start+11] = False
            check_case(z,d,obs)
            baseline = list(ip.sample(z,d))
            self.assertTrue(all(bad.sum()==2 for _,_,_,bad in baseline))
            # The final observation uses current output but no current plan or current quote.
            for k in ('spot','forward','planned','inv','physical'):
                z[k][:,start+11] *= 3.
            for original,updated in zip(baseline,ip.sample(z,d),strict=True):
                close(original[2],updated[2])
            z['state'][0,21,17] += .05
            self.assertRaises(AssertionError,list,ip.sample(z,d))


def local(root, out):
    v = public()
    require(read(out/'audit.json')==v, 'Public and local report')
    table = rows(out/'windows.csv',v['local_sha256']['windows.csv'])
    ledger = {(*tag(r),int(r['path']),int(r['start'])):r for r in table}
    require(len(ledger)==len(table)==19008, 'Missing or repeated window')
    obs = empirical(root)
    summaries = {tag(r):r['stats'] for r in v['reports']}
    for case in read(ip.rj.OUT)['cases']:
        z = load_archive(root,case)
        d = case['design']
        for w,mode in OPTIONS:
            idx = (case['s'],case['label'],d,w,mode)
            ids,matrix,flags = independent(z,d,w,mode)
            batch = [ledger.pop(idx+pair) for pair in ids]
            require([u['flagged'] for u in batch]==[str(bool(f)) for f in flags], 'Every flagged window')
            close([[float(u[k]) for k in FIELDS] for u in batch],matrix)
            stats = aggregates(matrix,flags,bounds(obs,mode))
            require(set(stats)==set(summaries[idx]), 'Reported fields')
            for k,value in stats.items():
                close(summaries[idx][k],value)
    require(not ledger,'Extra support')
    print('12 path archives, 72 summaries and 19,008 unfiltered rows')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
