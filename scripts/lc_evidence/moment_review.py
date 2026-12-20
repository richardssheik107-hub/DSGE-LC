"""Independent re-evaluation of dual bounds and two pre-identified finite-sample maxima."""
import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np

from .record import (VERIFY, ROOT, read, require, digest, close, private_directory, rows,
                     check_hashes, finish, fingerprints, months, write_json)

def path(k):
    return VERIFY/f'lc_evidence_{k}_20261220.json'


OUT = path('moment_review')
HULL,SAMPLE,START,RATES,CLOCK = map(path,('operating_moments','operating_sample','start_rigidity',
                                        'line_observation','schedule_split'))
FILES = [HULL,SAMPLE,START,RATES,CLOCK,Path(__file__).resolve()]
PLAN = dict(cases=288,windows=dict(all=[],june=['2023-06'],both=['2023-05','2023-06']),
            first='2020-01',last='2025-09',plan=['2022-12','2025-03'],rates=['2023-01','2025-09'],
            selected=[133,142],tape_seed=202612205402,paths=32768,block=128,
            cushion=1.e-7,rate_source='latest_aggregate_monthly',
            note='Verify published moment certificates directly on unwhitened matrices. '
                 'Replay only the named maxima of five and five_K from the existing counts. '
                 'No search, no new historical observation, no structure estimation.')
LABELS = 'now lag price plan lag_miss pq strength four five K B five_K five_B'.split()
SIGNS = np.array(list(product((-1.,1.),repeat=4)))
DATES = months(PLAN['first'],PLAN['last'])
I = np.arange(DATES.index(PLAN['plan'][0]),DATES.index(PLAN['plan'][1])+1)
J = np.arange(DATES.index(PLAN['rates'][0])+1,len(DATES))


def maximum(x):
    return float(np.max(abs(x)))


def source(p):
    data = read(p)
    check_hashes(data,[ROOT/name for name in data['sha256_lf']])
    return data


def empirical(base,hull):
    folder = base/'合同与生产_20261220/排产分解/正式核验'
    data = rows(folder/'monthly.csv',read(CLOCK)['local_sha256']['monthly.csv'])
    subset = [r for r in data if r['month'] in months(*PLAN['plan'])]
    require([r['month'] for r in subset]==[DATES[i] for i in I] and len(I)==28 and len(J)==32,
            'Overlapping windows')
    outside,before_end = [],[]
    for i,r in enumerate(subset):
        require(r['cutoff']<r['issue'][:10] and r['issue']<r['release'],'Release timing')
        if i:
            require(subset[i-1]['release']==r['issue'],'Release pair')
            close(float(r['lag_price']),float(subset[i-1]['price']),1.e-13)
        close(float(r['book']),sum(float(r[j]) for j in ('plan','miss','version')),1.e-13)
        if r['issue'][:7] != r['month']:
            outside.append(r['month'])
        if r['release'][:7] == r['month']:
            before_end.append(r['month'])
    clock = dict(outside=outside,release_in_month=before_end,
                 ranges=sum(r['range_plan']=='True' for r in subset))
    windows = {}
    for name,excluded in PLAN['windows'].items():
        mask = np.array([r['month'] not in excluded for r in subset])
        x,l,q,f = np.array([[float(r[k]) for r in subset]
                            for k in ('price','lag_price','book','plan')])[:,mask]
        # The sample covariance estimator removes the mean after selecting the original dates.
        C = np.cov([x,l,q,f,q-f],ddof=1)
        C /= C[2,2]
        t = dict(n=len(x),p=float(np.sqrt(C[0,0])),l=float(np.sqrt(C[1,1])),
                 cq=float(C[0,2]),cl=float(C[1,2]),cf=float(C[0,3]),clf=float(C[1,3]),
                 vf=float(C[3,3]),vm=float(C[4,4]),lag_miss=float(C[1,4]))
        for key,value in t.items():
            close(value,hull['windows'][name]['empirical'][key],1.e-12)
        close(t['lag_miss'],t['cl']-t['clf'],1.e-13)
        windows[name] = (mask,t)
    return clock,windows


def groups(h,s):
    p = [0,1,2,3]
    f = [4,5]
    e = [6,7]
    u = [8,9,10,11]
    b = [12,13,14,15]
    base = {'price':p,'price_plan':p+f,'price_plan_error':p+f+e,'price_utilization':p+u,
            'all_utilization':p+f+e+u,'price_running':p+b,'all_running':p+f+e+b}
    for key,ix in base.items():
        yield key,ix,h['hull'][key]
    for variant,r in [('drop_lag_variance',[0,1,3]),('drop_both_variances',[1,3])]:
        for label,ix in [('price',r),('plus_plan',r+f),('plus_scales',r+f+e),
                         ('plus_utilization',r+f+e+u)]:
            yield variant+'_'+label,ix,s['relax'][variant][label]


def impulses(root,i,r):
    f = root/'建设安排'/f'load{i:03}.npy'
    require(digest(f)==r['pulse'] and r['minimum']>0,'Source pulse')
    a = np.load(f,allow_pickle=False)
    require(a.shape==(69,21,4) and np.isfinite(a).all() and
            maximum(a[:,[0,1,4,15,16,17],3])<1.e-12,'Shape or omitted collateral')
    update = np.array(r['update'])
    v = r['case']
    expected = np.zeros(4)
    expected[v['known']] = a[0,1,v['known']]/(1+v['ratio'])
    require(maximum(update-expected)<1.e-12 and
            maximum(a[:,1]-a[:,15:18].sum(1))<1.e-10 and
            maximum(a[:-1,4]-a[1:,1])<1.e-10,'Timing of plan or activation')
    return a,update


def kernels(a,update):
    """Fill the lower triangle one release date at a time, then difference calendar levels."""
    n = len(a)
    values = np.zeros((5,n,n,3))
    for date in range(n):
        values[:,date:,date] = a[:n-date,[0,1,4,15,16],:3].transpose(1,0,2)
    p,q,s,k,run = values
    x,l = p[I]-p[I-1],p[I-1]-p[I-2]
    dq = q[I]-q[I-1]
    F = s[I-1]-q[I-1]
    F[np.arange(len(I)),I] += update[:3]
    miss = dq-F
    # Lagged price and the revised-plan surprise have disjoint dates before demeaning.
    require(maximum((l.reshape(-1,3)).T@miss.reshape(-1,3))<1.e-11,'Raw lag overlap')
    q32 = q[J]-q[J-1]
    K = k[J]-k[J-1]
    A = run[J]-run[J-1]
    return (x,l,dq,F),(q32,q32-K,K,A,q32-A)


def cov(a,b):
    """Symmetric sample cross-product, using raw sums minus the sample-mean term."""
    n = len(a)
    u = a.reshape(-1,3).T@b.reshape(-1,3)-a.sum(0).T@b.sum(0)/n
    return (u+u.T)/(2*(n-1))


def box(rates,bounds):
    y,u,k,a,b = rates
    level = cov(y,y)
    out = []
    for z,key in ((u,'rate'),(k,'implied'),(a,'rate'),(b,'implied')):
        G = cov(z,z)
        out.extend([G-bounds[key]['hi']**2*level,bounds[key]['lo']**2*level-G])
    return out


def matrices(raw,limits,mask,t):
    x,l,q,f = [u[mask] for u in raw]
    B = cov(q,q)
    p,b = t['p'],t['l']
    terms = [cov(x,x)/p**2-B,(cov(x,q)-t['cq']*B)/p,
             cov(l,l)/b**2-B,(cov(l,q)-t['cl']*B)/b,
             (cov(x,f)-t['cf']*B)/p,(cov(l,f)-t['clf']*B)/b,
             cov(f,f)-t['vf']*B,cov(q-f,q-f)-t['vm']*B]
    return B,np.stack(terms+limits),cov(l,q-f)


def certify(B,ops,ix,r):
    """Recheck every dual in original coordinates, and every primal by the named rays."""
    eq = sum(j<8 for j in ix)
    weight = np.array(r['certificate'])
    require(len(weight)==len(ix) and np.all(weight[eq:]>=0) and
            np.linalg.norm(weight,ord=1)<1+1.e-12,'Nonconservative multiplier')
    # An arbitrarily small inward move keeps the l1 norm strictly below unity.
    weight /= max(1.,np.linalg.norm(weight,ord=1))*(1+1.e-13)
    M = ops[:,ix]
    D = (M.transpose(0,2,3,1)@weight)
    L = np.linalg.inv(np.linalg.cholesky(B))
    H = L@D@L.transpose(0,2,1)
    lower = float(np.linalg.eigvalsh(H).min())
    close(lower,r['lower'],5.e-9)
    safe = max(0.,r['lower']-PLAN['cushion'])
    if safe:
        # Positive definite D-safe*B suffices for every PSD, not only a fitted covariance.
        root = np.linalg.cholesky(D-safe*B)
        require(np.all(np.isfinite(root)),'Unverified positive gap')
    else:
        require(maximum(weight)==0.,'Zero bound needs no separation')
    total = np.zeros(len(ix))
    mass = 0.
    for atom in r['atoms']:
        j,unit,h = atom['id'],np.array(atom['unit']),atom['weight']
        require(h>=0 and 0<=j<len(B),'Atom domain')
        close(np.linalg.norm(unit),1.,1.e-10)
        d,u = np.linalg.eigh(B[j])
        z = u@((u.T@unit)/np.sqrt(d))
        scale = z@B[j]@z
        close(scale,1.,1.e-8)
        total += h*(z@M[j]@z)/scale
        mass += h
    close(mass,1.,1.e-10)
    upper = float(max(np.max(abs(total[:eq])),max(total[eq:],default=0.)))
    close(upper,r['upper'],1.e-8)
    require(upper+5.e-9>=lower and upper-lower<2.01e-6,'Duality gap')
    return dict(safe=safe,low=lower,high=upper,dual_gap=abs(lower-r['lower']),
                primal_gap=abs(upper-r['upper'])),weight


def independent_path(eps,a,update):
    """Direct causal convolution, no centered filter matrix or precomputed forecast errors."""
    n = len(eps)
    levels = np.empty((n,69,5))
    terms = a[:,[0,1,4,15,16]].transpose(0,2,1).reshape(-1,5)
    for t in range(69):
        levels[:,t] = eps[:,t::-1].reshape(n,-1)@terms[:4*(t+1)]
    p,q,s,k,a_rate = levels.transpose(2,0,1)
    R = s[:,I-1]+eps[:,I]@update
    u = (p[:,I]-p[:,I-1],p[:,I-1]-p[:,I-2],q[:,I]-q[:,I-1],R-q[:,I-1])
    change = lambda x: x[:,J]-x[:,J-1]
    return u,(change(q),change(k),change(q-a_rate),change(q-k),change(a_rate))


def criteria(raw,rate,t,mask,bounds):
    x,l,q,f = (a[:,mask] for a in raw)
    def center(z):
        return z-z.mean(axis=1,keepdims=True)
    def dot(a,b):
        return (a*b).sum(axis=1)
    def norm(a):
        return np.sqrt(dot(a,a))
    x,l,q,f = map(center,(x,l,q,f))
    X,L,Q = map(norm,(x,l,q))
    require(min(X.min(),L.min(),Q.min())>0,'Variation')
    lag_err = dot(l,q-f)/(Q*Q)
    gaps = [dot(x,q)/(X*Q)-t['cq']/t['p'],dot(l,q)/(L*Q)-t['cl']/t['l'],X/Q-t['p'],
            dot(x,f)/(X*Q)-t['cf']/t['p'],lag_err-t['lag_miss']]
    now,lag,price,plan,miss = [a>=0 for a in gaps]
    pq = now & lag
    strong = pq & price
    four = strong & plan
    five = four & miss
    q32,K,B,U,A = [norm(center(r)) for r in rate]
    require(q32.min()>0,'32 months')
    def inside(y,key):
        low = y/q32-bounds[key]['lo']
        high = bounds[key]['hi']-y/q32
        gaps.extend([low,high])
        return (low>=0)&(high>=0)
    k,b = inside(K,'implied'),inside(B,'implied')
    u,a = inside(U,'rate'),inside(A,'rate')
    events = [now,lag,price,plan,miss,pq,strong,four,five,k,b,five&k,five&b,five&k&u,five&b&a]
    return np.count_nonzero(events,axis=1),lag_err,float(np.min(np.abs(gaps))),np.flatnonzero(five)


def replay(i,a,update,tape,windows,bounds,counts):
    index = {w:dict(totals=np.zeros(15,dtype=int),tail=[],smallest=np.inf,indices=[])
             for w in windows}
    for first in range(0,len(tape),PLAN['block']):
        eps = SIGNS[tape[first:first+PLAN['block']]]
        obs,rate = independent_path(eps,a,update)
        for k,(mask,t) in windows.items():
            totals,d,smallest,hits = criteria(obs,rate,t,mask,bounds)
            v = index[k]
            v['totals'] += totals
            v['tail'].append(d)
            v['smallest'] = min(smallest,v['smallest'])
            v['indices'].extend((first+hits).tolist())
    out,rows_ = {},[]
    for k,v in index.items():
        row = counts[i,k]
        require(v['totals'][:13].tolist()==[int(row[j]) for j in LABELS],'Count mismatch')
        d = np.concatenate(v['tail'])
        estimates = np.quantile(d,[.5,.975,.999,1])
        gap = maximum(estimates-[float(row[j]) for j in ('median','p975','p999','maximum')])
        require(gap<1.e-10 and v['smallest']>1.e-13,'Tail or threshold')
        fields = LABELS+['five_K_and_rate','five_B_and_rate']
        out[k] = dict(counts=dict(zip(fields,v['totals'].tolist(),strict=True)),
                      quantiles=gap,boundary=v['smallest'])
        rows_.extend(dict(id=i,window=k,path=n,miss=d[n]) for n in v['indices'])
    return out,rows_


def measure_bound(t,proof,w):
    # w=(P,Q; lag P,Q; P,plan; lag P,plan) acts on deviations in target-normalized units.
    lo = proof['safe']
    require(w[3]>0 and lo>0,'Separating plane')
    plans = lo/np.linalg.norm(w[2:],1)
    lag_if_three = lo/w[3]
    regular = (lo-.01*np.linalg.norm(w[:3],1))/w[3]
    return dict(weights=w.tolist(),at_least=float(plans),if_three=float(lag_if_three),
                lag_error_cap=float(t['lag_miss']-t['l']*lag_if_three),
                lag_error_cap_01=float(t['lag_miss']+t['l']*(.01-regular)))


def feasibility(B,ops,s,t):
    """A first feasible simplex of archived rays, without optimizing any objective."""
    published = s['relax']['drop_both_variances']
    cols,keys = [],[]
    for label,proof in published.items():
        for i,a in enumerate(proof['atoms']):
            j = a['id']
            d,u = np.linalg.eigh(B[j])
            v = u@((u.T@a['unit'])/np.sqrt(d))
            cols.append((v@ops[j,[1,3,4,5]]@v)/(v@B[j]@v))
            keys.append((label,i))
    values = np.stack(cols)
    for pick in combinations(range(len(cols)),4):
        y = values[list(pick)]
        try:
            x = np.linalg.solve(np.vstack([np.ones(4),y[:,:3].T]),[1.,0.,0.,0.])
        except np.linalg.LinAlgError:
            continue
        if min(x)>1.e-12 and maximum(x@y[:,:3])<1.e-10:
            close(float(x.sum()),1.,1.e-12)
            return dict(atoms=[list(keys[i]) for i in pick],weights=x.tolist(),
                        first_three=maximum(x@y[:,:3]),last=float(x@y[:,3]),
                        lag_error=float(t['lag_miss']-t['l']*(x@y[:,3])))
    return None


def all_checks(base):
    root = base/'排产时点_20261220'
    hull,sample = source(HULL),source(SAMPLE)
    require(hull==read(root/'共同检验/audit.json') and sample==read(root/'样本窗口B/audit.json'),
            'Public/private checksums')
    require(hull['included']==list(range(288)) and sample['designs']==288,'Design coverage')
    bank = read(START)['cases']
    require(len(bank)==288,'Pulse count')
    clock,windows = empirical(base,hull)
    bounds = read(RATES)['market']['samples'][PLAN['rate_source']]
    require(bounds['n']==32,'Operating window')
    sdir = root/'样本窗口B'
    saved = rows(sdir/'counts.csv',sample['local_sha256']['counts.csv'])
    counts = {(int(r['id']),r['window']):r for r in saved}
    require(len(saved)==len(counts)==864 and
            set(counts)==set(product(range(288),windows)),'Count scope')
    leaders = {}
    for k in windows:
        leaders[k] = {}
        for key in ('five','five_K','five_B'):
            numbers = [int(counts[i,k][key]) for i in range(288)]
            best = max(numbers)
            close(best,sample['windows'][k]['counts'][key][2])
            leaders[k][key] = dict(count=best,
                          ids=[i for i,z in enumerate(numbers) if z==best] if best else [])
    require(sorted({n for d in leaders.values() for item in d.values() for n in item['ids']})
            ==PLAN['selected'],'Only pre-identified winners are replayed')
    tape = np.load(sdir/'tape.npy',allow_pickle=False)
    require(tape.shape==(PLAN['paths'],69) and digest(sdir/'tape.npy')==sample['tape'] and
            np.array_equal(tape,np.random.default_rng(PLAN['tape_seed']).integers(
                           16,size=tape.shape,dtype=np.int8)),'Seed and saved innovations')
    arrays = {k:[] for k in windows}
    replays,hits = {},[]
    for i,r in enumerate(bank):
        a,update = impulses(root,i,r)
        raw,rates = kernels(a,update)
        limits = box(rates,bounds)
        for k,(mask,t) in windows.items():
            arrays[k].append(matrices(raw,limits,mask,t))
        if i in PLAN['selected']:
            replays[str(i)],found = replay(i,a,update,tape,windows,bounds,counts)
            hits.extend(found)
    checks = {}
    for k,values in arrays.items():
        B,ops,lag = [np.stack(v) for v in zip(*values,strict=True)]
        h,s = hull['windows'][k],sample['windows'][k]
        records = {}
        for label,ix,r in groups(h,s):
            proof,w = certify(B,ops,ix,r)
            if label=='drop_both_variances_plus_plan':
                proof['constraint'] = measure_bound(windows[k][1],proof,w)
            records[label] = proof
        fixed = np.trace(lag,axis1=1,axis2=2)/np.trace(B,axis1=1,axis2=2)
        inv = np.linalg.inv(np.linalg.cholesky(B))
        spectrum = np.linalg.eigvalsh(inv@lag@inv.transpose(0,2,1))
        for arr,name in ((fixed,'fixed_range'),(spectrum,'relaxed_range')):
            for computed,saved in zip([arr.min(),arr.max()],h[name],strict=True):
                close(float(computed),saved,5.e-9)
        checks[k] = dict(records=records,leaders=leaders[k],first_three=feasibility(B,ops,s,windows[k][1]),
                         min_q_eigenvalue=float(np.min(np.linalg.eigvalsh(B))))
        print(k,len(records),records['drop_both_variances_plus_plan']['constraint'],flush=True)
    return dict(clock=clock,windows=checks,replays=replays,tape=sample['tape']),hits


def validate(v):
    check_hashes(v,FILES)
    hull,sample = read(HULL),read(SAMPLE)
    require(v['plan']==PLAN and v['tape']==sample['tape'] and
            list(v['windows'])==list(PLAN['windows']) and
            list(v['replays'])==list(map(str,PLAN['selected'])),'Reconstruction')
    for k,data in v['windows'].items():
        results = data['records']
        require(len(results)==15 and data['min_q_eigenvalue']>0,'Coverage')
        h,s = hull['windows'][k],sample['windows'][k]
        for label,ix,r in groups(h,s):
            w = results[label]
            require(max(w['dual_gap'],w['primal_gap'])<1.e-8 and
                    w['high']+5.e-9>=w['low'],'Certificate')
            close(w['safe'],max(0.,r['lower']-PLAN['cushion']),1.e-13)
            close(w['low'],r['lower'],5.e-9)
            close(w['high'],r['upper'],1.e-8)
            if label=='drop_both_variances_plus_plan':
                u = np.array(r['certificate'])
                u /= max(1.,np.linalg.norm(u,1))*(1+1.e-13)
                expected = measure_bound(h['empirical'],w,u)
                require(all(np.allclose(w['constraint'][j],x,rtol=0.,atol=1.e-12)
                            for j,x in expected.items()),'Conditional implications')
                example = data['first_three']
                if example:
                    require(min(example['weights'])>0 and example['first_three']<1.e-10
                            and example['lag_error']<=expected['lag_error_cap']+1.e-9,'Witness')
                    close(sum(example['weights']),1.,1.e-12)
        for name,top in data['leaders'].items():
            require(top['count']==s['counts'][name][-1],'Maximum')
            for i in top['ids']:
                require(v['replays'][str(i)][k]['counts'][name]==top['count'],'Path maximum')
        for by_window in v['replays'].values():
            d = by_window[k]
            a = d['counts']
            require(d['quantiles']<1.e-10 and d['boundary']>1.e-13 and
                    a['five_K_and_rate']<=a['five_K']<=a['five'] and
                    a['five_B_and_rate']<=a['five_B']<=a['five'],'Events')
    return v


def run(base,out):
    location = private_directory(out)
    sig = fingerprints(FILES)
    data,hits = all_checks(base)
    report = validate(dict(plan=PLAN,sha256_lf=sig,**data))
    return finish(location,report,{'hits.csv':hits})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    audit = run(args.base,args.out)
    if args.publish:
        write_json(OUT,audit)
