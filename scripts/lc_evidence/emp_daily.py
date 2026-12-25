"""#347. Recheck observational restrictions after measuring production per calendar day.

No days are inserted into the market policy. The observable now corresponds
to production in a reference-length month. All archived tests stay intact.
"""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import emp216_dynamic as d, emp216_dynamic_tail as tail
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

DOC = ROOT/'references/lc_evidence_emp_daily_20261225.json'
PLAN = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*tail.FILES, tail.OUT, DOC, Path(__file__).resolve()]))
v, e = d.v, d.s.e
EPS = PLAN['threshold']


def references():
    require(digest(d.OUT,True)==PLAN['frozen_lf'] and digest(tail.OUT,True)==PLAN['tail_lf']
            and PLAN['periods']==v.PLAN['periods'] and EPS==v.PLAN['min_gap'], 'Locked checks')
    tail.validate(read(tail.OUT))
    d.validate(read(d.OUT))
    return d.frozen()[0]


def scope():
    # Empty and full lag subsets are already in the all / dynamic tests.
    return [(block, target, None) for block in PLAN['blocks'] for target in PLAN['targets']]+[
        ('dynamic','wide',m) for m in range(1,15)]


def schemes():
    return [(p, s, b, y, m) for p in PLAN['periods'] for s in PLAN['scales']
            for b,y,m in scope()]


def code(r):
    return r['period'],r['scale'],r['block'],r['target'],r.get('mask')


def subset(r):
    if r['target']!='wide' or r['block']=='market':
        return None
    return r.get('mask', 0 if r['block']=='all' else 15)


def multipliers(old, new):
    c = np.asarray(old)/np.asarray(new)
    return np.array([c[i]*c[j] for i,j in e.PAIRS+e.LAG])


def profile(root, join, period, origin):
    n = PLAN['periods'][period]
    days = np.array([monthrange(int(t[:4]),int(t[5:]))[1] for t in tail.DATES[:n]])
    dx = np.diff(np.log(days))
    sd = origin['sd']
    primary, full, allrows, polys = [], [], [], []
    recheck = []
    for (j,quote), X, original, *_ in d.s.prices(root, join, period):
        # The same known shift applies to every price choice. All route
        # ratios and the term for log(F/P) are invariant to this change.
        X[:,1,0] -= dx
        for omit, sel in enumerate(e.pair.excludes(n), -1):
            G = d.s.coef(X/sd[None,:,None], sel)
            u = np.r_[1.,-np.ones(n)]
            observed = (u@G)@u
            recheck.append(e.trace(original[:,:,None,None],sd,sel)[0])
            allrows.append(observed)
            polys.append((j,quote,omit,G))
            if omit==-1:
                full.append(observed)
                if j==10 and quote=='close':
                    primary.append(observed)
    require(len(primary)==1 and len(full)==2*d.DAYS[period] and
            len(allrows)==d.N_WIDE[period], 'All historical calendars')
    np.testing.assert_allclose(recheck, origin['wide'], atol=1.e-11, rtol=0.)
    daily = sd.copy()
    daily[1] *= np.sqrt(primary[0][e.DIAG[1]])
    require(daily[1]>0., 'Positive daily measurement variation')
    arrays = dict(primary=np.array(primary), clocks=np.stack(full), wide=np.stack(allrows))
    same = [j for j,(a,b) in enumerate(e.PAIRS+e.LAG) if 1 not in (a,b)]
    for tag in arrays:
        np.testing.assert_allclose(arrays[tag][:,same], origin[tag][:,same], atol=1.e-11, rtol=0.)
    return arrays, polys, daily


def rescale(origin, arrays, sd):
    # A change in units applies to *both* sides and all moments involving q.
    ratio = multipliers(origin['sd'], sd)
    obj = dict(tags=origin['tags'], sd=sd, M=origin['M']*ratio)
    obj.update({k:p*ratio for k,p in arrays.items()})
    return obj, ratio


def matched(polys, rec, ratio, label, idx, table):
    fields = ('original','wind','interval','switch')
    sims = []
    for rank,quote,omit,G in polys:
        if rec['target']=='primary' and (rank!=10 or quote!='close' or omit!=-1):
            continue
        if rec['target']=='clocks' and omit!=-1:
            continue
        values = d.certify(G*ratio[:,None,None], rec)
        sims.append(values)
        table.append(dict(stage=label,index=idx,period=rec['period'],rank=rank,quote=quote,
                          omit=omit,**values))
    low = {k:min(w[k] for w in sims) for k in fields}
    if label=='daily_search':
        require(abs(low['original']-rec['lower'])<1.e-9, 'Unchanged newly found contrast')
    return dict(n=len(sims), **low, protected=sum(w['interval']>EPS for w in sims))


def solve_block(groups, data, tag):
    block, target = tag['block'], tag['target']
    if 'mask' in tag:
        use = d.lag.weights(tag['mask'])
        data = {k:data[k]*use for k in ('M', 'wide')}
        groups = {rank:(labels, op*use[None,:,None,None], B)
                  for rank,(labels,op,B) in groups.items()}
    rec, witness, log = v.search(groups, data, block, target)
    return dict(**tag, **rec), dict(**tag, **witness), log


def run(root, join, folder, src, out):
    private_directory(out)
    rules = references()
    prior = e.S.validate(read(e.S.OUT))
    models = [e.S.sp.load(folder, i) for i in range(37)]
    require([a['artifact'] for a,z in models]==[s['artifact'] for s in prior['records']],
            'Original 37 policies')
    prior_views, certs, witnesses, detail, clocks = [], [], [], [], []
    scales, minimum = {}, {}
    error, rank, high = 0.,0.,0.
    for period in PLAN['periods']:
        origin = v.source(src, period)
        arrays, polys, daily = profile(root, join, period, origin)
        scales[period] = dict(fixed=origin['sd'].tolist(), daily=daily.tolist())
        for i,r in rules.items():
            if r['period']!=period:
                continue
            a = matched(polys, r, np.ones(25), 'original_weights', i, clocks)
            prior_views.append(dict(index=i,previous_lower=r['lower'],**a))
        print(period, 'fixed checks complete', flush=True)
        for scale in PLAN['scales']:
            data, adjustment = rescale(origin, arrays, np.array(scales[period][scale]))
            pop, gap = v.population([z for _,z in models], data, PLAN['periods'][period])
            error = max(error, gap)
            subsets = {}
            for block in PLAN['blocks']:
                groups,(condition, norm) = v.tools(pop, block, 'free')
                high, rank = max(high,condition), max(rank,norm)
                for b,target,mask in scope():
                    if b!=block:
                        continue
                    tag = dict(period=period,scale=scale,block=block,target=target,share='free')
                    if mask is not None:
                        tag['mask'] = mask
                    result, proof, log = solve_block(groups, data, tag)
                    i = len(certs)
                    detail.extend([dict(index=i, **r) for r in log])
                    if result['result']=='separated':
                        result['source_check'] = matched(polys,result,adjustment,
                                                         'daily_search',i,clocks)
                    certs.append(result)
                    witnesses.append(proof)
                    if subset(result) is not None:
                        subsets[subset(result)] = result['result']
                    print(i,period,scale,block,target,mask,result['result'],
                          round(result['lower'],6),round(result['upper'],6),flush=True)
            minimum[period+'_'+scale] = d.lag.minimal(subsets)
        del polys
    support = out/'witness.json'
    write_json(support, witnesses)
    obj = dict(plan=PLAN, sha256_lf=fingerprints(FILES), scales=scales,
               existing=prior_views, reports=certs, minimal=minimum, witness=digest(support),
               diagonal_error=error, max_condition=float(high), max_error=float(rank),
               rows=len(clocks), calendar_shock=False, structural_estimation=False)
    return finish(out, obj, {'iterations.csv':detail, 'sources.csv':clocks})


def validate(z):
    check_hashes(z, FILES)
    rules = references()
    require(z['plan']==PLAN and not z['calendar_shock'] and not z['structural_estimation']
            and len(z['witness'])==64 and 0<=z['max_error']<v.PLAN['identity']
            and 1<=z['max_condition']<v.PLAN['max_condition'] and z['diagonal_error']<1.e-11,
            'Scope and ranks')
    require([code(r) for r in z['reports']]==schemes() and
            sorted(v0['index'] for v0 in z['existing'])==list(rules), 'Complete design')
    count = 0
    def coverage(r, a):
        p = r['period']
        n = {'primary':1,'clocks':2*d.DAYS[p],'wide':d.N_WIDE[p]}[r['target']]
        require(a['n']==n and a['interval']<=min(a[k] for k in ('original','wind','switch'))+1.e-10
                and 0<=a['protected']<=n and (a['protected']==n)==(a['interval']>EPS),
                'Source check')
        return n
    for a in z['existing']:
        r = rules[a['index']]
        require(a['previous_lower']==r['lower'], 'Frozen lower')
        count += coverage(r,a)
    boxes = {}
    for r in z['reports']:
        lo,hi = r['lower'],r['upper']
        require(lo<=hi+v.TOL and hi>=0 and r['result']==v.outcome(lo,hi) and
                abs(lo+r['empirical']-min(r['spectral'],r['report']))<v.TOL and
                np.linalg.norm(r['weight'],1)<=1.+v.TOL and r['share']=='free' and
                len(r['weight'])==len(e.indices(r['block'])[0]) and
                ('source_check' in r)==(r['result']=='separated'), 'Certified daily distance')
        if 'source_check' in r:
            a = r['source_check']
            count += coverage(r,a)
            require(abs(a['original']-lo)<1.e-9, 'Matched original contrast')
        boxes[code(r)] = lo,hi
    require(count==z['rows'], 'All source sensitivities')
    frozen_sd = read(e.OUT)['scales']
    for p in PLAN['periods']:
        sd = z['scales'][p]
        require(sd['fixed']==frozen_sd[p] and sd['daily'][1]>0.
                and [i for i in range(6) if sd['fixed'][i]!=sd['daily'][i]]==[1],
                'Only output SD changed')
        for scale in PLAN['scales']:
            for block in PLAN['blocks']:
                x,y,w = [boxes[p,scale,block,t,None] for t in PLAN['targets']]
                require(w[0]<=min(x[1],y[1])+v.TOL and y[0]<=x[1]+v.TOL, 'Clock containment')
            use = {subset(w):w for w in z['reports'] if w['period']==p and w['scale']==scale
                   and subset(w) is not None}
            for i in use:
                for j in use:
                    if i & j==i:
                        require(use[i]['lower']<=use[j]['upper']+v.TOL, 'Lag containment')
            require(z['minimal'][p+'_'+scale]==d.lag.minimal({i:r['result'] for i,r in use.items()}),
                    'Every proper subset')
    return z


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','join','folder','src','out'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--publish', action='store_true')
    args = p.parse_args()
    z = validate(run(args.root,args.join,args.folder,args.src,args.out))
    if args.publish:
        write_json(OUT, z)
    else:
        require(z==read(OUT), 'Replay')
