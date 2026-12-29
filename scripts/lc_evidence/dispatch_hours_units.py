"""#902. Total absorption relative to output with or without a single physical unit."""
from argparse import ArgumentParser
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import dispatch_hours_pickup as p
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_hours_units_20261230.json'
PUBLIC = VERIFY/REG.name
TEST = ROOT/'tests/test_lc_dispatch_hours_units.py'
FILES = [*p.FILES,p.PUBLIC,REG,Path(__file__).resolve(),TEST]
A = p.A
TOL = 1.e-11
SPANS = ((0,1),(1,2),(0,2))


def boxes(level, half, trade):
    x, h = np.asarray(level, float), np.asarray(half, float)
    require(x.shape == h.shape == (3,5) and np.isfinite([x,h]).all() and
            np.all(x[:, :3] > h[:, :3]) and np.all(x >= 0) and np.all(h >= 0), 'Positive levels')
    lo, hi = x-h, x+h
    return (lo[:,0], hi[:,0], lo[:,1:3].sum(axis=1), hi[:,1:3].sum(axis=1),
            hi[:,3]*trade, hi[:,4]*trade)


def terms(data, i, j):
    l, h, s, t, m, x = data
    w = A**np.arange(j-i-1, -1, -1)
    ids = np.arange(i+1,j+1)
    return w, ids, A**(j-i)*s[i]-t[j]-w@x[ids], A**(j-i)*t[i]-s[j]+w@m[ids]


def ratio_box(data, q, u):
    """Beta >= 0 times the use-to-output ratio. Same latent Q on both sides."""
    l,h = data[:2]
    require(q.shape == u.shape and q.shape[1] == 3 and np.all(q > 0) and
            np.all(u > 0) and np.all(q[:,0] == 1), 'Positive normalized paths')
    ratio = u/q
    low = np.zeros(len(q))
    high = np.full(len(q), np.inf)
    for i,j in SPANS:
        w,k,left,right = terms(data,i,j)
        # For each segment, extrema of a linear fraction on a positive box
        # are attained at corners. Include the two-month condition as well.
        corners = np.array(list(product(*zip(l[k],h[k],strict=True)))) * w
        den = ratio[:,k] @ corners.T
        low = np.maximum(low, ((corners.sum(1)+left)/den).min(1))
        high = np.minimum(high, ((corners.sum(1)+right)/den).max(1))
    return np.column_stack([low,high])


def anchored(data,q,u,band):
    """Allow only ONE unit per path. Observed production remains in the balance."""
    require(band >= 0, 'Nonnegative log tolerance')
    l,h = data[:2]
    low = np.maximum(l[0], (l[1:]/q[:,1:]).max(1)*np.exp(-band))
    high = np.minimum(h[0], (h[1:]/q[:,1:]).min(1)*np.exp(band))
    prod = low <= high+TOL
    for i,j in SPANS:
        w,k,left,right = terms(data,i,j)
        for mask in product((0,1),repeat=len(k)):
            # At fixed lambda use [l,h] intersect lambda q [exp(-b),exp(b)].
            wq = w*np.array(mask)
            wu = w-wq
            amount = q[:,k]@wq
            use = u[:,k]@w
            for coef,b in [(use-np.exp(-band)*amount,left+wu@l[k]),
                           (np.exp(band)*amount-use,-right-wu@h[k])]:
                # lambda * coef >= b.
                safe = np.where(coef == 0., 1., coef)
                low = np.where(coef > 0, np.maximum(low,b/safe), low)
                high = np.where(coef < 0, np.minimum(high,b/safe), high)
                if b > 0:
                    high = np.where(coef == 0., -np.inf, high)
    return prod,low <= high+TOL

def direct(data,q,u,beta,band):
    """Independent feasibility in tonnes: q1,q2,T0,T1,T2,net1,net2,lambda."""
    l,h,s,t,m,x = data
    bounds = [*zip(l[1:],h[1:]), *zip(s,t), *zip(-x[1:],m[1:]), (l[0], h[0])]
    E = np.eye(8)
    bal,ineq = [],[]
    for j in (1,2):
        d = E[j-1]
        difference = E[2+j]-A*E[j+1]-E[4+j]-d
        if band is None:
            bal.append(difference+beta*u[j]/q[j]*d)
        else:
            bal.append(difference+u[j]*E[-1])
            ineq.extend([np.exp(-band)*q[j]*E[-1]-d, d-np.exp(band)*q[j]*E[-1]])
    result = linprog(np.zeros(8),A_eq=bal,b_eq=np.zeros(2),
                     A_ub=ineq or None,b_ub=np.zeros(4) if ineq else None,
                     bounds=bounds,method='highs')
    require(result.status in (0,2), 'Decisive direct LP')
    return bool(result.success)


def unite(records):
    sets = []
    for a,b in sorted((float(a),float(b)) for a,b in records if a <= b+TOL):
        if not sets or sets[-1][1]+TOL < a:
            sets.append([a,max(a,b)])
        else:
            sets[-1][1] = max(sets[-1][1],b)
    return sets


def intersect(sets):
    keep = [[0.,float('inf')]]
    for s in sets:
        keep = unite((max(a,c),min(b,d)) for a,b in keep for c,d in s)
    return keep

def part(data,q,u,check):
    b = ratio_box(data,q,u)
    fixed = (b[:,0]<=1+TOL) & (b[:,1]>=1-TOL)
    pe,ae = anchored(data,q,u,0.)
    pg,ag = anchored(data,q,u,p.BAND)
    require(np.all(~ae | (pe & fixed & ag)) and np.all(~pe | pg) and np.all(~ag | pg),
            'Exact common scale implies both weaker requirements')
    tests = 0
    if check:
        for idx in sorted({0,len(q)-1,int(np.argmax(b[:,1]-b[:,0])),
                           int(np.argmax(fixed)),int(np.argmax(ag))}):
            for mode,mask in [(None,fixed),(0.,ae),(p.BAND,ag)]:
                require(direct(data,q[idx],u[idx],1.,mode)==mask[idx], 'Raw LP vs projection')
                tests += 1
            if b[idx,0] < b[idx,1]-1.e-7:
                for value,ok in [((b[idx,0]+b[idx,1])/2,True),(b[idx,1]+1.e-6,False)]:
                    require(direct(data,q[idx],u[idx],value,None)==ok, 'Interior and exterior')
                    tests += 1
    masks = dict(fixed=fixed,prod_exact=pe,exact=ae,prod_band=pg,band=ag)
    return dict(n=len(q),hits={k:int(v.sum()) for k,v in masks.items()},
                ids=p.span.basis.canonical({k:v.tolist() for k,v in masks.items()}),
                union=unite(b),tests=tests)


def compute(lab,edition):
    p.verify(read(p.PUBLIC))
    sources = p.panels(lab,edition)
    out = {}
    for day,raw in p.book.load(lab,edition):
        z = p.paths(raw)
        q,u = z['Q'],z['picked']+z['flex']
        for name,(x,h,common) in p.observe(sources,day).items():
            if name not in p.MAIN:
                continue
            row = dict(early=p.book.pairs.CALENDAR.index(day)+1<8,shared=common)
            for k,width,trade in [('center',np.zeros_like(h),True),
                                  ('printed',h,True),('closed',h,False)]:
                row[k] = part(boxes(x,width,trade),q,u,True)
            out[day+'_'+name] = row
    return out


def describe(rows,early=None):
    sets = [r['union'] for r in rows]
    fit = intersect(sets)
    size = 0 if fit else next(k for k in range(1,len(rows)+1)
                              if any(not intersect(s) for s in combinations(sets,k)))
    return dict(n=len(rows),addresses=sum(r['n'] for r in rows),
                counts={k:sum(r['hits'][k]>0 for r in rows) for k in rows[0]['hits']},
                nonempty=sum(bool(r) for r in sets),common=fit,conflict=size,
                inner_min=max((v[0][0] for v in sets if v),default=None),
                inner_max=min((v[-1][-1] for v in sets if v),default=None),
                lp=sum(r['tests'] for r in rows),
                intersects_early=None if not early else sum(bool(intersect([early,x])) for x in sets))


def aggregate(rows):
    out = {}
    for name in p.MAIN:
        eligible = [r for k,r in rows.items() if k.endswith('_'+name)]
        group = out[name] = {}
        for field in ('center','printed','closed'):
            early = describe([r[field] for r in eligible if r['early']])
            late = [r for r in eligible if not r['early']]
            group[field] = dict(early=early,
                remaining=describe([r[field] for r in late],early['common']),
                same_print=describe([r[field] for r in late if r['shared']],early['common']))
    paired = sorted({k[:7] for k in rows if all(k[:7]+'_'+x in rows for x in p.MAIN)})
    hits = [day for day in paired if all(
        rows[day+'_'+s]['printed']['hits']['prod_band'] and
        not rows[day+'_'+s]['printed']['hits']['fixed'] and
        not rows[day+'_'+s]['printed']['hits']['band'] for s in p.MAIN)]
    return dict(groups=out,paired=len(paired),common_failure=len(hits))


def signature():
    spec = read(REG)
    require(spec['id']==902 and spec['survival']==A and spec['log_band']==p.BAND and
            spec['early']==8 and spec['n']==31, 'Unit screen registration')
    return p.span.basis.canonical(fingerprints(FILES))


def review(lab):
    stamp = signature()
    path = lab/'结构续验_20261230'/'同单位'
    spec = read(REG)
    require(digest(path/'登记.md')==spec['design'], 'Registered design')
    first = None
    for ed in 'AB':
        saved = path/(ed+'.json')
        result = compute(lab,ed)
        require(len(result)==spec['n'] and (first is None or first==result)
                and digest(saved)==spec['proof'] and read(saved)==result,'Original dual results')
        first = result
    require(stamp==signature(), 'Unchanged inputs')
    return dict(id=902,code=stamp,proof=spec['proof'],**aggregate(first))


def verify(doc):
    require(doc['id']==902 and doc['code']==signature() and doc['proof']==read(REG)['proof']
            and doc['paired']==13 and doc['common_failure']==4,'Paired accounting boundaries')
    for name,(n1,n2) in zip(p.MAIN,[(5,11),(2,13)],strict=True):
        g = doc['groups'][name]
        for mode in ('printed','center','closed'):
            for key,count in [('early',n1),('remaining',n2),('same_print',min(n2,12))]:
                b = g[mode][key]
                require(b['n']==count and b['lp']>=count*6 and b['addresses']>=512*count
                        and 0<=b['nonempty']<=count and not b['counts']['prod_exact']
                        and not b['counts']['exact'] and b['counts']['band']<=b['counts']['prod_band']
                        and bool(b['common'])==(b['conflict']==0),'Nested bounds')
        start = g['printed']['early']
        tail = g['printed']['remaining']
        require(not start['counts']['prod_band'] and not tail['common'] and tail['conflict']==2
                and (start['conflict']==2 if name=='five' else
                     len(start['common'])==1 and start['common'][0][0]<1<start['common'][0][1]),
                'Early support and later conflicts')
    return {k:[v['printed'][s]['counts'] for s in ('early','remaining')]
            for k,v in doc['groups'].items()}


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda d:Path(d).resolve())
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(not args.publish or args.lab is not None, 'Require two authorized archives')
    doc = review(args.lab) if args.lab else read(PUBLIC)
    print(verify(doc))
    if args.publish:
        write_json(PUBLIC,doc)
