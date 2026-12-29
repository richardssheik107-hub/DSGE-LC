"""#776. Ex post necessary limits on prepaid first-lot retention before scoring."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_parent_stock as ps, dispatch_pickup_rights as pickup,
               dispatch_plan_vintages as survey)
from .record import ROOT, fingerprints, months, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_parent_pickup_20261229.json'
PUBLIC = ROOT/'docs/validation'/REG.name
FILES = list(dict.fromkeys([*ps.FILES, ps.PUBLIC, *pickup.FILES, pickup.PUBLIC,
                            *survey.FILES, survey.PUBLIC, REG, Path(__file__).resolve()]))
src, canonical, DAYS = ps.src, ps.canonical, ps.DAYS
A, E, R, EPS = .99, .25, .09375, 1.e-11
CASES = ('original', 'through', 'formation_only', 'separate')
offset = src.vintage.survey.month_offset


def signature():
    spec = read(REG)
    require(spec['id']==776 and tuple(spec['cases'])==CASES and
            (src.A,src.E,src.R,pickup.A,pickup.R)==(A,E,R,A,R)
            and 2*R==E*(1-E) and len(DAYS)==20, 'Registered physical parameters')
    return canonical(fingerprints(FILES))


def same(x,y):
    require(abs(x-y)<=EPS,'Original or displaced physical ledger')


def path(z):
    """D steps including the less recent root when the publication lag is two."""
    j = int(z['lag'])
    require(j in (1,2) and j==z['lag'] and z['a']==A, 'Formation clock and survival')
    I,S,H,V = (z['root_'+k] for k in ('free','stock','held','reserve'))
    require(I>=0 and H>0,'Opening free and original prepaid')
    same(S,I+H+V)
    same(A*V,E*H/R)
    steps = []
    if j==1:
        for key,x in zip(('free0','S0','held0','reserve0'),(I,S,H,V)):
            same(z[key],x)
    else:
        same(z['held0'],H)
        steps.append((z['Q0'],z['flex_prior'],z['free0'],z['held0'],z['reserve0'],z['S0']))
    steps.append(tuple(z[k] for k in ('Q','flex','free','held','reserve','S')))
    # Positive root displacements use up free goods at every subsequent step.
    cap = min(1.,I/H)
    for i,(q,f,b,h,v,s) in enumerate(steps,1):
        require(q>0 and h>0 and min(f,b,v,s)>=0,'Nonnegative original levels')
        cap = min(cap,b/(A**i*H))
    return steps,float(cap)


def replay(z,steps,root,through):
    """Replay from the same root total. No second charge for toll or old paid goods."""
    require(len(steps)==len(through) and all(-1<=u<=1 for u in (root,*through)),
            'Prepaid share limits')
    old = z['root_held']
    I = z['root_free']-root*old
    H = (1+root)*old
    V,S = z['root_reserve'],z['root_stock']
    same(S,I+V+H)
    require(I>=-EPS and 0<=H<=2*old<=A*V+EPS,'No invented root stock')
    for i,((q,f,b,h,v,s),u) in enumerate(zip(steps,through),1):
        due = ((1-E)*h+E*old)/R
        same(A*V,E*due)
        batch = (1-E)*due+v
        new = (1+u)*h
        picked = due-new+A*H
        require(0<=new<=2*h<=A*V+EPS and min(batch,picked,q-batch)>=-EPS,
                'First lot, pickup, batch and residual output')
        if i==len(steps):
            same(z['batch'],batch)
            same(z['picked'],due-h+A*old)
        # Each reserve half is already in v. Toll is a flow within batch.
        I = A*I+q-batch-f
        S = A*S+q-picked-f
        require(I>=-EPS,'Nonnegative free through formation')
        same(I,b-A**i*root*z['root_held'])
        same(S,I+v+new)
        same(S,s+u*h-A**i*root*z['root_held'])
        H,V,old = new,v,h
    return float(S-z['S'])


def inverse(bounds,slope,cap):
    """Closed interval of u satisfying lo <= slope*u <= hi."""
    lo,hi = bounds
    require(lo<=hi and 0<=cap<=1,'Ordered constraints')
    if slope==0:
        return [-1.,cap] if lo<=0<=hi else None
    low,high = sorted((lo/slope,hi/slope))
    left,right = max(-1.,low),min(cap,high)
    return [float(left),float(right)] if left<=right else None


def node(z,window):
    steps,cap = path(z)
    j = len(steps)
    q,h = z['Q'],z['held']
    carry = A**j*z['root_held']
    bounds = [r*q-z['S'] for r in window]
    intervals = [inverse(bounds,h-carry,cap),inverse(bounds,h,1.)]
    delta = [[0.,0.],sorted((carry-h,cap*(h-carry))),[-h,h],[-h-cap*carry,h+carry]]
    # Cross-check extrema by changing actual pickups, including both intermediate corners.
    same(replay(z,steps,0.,[0.]*j),0.)
    for u in (-1.,cap):
        same(replay(z,steps,u,[u]*j),u*(h-carry))
    for u in (-1.,1.):
        same(replay(z,steps,0.,[0.]*(j-1)+[u]),u*h)
        for v in (-1.,cap):
            for mid in ((-1.,1.) if j==2 else (0.,)):
                same(replay(z,steps,v,[mid]*(j-1)+[u]),u*h-v*carry)
    gaps = [float(max(0.,bounds[0]-right,left-bounds[1])/q) for left,right in delta]
    hits = [x==0 for x in gaps]
    require(all(x==0 or x>EPS for x in gaps) and
            [w is not None for w in intervals]==hits[1:3] and
            hits[0]<=hits[1]<=hits[3] and hits[0]<=hits[2]<=hits[3],
            'Original control and unambiguous outer bounds')
    return dict(cap=cap,intervals=intervals,hits=hits,gaps=gaps)


def common(windows):
    """Intersect unions exactly. A maximum over closed intervals occurs at an endpoint."""
    points = {0.,-1.,1.}
    for row in windows:
        for interval in row:
            if interval is not None:
                lo,hi = interval
                require(-1<=lo<=hi<=1,'Common fraction')
                points.update(interval)
    best_windows = best_parents = 0
    loose_windows = loose_parents = 0
    for u in points:
        counts = [sum(w is not None and w[0]<=u<=w[1] for w in row) for row in windows]
        best_windows = max(best_windows,sum(x>0 for x in counts))
        best_parents = max(best_parents,sum(counts))
        loose = [sum(w is not None and w[0]-EPS<=u<=w[1]+EPS for w in row) for row in windows]
        loose_windows = max(loose_windows,sum(x>0 for x in loose))
        loose_parents = max(loose_parents,sum(loose))
    require((loose_windows,loose_parents)==(best_windows,best_parents),'Ambiguous interval contacts')
    return dict(windows=best_windows,parents=best_parents)


def overlap(first,late):
    """Identical surveyed physical roots do not guarantee the same solved history."""
    for key in src.ROOTS+src.SURVEY+['q_scale','spot_scale','pair']:
        np.testing.assert_allclose(late[key],np.repeat(first[key],8),atol=EPS,rtol=0.)
    return {k:int(np.sum(abs(first[k]-late[t][::8])>EPS))
            for k,t in [('Q','Q0'),('flex','flex_prior'),('S','S0')]}


def groups():
    old = read(ps.PUBLIC)['rows']
    def unchanged(d,begin):
        return set(months(begin,offset(d,1))).isdisjoint(survey.EXPANDED)
    return dict(all=DAYS,failed=[d for d in DAYS if not old[d]['counts'][0]],
                rising=read(ps.scale.fin.PUBLIC)['accumulation'],
                scored_clean=[d for d in DAYS if unchanged(d,d)],
                history_clean=[d for d in DAYS if unchanged(d,src.month(d))])


def summary(details,mismatch):
    rows = {}
    for d,items in details.items():
        rows[d] = dict(n=len(items),counts=np.sum([r['hits'] for r in items],0).tolist(),
                       min_gap=np.min([r['gaps'] for r in items],0).tolist(),
                       capped=sum(r['cap']<1. for r in items))
    together = {label:{case:common([[r['intervals'][i] for r in details[d]] for d in days])
                       for i,case in enumerate(CASES[1:3])} for label,days in groups().items()}
    return build(rows,canonical(details),together,mismatch)


def build(rows,seal,together,mismatch):
    labels = groups()
    result = dict(id=776,source=signature(),names=list(CASES),private_sha=seal,rows=rows,
                groups={label:dict(ps.group(rows,days),common=together[label])
                        for label,days in labels.items()},january_differences=mismatch)
    return dict(result,fingerprint=canonical(result))


def verify(body):
    old = read(ps.PUBLIC)
    ps.verify(old)
    pickup.verify(read(pickup.PUBLIC))
    survey.verify(read(survey.PUBLIC))
    rows,seal,diff = body['rows'],body['private_sha'],body['january_differences']
    require(tuple(rows)==DAYS and len(seal)==64 and set(seal)<=set('0123456789abcdef')
            and set(diff)=={'Q','flex','S'} and all(type(n) is int and 0<=n<=8 for n in diff.values()),
            'Signed roster and shared calendar diagnostics')
    for d,r in rows.items():
        n = src.size(d)
        a,b,c,h = r['counts']
        x,y,z,w = r['min_gap']
        base = old['rows'][d]
        require(set(r)=={'n','counts','min_gap','capped'} and r['n']==n
                and all(type(v) is int for v in [r['capped'],a,b,c,h]) and 0<=r['capped']<=n
                and a==base['counts'][0] and 0<=a<=b<=h<=n and a<=c<=h
                and abs(base['minimum_change']-x)<=EPS and 0<=w<=y<=x and w<=z<=x
                and all(bool(k)==(g==0) for k,g in zip(r['counts'],r['min_gap'])),
                'Original counts, closest distances and nesting')
    together = {}
    for label,days in groups().items():
        g = body['groups'][label]
        rules = together[label] = g['common']
        require(set(rules)==set(CASES[1:3]),'Common rules')
        for i,k in enumerate(CASES[1:3],1):
            u = rules[k]
            require(set(u)=={'parents','windows'} and all(type(v) is int for v in u.values())
                    and g['counts'][0]<=u['parents']<=g['counts'][i]
                    and g['windows'][0]<=u['windows']<=min(u['parents'],g['windows'][i]),
                    'Common fraction versus separate node choices')
    require(body==build(rows,seal,together,diff),'Public aggregates and sources')
    return canonical(body)


def extract(lab,edition):
    pre = read(lab/'scale762'/f'details{edition}.json')
    prior = read(lab/'parent765'/f'details{edition}.json')
    require(canonical(pre)==read(ps.scale.PUBLIC)['private_sha']
            and canonical(prior)==read(ps.PUBLIC)['private_sha'],'Signed #762 and #765')
    details = {}
    for d,panel in src.load(lab,edition):
        if d not in DAYS:
            continue
        if d=='2026-02':
            earlier = panel
        if d=='2026-03':
            diff = overlap(earlier,panel)
        np.testing.assert_allclose(panel['S']/panel['Q'],pre[d]['ratios'],rtol=0.,atol=EPS)
        window = pre[d]['interval']
        details[d] = []
        for i in range(src.size(d)):
            z = {k:v[i] for k,v in panel.items()}
            old = prior[d][i]
            require(ps.node(z,window)==old,'Same parent and #765 ledger')
            record = node(z,window)
            same(abs(old['required']),record['gaps'][0])
            require(old['hits'][0]==record['hits'][0], 'Base condition')
            details[d].append(record)
    body = summary(details,diff)
    verify(body)
    return body,details


def run(lab,edition,publish):
    folder = lab.resolve()/'pickup776'
    require(folder.resolve()==folder and not folder.is_relative_to(ROOT),'Private directory')
    body,details = extract(lab,edition)
    for k,obj in [('details',details),('summary',body)]:
        file = folder/f'{k}{edition}.json'
        require(file.resolve()==file,'Dedicated file')
        if edition=='B':
            require(read(folder/f'{k}A.json')==obj,'Independent editions')
        if not file.exists():
            write_json(file,obj)
        require(read(file)==obj,'Immutable archive')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if PUBLIC.exists():
        require(read(PUBLIC)==body,'Public record')
    print(edition,canonical(body))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=Path)
    cli.add_argument('--edition',choices=('A','B'))
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(bool(args.lab)==bool(args.edition) and (not args.publish or args.edition=='B'),
            'Both private arguments or no arguments. Publish from B.')
    if args.lab:
        run(**vars(args))
    else:
        print('Aggregates checked',verify(read(PUBLIC)))
