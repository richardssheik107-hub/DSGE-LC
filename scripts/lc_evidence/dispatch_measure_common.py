"""#794. Necessary agreement of two survey series before any economic restrictions."""
import argparse
from itertools import combinations, product
from math import sqrt
from pathlib import Path

import numpy as np

from . import dispatch_source_cross as source
from .record import ROOT, VERIFY, fingerprints, months, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_measure_common_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*source.FILES, source.PUBLIC, REG, Path(__file__).resolve()]))
canonical = source.c.buyer.canonical
Q, R = [0,1,4], [2,3,5]
BAND, TOL = .01, 1.e-10
GROUPS = dict(main=source.STARTS,
              no_expansion=tuple(d for d in source.STARTS if d not in source.BREAKS),
              appendix=source.MISSING[:2])


def signature():
    spec = read(REG)
    ref = read(source.PUBLIC)
    source.verify(ref)
    require(spec['id']==794 and spec['basis']==[741,749,750,753,754]
            and spec['source']==ref['private_sha'] and spec['stock_band']==BAND
            and spec['check_tolerance']==TOL and spec['status'].startswith('Retrospective')
            and spec['windows']==dict(main=16,appendix=2,missing=2,expansion=4)
            and len(GROUPS['no_expansion'])==12 and len(source.MISSING)==4,
            'Registered #754 coverage, inventory tolerance and rounding')
    return canonical(fingerprints(FILES))


def intervals(x):
    v = np.asarray(x,dtype=float)
    require(v.shape==(2,3) and np.isfinite(v).all() and (v[0]>0).all()
            and (v[0]<=v[1]).all(),'Three positive endpoints, each ordered')
    return v


def bridge(boxes):
    """Q first, R second. SS/ST use steel prior output, TS/TT use table prior."""
    require(set(boxes)==set(source.CELLS),'All four #754 source cells')
    cells = {k:np.asarray(boxes[k],dtype=float) for k in source.CELLS}
    for a in cells.values():
        require(a.shape==(3,6) and a[0,0]==1. and np.isfinite(a).all() and (a[1]>0).all()
                and (a[1]<a[0]).all() and (a[0]<a[2]).all()
                and np.max(abs(a[1]+a[2]-2*a[0]))<=TOL,'Printed centers and original widths')
    ss,st,ts,tt = (cells[k] for k in ('SS','ST','TS','TT'))
    factor = ss[0,2]/ts[0,2]
    require(np.array_equal(ss[:,Q],st[:,Q]) and np.array_equal(ts[:,Q],tt[:,Q])
            and np.max(abs(ss[:,R]-factor*ts[:,R]))<=TOL
            and np.max(abs(st[:,R]-factor*tt[:,R]))<=TOL
            and np.ptp(tt[2]-tt[1])<=TOL,
            'Same quantities within source, one prior-output conversion for all stocks')
    return ss[1:,Q],tt[1:,Q],ss[1:,R],st[1:,R]


def production(s,t):
    """One source multiplier for three dates. Both series may err symmetrically."""
    sl,sh = intervals(s)
    tl,th = intervals(t)
    lower,upper = max(sl/th),min(sh/tl)
    return max(0.,(sqrt(lower)-sqrt(upper))/(sqrt(lower)+sqrt(upper)))


def inventory(s,t,output):
    """Minimum common per-source b. D_i is the difference in printed stocks."""
    sl,sh = intervals(s)
    tl,th = intervals(t)
    q = intervals(output)[1]
    lo,hi = sl-th,sh-tl
    # Two sources each permit b*Q. Bounds include the full two-month span.
    return max(max(0.,lo[j]-hi[i],lo[i]-hi[j])/(2*sum(q[i+1:j+1]))
               for i,j in combinations(range(3),2))


def _minimum(ok):
    if ok(0.):
        return 0.
    lo,hi = 0.,1.
    while not ok(hi):
        hi *= 2
        require(np.isfinite(hi),'Finite bracket')
    for _ in range(70):
        mid = (lo+hi)/2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def cross_products(s,t):
    """Independent inversion with pairwise products, no endpoint ratios."""
    sl,sh = intervals(s)
    tl,th = intervals(t)
    def possible(e):
        return all((1-e)**2*sl[i]*tl[j] <= (1+e)**2*sh[j]*th[i]
                   for i,j in product(range(3),repeat=2))
    return _minimum(possible)


def forward(s,t,output):
    """Propagate reachable stock differences, keeping one middle endpoint."""
    sl,sh = intervals(s)
    tl,th = intervals(t)
    q = intervals(output)[1]
    def possible(b):
        left,right = sl[0]-th[0],sh[0]-tl[0]
        for j in (1,2):
            radius = 2*b*q[j]
            left = max(left-radius,sl[j]-th[j])
            right = min(right+radius,sh[j]-tl[j])
            if left>right:
                return False
        return True
    return _minimum(possible)


def collect(lab,edition):
    folder = lab/'cross754'
    path = folder/('details'+edition+'.json')
    ref = read(source.PUBLIC)
    evidence = read(path)
    require(read(folder/('summary'+edition+'.json'))==ref and canonical(evidence)==ref['private_sha']
            and set(evidence)==set(ref['rows'])|set(ref['appendix']),'Original signed #754 ledgers')
    issues = source.c.buyer.registration()['reports']
    coverage = {}
    for item in issues:
        dates = months(item['first'],item['last'])
        for d in dates[1:-1]:
            coverage[d] = max(coverage.get(d,''),item['cover'])
    require(set(coverage).isdisjoint(source.MISSING[2:]),'Do not replace missing observations')
    result = {}
    for day,entry in evidence.items():
        require(coverage[day]==entry['version'],'Latest report covering all three historical endpoints')
        qs,qt,rs,rt = bridge(entry['boxes'])
        if edition=='A':
            e,b = production(qs,qt),inventory(rs,rt,qs)
        else:
            e,b = cross_products(qs,qt),forward(rs,rt,qs)
        result[day] = dict(production=float(e),inventory=float(b),excess=max(0.,float(b)-BAND))
    return result


def aggregate(records):
    result = {}
    for k,dates in GROUPS.items():
        group = {}
        for label,base in (('production',0.),('inventory',BAND),('excess',0.)):
            values = np.array([records[d][label] for d in dates])
            require(np.isfinite(values).all() and min(values)>=0.,'Nonnegative finite discrepancies')
            group[label] = dict(above=int((values>base+TOL).sum()),
                                pct=[round(100*float(x),3) for x in
                                     (values.min(),np.median(values),values.max())])
        result[k] = dict(windows=len(dates),**group)
    return result


def verify(body):
    require(set(body)=={'id','source','private','groups','fingerprint'} and body['id']==794
            and body['source']==signature() and body['fingerprint']==canonical(
                {k:v for k,v in body.items() if k!='fingerprint'}) and tuple(body['groups'])==tuple(GROUPS)
            and len(body['private'])==64 and set(body['private'])<=set('0123456789abcdef'),
            'Signed summary only')
    for k,group in body['groups'].items():
        n = len(GROUPS[k])
        require(set(group)=={'windows','production','inventory','excess'} and group['windows']==n,
                'Fixed windows')
        for name in ('production','inventory','excess'):
            entry = group[name]
            v = entry['pct']
            require(set(entry)=={'above','pct'} and type(entry['above']) is int and entry['above']==n
                    and len(v)==3 and all(type(x) is float and np.isfinite(x) and round(x,3)==x for x in v)
                    and 0<=v[0]<=v[1]<=v[2],'Counts and ordered percentages')
            if k=='no_expansion':
                parent = body['groups']['main'][name]
                require(parent['pct'][0]<=v[0]<=v[2]<=parent['pct'][2]
                        and 0<=parent['above']-entry['above']<=4,'Subset of main windows')
        require(0.<group['production']['pct'][0] and group['production']['pct'][2]<100.
                and group['inventory']['pct'][0]>100*BAND and
                group['inventory']['above']==group['excess']['above'],'Same stock threshold')
        for v,w in zip(group['inventory']['pct'],group['excess']['pct'],strict=True):
            require(abs(w-max(0.,v-100*BAND))<=.001+TOL,'Per-source excess in percentage points')
    return body['fingerprint']


def run(lab,publish=False):
    lab = lab.resolve()
    require(not lab.is_relative_to(ROOT),'Private #754 laboratory')
    sig = signature()
    a,b = (collect(lab,e) for e in ('A','B'))
    require(a.keys()==b.keys() and all(abs(v-b[d][k])<=TOL for d,r in a.items() for k,v in r.items())
            and aggregate(a)==aggregate(b) and signature()==sig,'Two methods and signed editions agree')
    details = dict(A=a,B=b)
    folder = lab/'chronology791'
    require(folder.resolve()==folder,'Dedicated external audit directory')
    f = folder/'measure794.json'
    require(f.resolve()==f,'Independent measurement record')
    if not f.exists():
        write_json(f,details)
    require(read(f)==details,'Preserved both numerical methods')
    values = dict(id=794,source=sig,private=canonical(details),groups=aggregate(a))
    body = dict(values,fingerprint=canonical(values))
    fingerprint = verify(body)
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if PUBLIC.exists():
        require(read(PUBLIC)==body,'Published aggregate reproduction')
    return fingerprint


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=Path)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Both signed editions before publication')
    print('Checked #794',run(args.lab,args.publish) if args.lab else verify(read(PUBLIC)))
