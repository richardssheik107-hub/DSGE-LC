"""#485. Minimum changes in unobserved composition required for continuation.

All assignments are private feasibility witnesses only. The LP certifies a lower
bound. A nonlinear feasibility claim always requires direct cohort replay.
"""
import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import delivery_extension as e, delivery_extension_check as replay
from .record import (ROOT, VERIFY, digest, read, rows, mapped, months, require, fingerprints,
                     check_hashes, finish, private_directory,write_json)

DOC = ROOT/'references/lc_evidence_delivery_movement_20261226.json'
require(digest(DOC,True)=='94a5ec90cdaa3dc68c42949410bb6940b471c1608e570d35ec315f14428492fa',
        'Frozen #485 measurement rules')
P,OUT = read(DOC), VERIFY/DOC.name
FILES = [*e.FILES,e.OUT,DOC,Path(__file__).resolve(),Path(__file__).with_name('delivery_movement_check.py')]
LIMIT = P['limits']
EPS = LIMIT['movement']
RANGES = P['ranges']
START = np.stack([np.zeros(8),np.ones(8)])
KEY = (*e.KEY,'design','h','range')


@dataclass(frozen=True)
class Controls:
    anchor: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    limit: float
    skip: int


def controls(sample,prior,start,version,design,regime):
    """Separate known external June-July movement from subsequent unknown changes."""
    require(regime in RANGES and design in e.KINDS,'Movement design')
    proxy = design=='july_proxy'
    anchor = prior if proxy else sample[-1]
    if regime=='unrestricted':
        return Controls(anchor,np.zeros(4),np.ones(4),1.,int(proxy))
    rows0 = sample[start:] if regime=='core' else sample
    observed = np.abs(np.diff(sample,axis=0)).sum(1)/2
    limit = max(observed[version]) if regime=='core' else max(observed)
    # Fixed external July assignment can be held unchanged, never in the benchmark speed.
    available = np.vstack((rows0,anchor))
    return Controls(anchor,available.min(0),available.max(0),float(limit),int(proxy))


def archive(study,v,proxy):
    directory = study/'真实校准_20261225'
    pins = read(e.history.src.PIN['emp_routes'])['local_sha256']
    hist = rows(directory/('工艺'+v)/'routes.csv',pins['routes.csv'])[-24:]
    th = rows(directory/('工艺延后'+v)/'th_editions.csv',read(e.LATE)['local_sha256']['th_editions.csv'])
    th = mapped([z for z in th if z['report']=='th0828' and z['complete']=='True'],'month')
    dates = [z['month'] for z in hist]
    require(dates==months('2024-07','2026-06'),'All months including skipped inventory levels')
    production = np.array([[int(z[k+'_t']) for k in e.ROUTES] for z in hist])
    comparison = [[int(th[t][k]) for k in e.ROUTES] for t in dates]
    require(np.array_equal(production,comparison) and np.array_equal(production.sum(1),
                [int(z['total_t']) for z in hist]),'No seam discrepancy and no missing recycling')
    volumes = production/production.sum(1)[:,None]
    labels = []
    begin = dates.index('2025-10')
    for j in range(1,len(dates)):
        a,b = hist[j-1],hist[j]
        tag = ('year' if a['month'][:4]!=b['month'][:4] else 'split' if j==begin else
               'edition' if a['report']!=b['report'] else 'regular')
        labels.append(dict(origin=dates[j-1],destination=dates[j],type=tag,
                           regular_late=int(j>begin and tag=='regular'),
                           tv=float(abs(volumes[j]-volumes[j-1]).sum()/2)))
    valid = np.array([bool(z['regular_late']) for z in labels])
    require(valid.sum()==6 and [z['destination'] for z in labels if z['type']!='regular']==
            ['2025-01','2025-10','2026-01','2026-03'],'Distinct seams, no date compression')
    labels.append(dict(origin=dates[-1],destination='2026-07',type='external',regular_late=0,
                       tv=float(abs(proxy-volumes[-1]).sum()/2)))
    specs = {(design,g):controls(volumes,proxy,begin,valid,design,g)
             for design,g in product(e.KINDS,RANGES)}
    return specs,labels


def tv(w,limits):
    delta = np.diff(np.vstack([limits.anchor,w[limits.skip:]]),axis=0)
    return float(np.max(np.abs(delta).sum(1)/2,initial=0.))


def build(p,c,box,fix_rate=None,fix_share=None):
    """Replace the forward allowance by zero and constrain variation on exit atoms."""
    A,b,_ = p.outer(box,fix_rate=fix_rate,fix_share=fix_share)
    S,W,Z,_ = p.layout()
    R = S[8:].reshape(4,2,-1)
    # For a production lot w, these 12 probabilities are quantities sold by
    # the first close, between the closes, and still held at the second close.
    age = np.stack([W-Z[:,:,0],Z[:,:,0]-Z[:,:,1],Z[:,:,1]],axis=2)
    start = c.anchor[:,None,None]*np.stack([-R[:,0],R[:,0]-R[:,1],R[:,1]],axis=1)
    intercept = np.zeros((4,3))
    intercept[:,0] = c.anchor
    take = age[c.skip:]
    k = len(take)
    original = A.shape[1]-1
    # Additional variables bound the positive part of changes per route and age.
    # For exact products the exit fractions are constant across all new cohorts,
    # so this lifted total variation equals that of the four route weights.
    M = np.zeros((len(A)+8*len(W)+13*k,original+12*k+1))
    b0 = np.zeros(len(M))
    M[:len(A),:original] = A[:,:-1]
    b0[:len(A)] = b
    i = len(A)
    for sign,limit in [(1.,c.upper),(-1.,c.lower)]:
        end = i+4*len(W)
        M[i:end,:original] = sign*W[:,:,:-1].reshape(-1,original)
        b0[i:end] = sign*np.tile(limit,len(W))
        i = end
    if k:
        diff = np.diff(np.concatenate((start[None],take)),axis=0)
        end = i+12*k
        M[i:end,:original] = diff[:,:,:,:-1].reshape(-1,original)
        M[i:end,original:-1] = -np.eye(k*12)
        b0[i:i+12] = intercept.ravel()
        M[end:,original:-1] = np.kron(np.eye(k),np.ones(12))
        M[end:,-1] = -1.
    return M,b0,np.ones(M.shape[1])


def feasible(p,c,proof):
    if not replay.witness(p,proof,False):
        return False
    w = np.array(proof['weights'])
    return bool(np.all(w>=c.lower-1.e-10) and np.all(w<=c.upper+1.e-10))


def candidate(p,c,x):
    solution = dict(kind='possible',rates=x[:16].tolist(),
                    weights=x[16:16+4*len(p.low)].reshape(-1,4).tolist())
    return solution if feasible(p,c,solution) else None


def solve(p,c,prior):
    """Retain a certified bracket. No local fit is used as an exclusion."""
    best,record = float('inf'),None
    leaves = 0
    def save(proof):
        nonlocal best,record
        if proof is not None and feasible(p,c,proof):
            score = tv(np.array(proof['weights']),c)
            if score<best:
                best,record = score,proof
    save(prior)
    anchor = np.tile(c.anchor,(len(p.low),1))
    fixed = e.fit(*p.outer(START,fix_share=anchor)[:2])
    if fixed.success:
        direct = candidate(p,c,fixed.x)
        if direct:
            direct['weights'] = anchor.tolist()
            save(direct)
    threshold = c.limit
    if best<=1.e-10:
        return dict(state='possible',lower=0.,upper=best,witness=record,bound=dict(kind='zero'),nodes=0)

    def visit(box,depth):
        nonlocal leaves
        if leaves>=LIMIT['nodes']:
            return 0.,dict(kind='zero')
        M,b,cap = build(p,c,box)
        leaves += 1
        result = e.fit(M,b)
        cert = e.corrected(M,b,cap,result)
        floor = 0. if cert is None else (float('inf') if cert['kind']=='empty' else cert['lower'])
        cert = cert or dict(kind='zero')
        if not result.success or floor>=best-EPS:
            return floor,cert
        save(candidate(p,c,result.x))
        n = len(p.low)
        rates = result.x[:16]
        weights = result.x[16:16+4*n].reshape(n,4)
        # Alternate two ordinary LPs to obtain actual product witnesses.
        for iteration in range(LIMIT['iterations']):
            before = best
            first = e.fit(*build(p,c,box,fix_share=weights)[:2])
            if first.success:
                save(candidate(p,c,first.x))
                rates = first.x[:16]
            if best<=floor+EPS:
                break
            second = e.fit(*build(p,c,box,fix_rate=rates)[:2])
            if second.success:
                save(candidate(p,c,second.x))
                weights = second.x[16:16+4*n].reshape(n,4)
            if not second.success or before<=best+EPS:
                break
        if (floor>=best-EPS or floor>threshold+EPS or depth>=LIMIT['depth']
                or leaves>=LIMIT['nodes'] or (threshold<1. and best<=threshold+1.e-10)):
            return floor,cert
        w = result.x[16:16+4*n].reshape(n,4)
        z = result.x[16+4*n:16+12*n].reshape(n,4,2)
        gap = np.abs(z-result.x[8:16].reshape(4,2)*w[:,:,None]).max(axis=0).ravel()
        j = int(np.argmax(gap))
        if gap[j]<=1.e-10 or box[1,j]-box[0,j]<1.e-10:
            return floor,cert
        left,right = box.copy(),box.copy()
        left[1,j] = right[0,j] = box[:,j].mean()
        lv,lc = visit(left,depth+1)
        if floor>=best-EPS or leaves>=LIMIT['nodes'] or lv<=floor:
            return floor,cert
        rv,rc = visit(right,depth+1)
        if min(lv,rv)>floor:
            return min(lv,rv),dict(kind='partition',column=j,left=lc,right=rc)
        return floor,cert
    lb,cert = visit(START,0)
    require(lb<=best+EPS and not (np.isinf(lb) and record),'Certificate contradicts witness')
    state = ('excluded' if lb>threshold+EPS else 'possible' if best<=threshold+1.e-10 else 'open')
    return dict(state=state,lower=lb if np.isfinite(lb) else None,
                upper=best if np.isfinite(best) else None,witness=record,bound=cert,nodes=leaves)

def samples(study,v,base):
    result = e.validate(read(e.OUT))
    require(not base.resolve().is_relative_to(ROOT) and read(base/'audit.json')==result,
            'Prior historical and prefix certificates')
    directory = rows(base/'bounds.csv',result['local_sha256']['bounds.csv'])
    data,_ = e.releases(study,v)
    specs,labels = archive(study,v,data.proxy)
    lookup = {k:(a,bands) for k,a,bands,_,_ in e.history.cases(study,v)}
    require(len(lookup)==104,'Past rate sets')
    return directory,data,specs,labels,lookup


def problem(z,data,lookup):
    k = e.key(z)
    a,band = lookup[k[:5]]
    return e.Task(a,band[k[-1]],*k[3:5],*data.for_prefix(int(z['h']),k[2]),
                  data.proxy if z['design']=='july_proxy' else None)


def small_range(items):
    if len(items)<8:
        return []
    return [int(np.floor(1000*min(items)))/10,int(np.ceil(1000*max(items)))/10]


def summarize(ledger):
    index = {}
    groups = {}
    for z in ledger:
        k = e.key(z)+(z['design'],int(z['h']),z['range'])
        require(k not in index,'Unique history')
        index[k] = z
        groups.setdefault(k[6:],[]).append(z)
    require(len(index)==15600,'Every original test retained')
    cases = []
    for d,h,m in product(e.KINDS,range(1,6),RANGES):
        group = groups[d,h,m]
        require(len(group)==520,'Full domain cross product')
        selected = [z for z in group if z['prior']=='possible']
        counts = [sum(z['state']==state for z in selected) for state in ('possible','excluded','open')]
        nz = [z for z in selected if z['lower']!='' and float(z['lower'])>EPS]
        flat = [z for z in selected if z['upper']!='' and float(z['upper'])<=1.e-10]
        exact = sum(z['lower']!='' and z['upper']!='' and
                    float(z['upper'])-float(z['lower'])<=EPS for z in selected)
        for z in selected:
            k = e.key(z)+(d,h,m)
            if h>1:
                require(not (z['state']=='possible' and index[k[:7]+(h-1,m)]['state']=='excluded'),
                        'Shorter prefix also necessary')
            if m=='wide':
                require(not (z['state']=='excluded' and index[k[:8]+('core',)]['state']=='possible'),
                        'Historical range nesting')
        cases.append(dict(design=d,h=h,range=m,prior_failed=520-len(selected),outcomes=counts,
                          legacy_flat=sum(z['domain']=='legacy' for z in flat),
                          custody_flat=sum(z['domain']=='custody' for z in flat),
                          positive=len(nz),closed=exact,
                          lower_pct=small_range([float(z['lower']) for z in nz]),
                          upper_pct=small_range([float(z['upper']) for z in nz if z['upper']!=''])))
    return cases


def compute(study,v,base):
    from .delivery_movement_check import check
    prior,data,specs,labels,lookup = samples(study,v,base)
    ledger=[]
    proofs=[]
    processed=0
    for z in prior:
        active=z['status']=='possible'
        if active:
            p=problem(z,data,lookup)
            original=json.loads(z['proof'])
            replay.witness(p,original)
        for m in RANGES:
            tag = dict(zip(KEY,(*e.key(z),z['design'],int(z['h']),m)),prior=z['status'])
            if active:
                c=specs[z['design'],m]
                result=solve(p,c,original)
                qerr,dualerr=check(p,c,result)
                answer = dict(state=result['state'],nodes=result['nodes'],
                              lower='' if result['lower'] is None else result['lower'],
                              upper='' if result['upper'] is None else result['upper'])
                proofs.append(dict(**tag,tonnes=qerr,charge=dualerr,
                       proof=json.dumps(result,allow_nan=False,separators=(',',':'))))
                processed+=1
                if processed%150==0:
                    print('Checked',v,processed,flush=True)
            else:
                answer = dict(state=z['status'],nodes=0,lower='',upper='')
            ledger.append(dict(**tag,**answer))
    report=dict(id=485,sha256_lf=fingerprints(FILES),records=len(ledger),attempted=len(proofs),
                cases=summarize(ledger),history=dict(regular_late=6,annual=2,split=1,source=1,
                                                    full=23))
    return report,{'panels.csv':ledger,'moves.csv':labels,'proofs.csv':proofs}


def validate(r):
    check_hashes(r,FILES)
    baseline = e.validate(read(e.OUT))
    require(set(r)=={'id','sha256_lf','records','attempted','cases','history','local_sha256'}
            and r['id']==485 and r['records']==15600 and r['attempted']==3*baseline['attempted']
            and r['history']==dict(regular_late=6,annual=2,split=1,source=1,full=23)
            and set(r['local_sha256'])=={'panels.csv','moves.csv','proofs.csv'}
            and all(len(bytes.fromhex(k))==32 for k in r['local_sha256'].values()),'Restricted archive')
    count = 0
    seen = {}
    for row,(d,h,m) in zip(r['cases'],product(e.KINDS,range(1,6),RANGES),strict=True):
        require(set(row)=={'design','h','range','prior_failed','outcomes','legacy_flat','custody_flat',
                           'positive','closed','lower_pct','upper_pct'} and
                (row['design'],row['h'],row['range'])==(d,h,m),'Grouped comparisons')
        p,x,o = row['outcomes']
        n = p+x+o
        active = {z['domain']:z['outcomes'][3] for z in baseline['cases']
                  if z['h']==h and z['design']==d}
        require(all(type(q) is int and q>=0 for q in
                    (p,x,o,row['legacy_flat'],row['custody_flat'],row['positive'],row['closed']))
                and n==sum(active.values()) and row['prior_failed']==520-n
                and row['legacy_flat']<=active['legacy'] and row['custody_flat']<=active['custody']
                and row['legacy_flat']+row['custody_flat']<=p and row['closed']<=n and
                row['positive']+row['legacy_flat']+row['custody_flat']<=n,
                'Admitted history counts')
        for k in ('lower_pct','upper_pct'):
            s = row[k]
            require((s==[] and (row['positive']<8 or k=='upper_pct')) or
                    (len(s)==2 and 0<=s[0]<=s[1]<=100.1 and all(round(v,1)==v for v in s)
                     and row['positive']>=8),'No dated movements')
        if m=='wide':
            require(x<=sum(seen[d,h,'core'][1:]),'Broader observed transitions')
        if h>1:
            require(p<=n-seen[d,h-1,m][1],'Shorter necessary conditions')
        seen[d,h,m] = (p,x,o)
        count+=n
    require(count==r['attempted'],'All reports')
    return r


def run(study,v,base,dest,match=None,publish=False):
    require(not dest.resolve().is_relative_to(ROOT) and (v=='B')==(match is not None)
            and (not publish or match is not None),'Independent private runs')
    report,tables=compute(study,v,base)
    final=validate(finish(private_directory(dest),report,tables))
    if match:
        require(match.resolve()!=dest.resolve() and not match.resolve().is_relative_to(ROOT)
                and read(match/'audit.json')==final and all(digest(match/k)==h
                for k,h in final['local_sha256'].items()),'A/B evidence')
        if publish:
            if OUT.exists():
                require(read(OUT)==final,'Keep existing archive')
            else:
                write_json(OUT,final)
    print(v,'checked',final['attempted'],'movement screens')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('study','base','dest'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--version',choices=('A','B'),required=True)
    cli.add_argument('--match',type=Path)
    cli.add_argument('--public',action='store_true')
    a=cli.parse_args()
    run(a.study,a.version,a.base,a.dest,a.match,a.public)
