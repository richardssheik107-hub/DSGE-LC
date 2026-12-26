"""#485b. Refine only the open historical-composition screens of #485."""
import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from . import delivery_movement as m
from .record import (ROOT,VERIFY,read,rows,digest,fingerprints,check_hashes,require,
                     finish,private_directory,write_json)

DOC = ROOT/'references/lc_evidence_delivery_refinement_20261226.json'
require(digest(DOC,True)=='83a6ced284e02159c1f71bf9294c17ca8a9d479c3a019056acef8f434e0b3855',
        'Refinement design changed')
OUT,P=VERIFY/DOC.name,read(DOC)
FILES=[*m.FILES,m.OUT,DOC,Path(__file__).resolve(),Path(__file__).with_name('delivery_refinement_check.py')]
LIMIT=P['limits']
EPS=LIMIT['minimum_dual']
TOL=LIMIT['probability']
TYPES=P['conditions']


def regime(c,rule):
    if rule=='box':
        return replace(c,limit=1.)
    if rule=='speed':
        return replace(c,lower=np.zeros(4),upper=np.ones(4))
    require(rule=='both','Two original restrictions')
    return c


def optimize(A,b,c):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        return linprog(c,A_ub=A,b_ub=b,method='highs-ds',bounds=(0.,None),options={
            'threads':1,'primal_feasibility_tolerance':1.e-10,'dual_feasibility_tolerance':1.e-10})


def rate_support(task):
    """Each late survival coefficient is bounded using only the historical inequalities."""
    A,b=task.conditions()
    duals=[]
    edges=[]
    for sign in (1.,-1.):
        row=[]
        for j in range(8):
            c=np.eye(16)[8+j]*sign
            result=optimize(A,b,c)
            require(result.success,'Originally feasible history')
            v=np.minimum(0.,result.ineqlin.marginals)
            value=float(b@v-np.maximum(v@A-c,0.).sum())-LIMIT['deduction']
            duals.append(v.tolist())
            row.append(max(0.,value) if sign>0 else min(1.,-value))
        edges.append(row)
    require(np.all(np.array(edges[0])<=edges[1]),'Rate intervals')
    return np.array(edges),duals


def initial(task,c,rate):
    # In each month no coordinate moves faster than the TV distance.
    elapsed=np.arange(1-c.skip,len(task.low)+1-c.skip)[:,None]
    lower=np.maximum(c.lower,c.anchor-elapsed*c.limit)
    upper=np.minimum(c.upper,c.anchor+elapsed*c.limit)
    return np.stack([np.r_[u,w.ravel()] for u,w in zip(rate,(lower,upper),strict=True)])


def build(p,c,box):
    """Tighter product inequalities on actual historical share and retention supports."""
    n=len(p.low)
    A,b,_=m.build(p,c,box[:,:8])
    S,W,Z,delta=p.layout()
    R=S[8:].reshape(4,2,-1)
    vectors=[]
    targets=[]
    def add(M,k):
        vectors.append(M.reshape(-1,len(delta))[:,:-1])
        targets.append(np.broadcast_to(k,M.shape[:-1]).ravel())
    ranges=box[:,8:].reshape(2,n,4)
    curves=box[:,:8].reshape(2,4,2)
    # Share times a conditional retention rate over a true rectangular box.
    for i,j in product((0,1),repeat=2):
        sign=1. if i!=j else -1.
        f,g=ranges[i],curves[j]
        add(sign*(Z-W[:,:,None,:]*g[:,:,None]-f[:,:,None,None]*R),-sign*f[:,:,None]*g)
    # Nonnegative exit categories can never carry more (less) than the same
    # upper (lower) production share times their respective conditional rates.
    for sign,f in zip((-1.,1.),ranges,strict=True):
        add(sign*W,sign*f)
        add(sign*(W-Z[:,:,0]+f[:,:,None]*R[:,0]),sign*f)
        add(sign*(Z[:,:,0]-Z[:,:,1]-f[:,:,None]*(R[:,0]-R[:,1])),0.)
        add(sign*(Z[:,:,1]-f[:,:,None]*R[:,1]),0.)
    M=np.zeros((sum(len(z) for z in vectors)+1,A.shape[1]))
    M[:-1,:len(delta)-1]=np.vstack(vectors)
    M[-1,-1]=1.
    return np.vstack((A,M)),np.r_[b,np.concatenate(targets),c.limit]


def relaxed(M,b):
    # Nonnegative common slack gives a bounded dual on rows of mixed scale.
    A=np.c_[M,-np.ones(len(M))]
    result=optimize(A,b,np.eye(1,A.shape[1],A.shape[1]-1).ravel())
    require(result.success,'Auxiliary separation LP')
    dual=np.minimum(result.ineqlin.marginals,0.)
    # All entries of an actual product witness can be chosen in [0,1].
    # Round-off on the dual column signs is charged at that unit bound.
    value=float(dual@b-np.maximum(dual@M,0.).sum())-LIMIT['deduction']
    proof=dict(kind='negative',margin=value,dual=dual.tolist()) if value>EPS else None
    return result.x[:-1],proof


def allowable(p,c,w):
    if w and m.feasible(p,c,w) and m.tv(np.array(w['weights']),c)<=c.limit+1.e-10:
        return w
    return None


def fixed_attempts(p,c,x):
    """Search for actual allocations. A failed search never certifies rejection."""
    n=len(p.low)
    w=x[16:16+4*n].reshape(n,4)
    r=x[:16]
    for _ in range(LIMIT['alternations']):
        previous=w.copy()
        for test in ('w','r'):
            kwargs={'fix_share':w} if test=='w' else {'fix_rate':r}
            M,b,_=m.build(p,c,m.START,**kwargs)
            result=optimize(M,b,np.eye(1,M.shape[1],M.shape[1]-1).ravel())
            if not result.success:
                continue
            okay=allowable(p,c,m.candidate(p,c,result.x))
            if okay:
                return okay
            if test=='w':
                r=result.x[:16]
            else:
                w=result.x[16:16+4*n].reshape(n,4)
        if max(abs(previous-w).ravel())<1.e-10:
            break
    return None


def solve(p,c,limits,prior=None,cap=None):
    count=0
    def visit(box,depth):
        nonlocal count
        if count>=(LIMIT['box_nodes'] if cap is None else cap):
            return dict(kind='open')
        count+=1
        A,b=build(p,c,box)
        x,dual=relaxed(A,b)
        if dual:
            return dual
        direct=allowable(p,c,m.candidate(p,c,x))
        if direct:
            return direct
        if depth in (0,2,5,10):
            witness=fixed_attempts(p,c,x)
            if witness:
                return witness
        if depth>=LIMIT['depth']:
            return dict(kind='open')
        n=len(p.low)
        rates=x[8:16].reshape(4,2)
        w=x[16:16+4*n].reshape(n,4)
        z=x[16+4*n:16+12*n].reshape(n,4,2)
        defect=abs(z-rates*w[:,:,None])
        if float(defect.max())<=1.e-10:
            return dict(kind='open')
        i,j,k=np.unravel_index(int(defect.argmax()),defect.shape)
        rate=int(2*j+k)
        weight=int(8+4*i+j)
        col=rate if depth%3 or n>3 else weight
        if box[1,col]-box[0,col]<1.e-9:
            col=rate if col==weight else weight
        if box[1,col]-box[0,col]<1.e-9:
            return dict(kind='open')
        left,right=box.copy(),box.copy()
        left[1,col]=right[0,col]=box[:,col].mean()
        first=visit(left,depth+1)
        if first['kind']=='possible':
            return first
        second=visit(right,depth+1)
        if second['kind']=='possible':
            return second
        if 'open' in (first['kind'],second['kind']):
            return dict(kind='open')
        return dict(kind='split',column=col,left=first,right=second)
    proof=allowable(p,c,prior) or visit(initial(p,c,limits),0)
    state=proof['kind'] if proof['kind'] in ('open','possible') else 'excluded'
    return state,proof,count


def load(study,v,prior_folder,directory):
    previous=m.validate(read(m.OUT))
    require(not directory.resolve().is_relative_to(ROOT) and read(directory/'audit.json')==previous,
            'Immutable #485 edition')
    main=rows(directory/'panels.csv',previous['local_sha256']['panels.csv'])
    require(m.summarize(main)==previous['cases'],'All prior statuses')
    tours,data,specs,_,lookup=m.samples(study,v,prior_folder)
    key=lambda z:tuple(z[x] for x in m.KEY)
    before={key(z):z['state'] for z in main}
    retained={key(z):z for z in main if z['state']=='open'}
    assignments={tuple(z[k] for k in m.KEY[:-1]):json.loads(z['proof']) for z in tours
                 if z['status']=='possible'}
    require(len(before)==15600 and len(retained)==54 and
            all(z['prior']=='possible' and z['scope']=='band' and z['range'] in ('core','wide')
                and z['h'] in ('3','4','5') for z in retained.values()),'Only unresolved screens')
    return before,retained,assignments,data,specs,lookup


def links(k,before):
    alternate={'custody':'legacy','legacy':'custody'}[k[5]]
    return dict(point=before[k[:2]+('matched',)+k[3:]],
                inventory=before[k[:5]+(alternate,)+k[6:]])


def classify(states):
    both,box,speed=[states[k] for k in TYPES]
    if 'excluded' in (box,speed):
        require(both!='possible','Intersection subset')
    if both=='possible':
        return 'admitted'
    if both=='open':
        return 'open'
    if box==speed=='excluded':
        return 'either_fails'
    if box=='excluded' and speed=='possible':
        return 'box_only'
    if box=='possible' and speed=='excluded':
        return 'speed_only'
    if box==speed=='possible':
        return 'combination'
    return 'incomplete'


def summarize(before,ledger):
    status=before.copy()
    reasons={}
    for z in ledger:
        k=tuple(z[x] for x in m.KEY)
        require(status[k]=='open' and k not in reasons and
                all(z[j]==v for j,v in links(k,before).items()),'Previous ambiguity and peers')
        status[k]=z['both']
        reasons[k]=classify(z)
    require(len(reasons)==54,'All original open comparisons')
    groups=[]
    for design,regime_name,h in product(m.e.KINDS,('core','wide'),range(3,6)):
        subset=[k for k in status if k[6:]==(design,str(h),regime_name)
                and before[k] in ('possible','excluded','open')]
        now=[status[k] for k in subset]
        why=[reasons[k] for k in subset if k in reasons]
        require(len(now)==68,'Every historical survivor')
        for k in subset:
            if status[k]=='possible':
                require(status[k[:7]+(str(h-1),regime_name)]!='excluded' and
                        status[k[:8]+('wide',)]!='excluded','Nested prefix tests')
        groups.append(dict(design=design,range=regime_name,h=h,
                           outcomes=[now.count(z) for z in ('possible','excluded','open')],
                           reasons=[why.count(z) for z in REASONS]))
    return groups


REASONS=('admitted','box_only','speed_only','either_fails','combination','incomplete','open')


def compute(study,v,prior_folder,directory):
    from . import delivery_refinement_check as verify
    before,retained,assignments,data,specs,lookup=load(study,v,prior_folder,directory)
    proofs,ledger=[],[]
    boxes={}
    for key,z in retained.items():
        task=m.problem(z,data,lookup)
        if key[:6] not in boxes:
            bb,duals=rate_support(task)
            checked=verify.support(task,duals)
            # Use the independently repriced bounds for every subproblem.
            require(np.max(abs(bb-checked))<1.e-9,'Independent rate brackets')
            boxes[key[:6]]=(checked,duals)
        limits,duals=boxes[key[:6]]
        tag=dict(zip(m.KEY,key))
        row=dict(**tag,**links(key,before))
        for mode in TYPES:
            c=regime(specs[key[6],key[-1]],mode)
            state,evidence,n=solve(task,c,limits,assignments[key[:-1]])
            stats=verify.confirm(task,c,limits,state,evidence)
            row[mode]=state
            proofs.append(dict(**tag,condition=mode,status=state,nodes=n,
                    stats=json.dumps(stats,allow_nan=False),support=json.dumps(duals,allow_nan=False),
                    proof=json.dumps(evidence,allow_nan=False)))
        ledger.append(row)
    result=dict(id='485b',sha256_lf=fingerprints(FILES),prior=len(before),refined=len(ledger),
                proofs=len(proofs),cases=summarize(before,ledger),
                control={k:[sum(z[k]==code for z in ledger) for code in
                        ('possible','excluded','open','failed_history','open_history')]
                         for k in ('point','inventory')})
    return result,{'audit_rows.csv':ledger,'certificates.csv':proofs}


def validate(r):
    check_hashes(r,FILES)
    previous=m.validate(read(m.OUT))
    require(set(r)=={'id','sha256_lf','prior','refined','proofs','cases','control','local_sha256'}
            and r['id']=='485b' and r['refined']==54 and r['proofs']==162
            and r['prior']==previous['records'] and set(r['local_sha256'])=={'audit_rows.csv','certificates.csv'}
            and all(len(bytes.fromhex(h))==32 for h in r['local_sha256'].values()),
            'Aggregate refined evidence')
    require(set(r['control'])=={'point','inventory'} and all(
            len(z)==5 and sum(z)==54 and all(type(k) is int and k>=0 for k in z)
            for z in r['control'].values()),'Control masks')
    earlier={(z['design'],z['range'],z['h']):z['outcomes'] for z in previous['cases']}
    count=0
    for z,k in zip(r['cases'],product(m.e.KINDS,('core','wide'),range(3,6)),strict=True):
        require(set(z)=={'design','range','h','outcomes','reasons'}
                and (z['design'],z['range'],z['h'])==k,'Public group')
        p,x,o=earlier[k]
        why=z['reasons']
        require(len(why)==len(REASONS) and all(type(i) is int and i>=0 for i in why) and
                sum(why)==o and z['outcomes']==[p+why[0],x+sum(why[1:-1]),why[-1]],
                'Do not change earlier decisions')
        count+=o
    require(count==r['refined'],'Every ambiguity')
    return r


def audit(study,prior_folders,directories,results):
    from . import delivery_refinement_check as verify
    report=validate(read(OUT))
    require(len({k.resolve() for k in results})==2,'Independent archives')
    for v,prior,source,dest in zip('AB',prior_folders,directories,results,strict=True):
        before,retained,_,data,specs,lookup=load(study,v,prior,source)
        require(not dest.resolve().is_relative_to(ROOT) and read(dest/'audit.json')==report,'Local signature')
        records,proofs=[rows(dest/k,report['local_sha256'][k]) for k in ('audit_rows.csv','certificates.csv')]
        require(summarize(before,records)==report['cases'] and len(proofs)==162,'All proofs referenced')
        tags={tuple(z[j] for j in m.KEY):z for z in records}
        todo=set(product(retained,TYPES))
        for z in proofs:
            key=tuple(z[j] for j in m.KEY)
            mode=z['condition']
            todo.remove((key,mode))
            task=m.problem(z,data,lookup)
            c=regime(specs[key[6],key[-1]],mode)
            limits=verify.support(task,json.loads(z['support']))
            require(tags[key][mode]==z['status'] and
                    verify.confirm(task,c,limits,z['status'],json.loads(z['proof']))==json.loads(z['stats']),
                    'Archived witness and case match')
        require(not todo,'No missing refinement')
    return dict(checked=report['proofs'],private=True)


def run(study,v,prior_folder,directory,dest,match=None,publish=False):
    require(not dest.resolve().is_relative_to(ROOT) and (v=='B')==(match is not None)
            and (not publish or match is not None),'Independent private output directories')
    record,tables=compute(study,v,prior_folder,directory)
    result=validate(finish(private_directory(dest),record,tables))
    if match:
        require(not match.resolve().is_relative_to(ROOT) and match.resolve()!=dest.resolve() and
                read(match/'audit.json')==result and all(digest(match/k)==h for k,h in result['local_sha256'].items()),
                'Two matching refinement archives')
        if publish:
            if OUT.exists():
                require(read(OUT)==result,'Earlier evidence preserved')
            else:
                write_json(OUT,result)
    print(v,'verified',result['proofs'])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for arg in ('study','prior','directory','dest'):
        cli.add_argument('--'+arg,type=Path,required=True)
    cli.add_argument('--version',choices=('A','B'),required=True)
    cli.add_argument('--match',type=Path)
    cli.add_argument('--public',action='store_true')
    a=cli.parse_args()
    run(a.study,a.version,a.prior,a.directory,a.dest,a.match,a.public)
