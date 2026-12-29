"""#763. Two inventory reports and one shared uncommitted stock, on original D batches."""
import argparse
from pathlib import Path
from warnings import catch_warnings,filterwarnings

import numpy as np
from scipy.optimize import OptimizeWarning
from . import dispatch_carry_cap as carry, dispatch_source_cross as cross
from .record import ROOT, read, require, write_json, fingerprints


REG=ROOT/'references/lc_evidence_dispatch_common_title_20261229.json'
PUBLIC=ROOT/'docs/validation'/REG.name
FILES=list(dict.fromkeys([*carry.FILES,carry.PUBLIC,*cross.FILES,cross.PUBLIC,REG,Path(__file__).resolve()]))
canonical=carry.canonical
DAYS=cross.STARTS
NAMES=('fixed_print','any_print','fixed_band','any_band')
CASES=((False,0.),(True,0.),(False,.01),(True,.01))


def signature():
    require(read(REG)['id']==763 and len(DAYS)==16 and cross.c.rights.B==.01,'Original windows')
    return canonical(fingerprints(FILES))


def ownership(day,r,other):
    """Read 3 days x 5 named stocks in the exact #752 and #760 address order."""
    ledger=cross.c.rights.accounts(cross.c.ref.prepare(other,other['prev_q'][:,:1]))
    n=carry.source.size(day)
    require(ledger.shape==(8*n,3,5),'Common addresses')
    free,earmark,client,held,stock=ledger.transpose(2,0,1)
    close=carry.source.close
    close(free+earmark+client+held,stock)
    close(earmark,client)
    def path(x,y,z):
        return (np.stack(np.broadcast_arrays(x[:,None],y[:,None],z),axis=-1)
                /r['Q0'][:,None,None]).reshape(-1,3)
    close(free,path(r['free0'],r['free'],r['free2']))
    close(stock,path(r['S0'],r['S'],r['S2']))
    close(held,path((r['picked']-(r['batch']-r['reserve'])/.75+r['held'])/.99,r['held'],r['held2']))
    close(earmark+client,path((r['batch']-r['reserve'])/(3.*.99),r['reserve'],r['reserve2']))
    require(min(earmark.ravel())>0. and min(held.ravel())>=0. and free.min()>=-1.e-10,
            'Strictly positive covered quantity')
    return ledger


def stock_intervals(levels,tol):
    """Return (i,j,L,U) for the level at 0 and all cumulative changes.

    For a fixed scale and reported holdings m, the latent printed stocks
    must lie in their boxes. The deviations m - scale*y start at zero
    and form a chain with bounded increments. Pairwise interval distances
    in this chain metric are necessary and sufficient for a common path.
    """
    _,lo,hi=np.array(levels,float)
    require(lo.shape==hi.shape==(6,) and (hi>=lo).all() and lo.min()>0. and tol in (0.,.01),
            'Printed positive stocks and volumes')
    a,b=lo[[2,3,5]],hi[[2,3,5]]
    e=tol*hi[[1,4]]
    rows=[(None,0,a[0],b[0])]
    for i,j in ((0,1),(1,2),(0,2)):
        err=sum(e[i:j])
        rows.extend(((i,j,a[j]-b[i]-err,b[j]-a[i]+err),))
    # The initial deviation is exactly zero, not an additional printed half-width.
    rows.extend((None,k,a[k]-sum(e[:k]),b[k]+sum(e[:k])) for k in (1,2))
    return rows


def matrix(ledger,intervals,floating):
    """One free stock history. Two unknown positive scales. Fixed inclusions per source."""
    I,L,C,H,_=ledger.T
    e=np.eye(10)
    c=e[-1]
    terms=list(-e[:9])
    if not floating:
        terms.extend((e[0]-I[0]*c,I[0]*c-e[0]))
    for k,table in enumerate(intervals):
        scale,lam,nu=e[3+k*3:6+k*3]
        terms.extend((lam-c,nu-c))
        m=e[:3]+L[:,None]*c+C[:,None]*lam+H[:,None]*nu
        for i,j,lo,hi in table:
            diff=m[j] if i is None else m[j]-m[i]
            terms.extend((lo*scale-diff,diff-hi*scale))
    return np.array(terms)


def case(ledger,boxes):
    result=np.zeros((4,len(ledger)),dtype=bool)
    with catch_warnings():
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        for i,(floating,band) in enumerate(CASES):
            limits=[stock_intervals(boxes[key],band) for key in ('SS','TT')]
            for j,entry in enumerate(ledger):
                result[i,j]=carry.pair.check(matrix(entry,limits,floating))
    require(np.all(result[0]<=result[1:]) and np.all(result[1:3]<=result[3]),'Nested relaxations')
    return result


def combined(rows,days):
    n=np.array([rows[d]['n'] for d in days])
    a=np.array([rows[d]['counts'] for d in days])
    return dict(total=len(days),addresses=int(sum(n)),windows=(a>0).sum(0).tolist(),
                counts=a.sum(0).tolist(),mass=(a/n[:,None]).mean(0).tolist())


def build(rows,seal):
    return dict(id=763,source=signature(),names=list(NAMES),rows=rows,private_sha=seal,
                breaks=list(cross.BREAKS),unmatched=list(cross.MISSING),
                all=combined(rows,DAYS),away=combined(rows,[d for d in DAYS if d not in cross.BREAKS]))


def verify(body):
    rows=body['rows']
    seal=body['private_sha']
    require(tuple(rows)==DAYS and len(seal)==64 and set(seal)<=set('0123456789abcdef'),'All source pairs')
    for d,v in rows.items():
        a,b,c,h=v['counts']
        require(set(v)=={'counts','n'} and v['n']==8*carry.source.size(d) and
                all(type(k) is int for k in (a,b,c,h)) and 0<=a<=min(b,c)<=max(b,c)<=h<=v['n'],
                'Four nested conditions')
    require(body==build(rows,seal),'Aggregate and original source')
    return canonical(body)


def run(lab,edition,publish):
    folder=lab/'title763'
    require(folder.resolve()==lab.resolve()/'title763' and not folder.resolve().is_relative_to(ROOT),
            'Private output')
    folder.mkdir(exist_ok=True)
    s=read(cross.PUBLIC)
    cross.verify(s)
    inputs=read(lab/'cross754'/f'details{edition}.json')
    require(canonical(inputs)==s['private_sha'],'Signed intervals')
    origin=lab/'absorption726'
    cross.c.ref.verify(read(origin/'summary.json'))
    rows={}
    private={}
    for (d,r),(day,_,arms) in zip(carry.source.load(lab,edition),cross.c.ref.src.load(origin),strict=True):
        require(day==d,'Same D panel')
        if d not in DAYS:
            continue
        ledger=ownership(day,r,arms['D'])
        mask=case(ledger,inputs[day]['boxes'])
        rows[d]=dict(n=len(ledger),counts=mask.sum(1).tolist())
        private[d]=mask.astype(int).tolist()
        print(d,rows[d]['counts'],flush=True)
    body=build(rows,canonical(private))
    seal=verify(body)
    for key,item in [('details',private),('summary',body)]:
        f=folder/f'{key}{edition}.json'
        if not f.exists():
            write_json(f,item)
        require(read(f)==item,'Local evidence unchanged')
        if edition=='B':
            require(read(folder/f'{key}A.json')==item,'Independent signed panels')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if PUBLIC.exists():
        require(read(PUBLIC)==body,'Aggregate unchanged')
    print(seal)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lab',type=Path)
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.lab)==bool(args.edition) and (not args.publish or args.edition=='B'),
            'Both private inputs or a portable check')
    if args.lab:
        run(**vars(args))
    else:
        print('Aggregates checked',verify(read(PUBLIC)))
