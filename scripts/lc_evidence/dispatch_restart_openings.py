"""Common hours and D pricing restrictions over all original March openings."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from . import dispatch_restart_hours as hours, dispatch_matched_revision as quotes
from . import dispatch_dual_marginal as dm
from .record import ROOT, VERIFY, require, fingerprints, read, write_json, digest

supply=hours.joint.supply
gate=supply.gate
REG=ROOT/'references/lc_evidence_dispatch_restart_openings_20261231.json'
PUBLIC=VERIFY/REG.name
TEST=ROOT/'tests/test_lc_dispatch_restart_openings.py'
FILES=list(dict.fromkeys([*hours.FILES,hours.PUBLIC,*dm.FILES,*quotes.FILES,quotes.PUBLIC,
                          Path(__file__).resolve(),REG,TEST]))
DATE='2026-03'
MARKS=quotes.MARKS


def signature():
    s=read(REG)
    require((s['id'],s['parents'],s['day'],s['pairs'],s['depth'],s['addresses'],
             s['limits'],s['support_width'],tuple(s['marks']),s['band'],s['identity'],s['tolerance'])==
            (1013,[607,770,997,1010,1012],DATE,8,2,512,[19,28],hours.TOL,MARKS,.01,1e-10,1e-8),
            'Same cohort and screen')
    hours.verify(read(hours.PUBLIC))
    quotes.verify(read(quotes.PUBLIC))
    return dm.canonical(fingerprints(FILES))


def inputs(lab,edition):
    _, _, display, _, _=gate.levels(lab,edition)
    zeta=supply.matched.pilot.quotes.archive(lab,edition)[1]
    targets={k:np.array([zeta[day][k][0] for day in gate.paths.TREE]) for k in MARKS}
    truth=targets['close'][:,:4]
    quotes.same(targets['settle'][:,:3],truth[:,:3])
    quotes.same(np.sign(truth[:,:3]),np.array([[-1.]*3,[1.]*3]))
    source=lab/'buffer770'/f'nodes{edition}.npz'
    require(digest(source)==read(dm.pre.PUBLIC)['private_sha'],'Signed #770 chronology')
    with np.load(source,allow_pickle=False) as f:
        fields={k:f[k] for k in ('day','pair','target_layer','input_seals')}
    seen=[]
    for i,(date,k,j,t,(x,v),seal,_,key) in enumerate(dm.original(lab.parent.parent,edition)):
        require((date,k,j,dm.canonical(seal))==tuple(fields[s][i] for s in fields)
                and j==key['layer'],'Address')
        if date!=DATE:
            continue
        require(j==2,'Continuous target')
        t.s=x[0][0].copy()
        with dm.pre.legacy.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
            d=supply.collect(t,x,v,display,truth)
            # As in #997, embed D with zero buyer balances. Do not optimize this extension.
            ext=supply.RUN.frozen.model
            replay=supply.matched.pilot.replay
            books=replay.books(ext.Dual(t),ext.extend(v),key,DATE,True)
            z=[t.allocation(a,b) for a,b in zip(x,v,strict=True)]
            terms,phys=quotes.history(z,t.m.p,books)
            quotes.same(terms[:,:,0],terms[:,:,1:].sum(axis=2))
        seen.append(k)
        yield k,{'original_'+name:np.asarray(item) for name,item in d.items()},phys,terms,targets
    require(seen==list(range(8)) and i==175,'Entire historical input stream')

def bounds(job):
    k,source,cum,line=job
    b,c=[supply.read_case(source,'original',j) for j in (1,2)]
    a=hours.structure(b,c)
    frame,n=hours.tree(a,b,c,cum)
    z=hours.summarize(a,b,frame,n,line)
    # Discard control vectors after checking the route bound. The complement of
    # outer is excluded, whereas outer minus inner is left undetermined.
    keep=[(l,r,p,s) for l,r,_,p,w,s,x,err in frame]
    return k,z,keep


def maximum(regions,i):
    # Each leaf is valid on the closed segment. Use [left,right), last closed,
    # so neither full addresses nor windows are repeated at split points.
    counts={}
    for group in regions:
        prev=19.
        for row in group:
            lo,hi=row[:2]
            require(prev==lo and hi>lo,'Adjacent segments')
            prev=hi
            n=int(np.count_nonzero(row[i]))
            for t,sign in ((lo,1),(hi,-1)):
                counts.setdefault(t,np.zeros(2,dtype=int))
                counts[t]+=sign*np.array([n,int(n>0)])
        require(prev==28.,'Whole horizon')
    path=np.cumsum([counts[k] for k in sorted(counts)],axis=0)
    require((path[-1]==0).all() and (path>=0).all(),'Endpoint count')
    return path.max(0).tolist()


def masks(phys,parts,targets,bounds_s):
    require(phys.shape==(64,6) and parts.shape==(64,4,4),'Physical and same-contract rows')
    signs=np.sign(phys[:,[0,2,3,5]])==np.array([-1,-1,1,1])
    stock=np.exp(phys[:,[2,5]])
    within=((stock>=bounds_s[:,0])&(stock<=bounds_s[:,1])).all(1)
    dp=phys[:,[0,3]]
    target=targets['close'][:,0]
    price=(abs(dp-target)<=.01).all(1)
    paired=signs.all(1)
    out=dict(price=signs[:,[0,2]].all(1),stock=signs[:,[1,3]].all(1),both=paired,
             spot_stock_band=paired & price & within)
    for mark in MARKS:
        truth=targets[mark][:,4:6].ravel()
        gap=truth-parts[:,:,0]
        delta=gap[:,1]+gap[:,2]
        out[mark+'_up']=paired&(delta>.02)
        out[mark+'_down']=paired&(delta<-.02)
        out[mark+'_april']=paired&(abs(delta)<=.02)
        out[mark+'_all']=paired&(abs(gap)<=.01).all(1)
    return out


def once(rows,mask,i):
    results=[]
    for window,m in zip(rows,mask,strict=True):
        live=np.any(np.array([r[i] for r in window]),axis=0)
        counts={k:int((v&live).sum()) for k,v in m.items()}
        results.append(dict(total=int(live.sum()),**counts))
    top,roots=maximum(rows,i)
    return dict(by_root=[x['total'] for x in results],
                sum={k:sum(r[k] for r in results) for k in results[0]},
                common_addresses=top,common_roots=roots)


def combine(panels,mask):
    require([k for k,z,q in panels]==list(range(8)) and len(mask)==8,'All openings')
    rows=[q for _,z,q in panels]
    info=[z for k,z,q in panels if z['possible']]
    inner=once(rows,mask,3)
    outer=once(rows,mask,2)
    for k,z,q in panels:
        require((z['supported'],z['possible'])==(inner['by_root'][k],outer['by_root'][k]),
                'Parent counts')
    separate=sum(z['possible'] for z in info if z['relative_negative'] and all(z['separate']))
    return dict(inner=inner,outer=outer,separated=separate,
                unresolved=outer['sum']['total']-inner['sum']['total'],
                all_fixed={k:sum(int(x[k].sum()) for x in mask) for k in mask[0]})


def examine(lab,edition,workers):
    cum,line=hours.observation(lab,edition)
    mask=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks=[]
        for k,data,phys,terms,targets in inputs(lab,edition):
            sb=np.stack([data[f'original_{j}_sband'] for j in (1,2)])
            mask.append(masks(phys,terms,targets,sb))
            tasks.append(pool.submit(bounds,(k,data,cum,line)))
        results=[t.result() for t in tasks]
    require(results[0][1]==read(hours.PUBLIC)['result'],'Same first opening')
    return combine(results,mask)


def verify(data):
    require(data['id']==1013 and data['code']==signature(),'Signed comparison')
    r=data['results']
    for key in ('inner','outer'):
        t=r[key]
        v=t['sum']
        require(len(t['by_root'])==8 and all(0<=x<=64 for x in t['by_root']) and
                sum(t['by_root'])==v['total'] and
                0<=v['spot_stock_band']<=v['both']<=min(v['price'],v['stock']) and
                max(v['price'],v['stock'])<=v['total'] and
                0<=t['common_roots']<=sum(x>0 for x in t['by_root']) and
                t['common_roots']<=t['common_addresses']<=v['total'],'Address agreement')
        for mark in MARKS:
            require(v[mark+'_up']==v['both'] and
                    v[mark+'_down']==v[mark+'_april']==v[mark+'_all']==0,
                    'Net upward revision conditional on both signs')
    x,y=r['inner'],r['outer']
    require(r['unresolved']==y['sum']['total']-x['sum']['total']>0 and
            x['common_addresses']<=y['common_addresses'] and x['common_roots']<=y['common_roots']
            and all(a<=b for a,b in zip(x['by_root'],y['by_root'],strict=True)) and
            all(0<=x['sum'][k]<=y['sum'][k]<=v<=512 for k,v in r['all_fixed'].items()) and
            0<x['sum']['both']==y['sum']['both'] and r['all_fixed']['spot_stock_band']==0
            and r['separated']==y['sum']['total'],'No deletion or promotion')
    return True


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--workers',type=int,choices=range(1,9),default=1)
    parser.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    if args.lab:
        src=signature()
        result=examine(args.lab,'A',args.workers)
        require(result==examine(args.lab,'B',args.workers),'Both original input archives')
        out=dict(id=1013,code=src,results=result)
    else:
        out=read(PUBLIC)
    verify(out)
    if args.publish:
        require(args.lab and not PUBLIC.exists(),'Only new summaries')
        write_json(PUBLIC,out)
    require(out==read(PUBLIC),'No result drift')
    print('1013 verified')
