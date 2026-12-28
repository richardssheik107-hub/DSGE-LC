"""#711. Conditional activation at observed growth, priced on the original plant."""
import argparse
from pathlib import Path
import numpy as np
from . import (dispatch_headroom_release as ref, dispatch_utilization_cells as cells,
               dispatch_utilization_opt as opt, dispatch_utilization_cost as cost)
from .record import ROOT, read, write_json, require, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_utilization_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_utilization_20261228.json'
FILES=list(dict.fromkeys([*ref.FILES,ref.PUBLIC,*cells.FILES,*opt.FILES,*cost.FILES,REG,Path(__file__).resolve()]))
old=ref.old
digest=old.actual.scale.reserve.carry.advance.hash_object
ROUTES=old.ROUTES
TERMS=('own','toll','operating','current','future','rents','residual','total')
METRICS=('change','upward','at_floor','at_cap','increase','increase_q','slack','original_floor')
TOL=1.e-8


def signature():
    return digest(fingerprints(FILES))


def primitive(y):
    d=dict(y)
    for key in ('K','future0'):
        require(np.array_equal(y[key],np.broadcast_to(y[key][:,:1],y[key].shape)),key+' common across lines')
        d[key]=y[key][:,:1]
    for key in ('u','scale','eta','chi','r0','mu','b','toll_slope'):
        require(np.all(y[key]==y[key][0,0]),key+' common input')
        d[key]=float(y[key][0,0])
    return d


def compare(y):
    orig=opt.solve(dict(y,target=y['q']))
    z=opt.solve(y)
    require(np.all(orig['feasible']) and np.all(z['feasible']) and np.all(y['batch_ok']==1),
            'Complete batch support as registered in #709')
    star=z['a_star']
    terms=cost.parts(primitive(y),star)
    value=y['P']*y['prev_q']
    require(np.all(value>0.) and np.all(terms['total']/value>=-TOL),'Convex support and units')
    change=(star-y['a'])/y['K']
    upper=y['u']*y['own_share']*y['a']
    values=[terms[k]/value for k in TERMS]
    values.extend((change,np.maximum(0.,change),star==z['lower'],star==y['K'],change>TOL,
                   y['target']>y['q']+TOL,(upper-y['q'])/y['prev_q'],y['target']>upper+TOL))
    errors=dict(replay=np.max(abs(orig['a_star']-y['a'])),original=np.max(abs(z['old_residual'])),
                entry=np.max(abs(z['old_entry_error'])),kkt=np.max(z['kkt']),base_kkt=np.max(orig['kkt']))
    require(max(errors.values())<=TOL,'Original activity replay and both optima '+str(errors))
    return np.stack(values,axis=-1),y['tail_ok'][:,0],errors


def group(items):
    # Equal dates, then equal histories. Do not overweight the deeper March tree.
    result=np.mean([x.mean(axis=0) for x,_ in items],axis=0)
    tails=[x.mean() for _,x in items]
    return dict(n=len(items),tail=float(np.mean(tails)),tail_months=sum(int(x>0) for x in tails),
                lines={k:dict(zip(TERMS+METRICS,map(float,v),strict=True)) for k,v in zip(ROUTES,result,strict=True)},
                gap={key:float(result[:,i].sum()) for i,key in enumerate(TERMS)})


def project(base,root):
    stamp=signature()
    ref.verify(read(ref.PUBLIC))
    require(tuple(cells.ROUTES)==tuple(ROUTES),'Native order')
    growth=old.actual.observed(base)
    src=old.paired.prior.prior
    seq=src.generate(base,root,'i1_near','B',0,1)
    months=[]
    errs={}
    n=0
    for i,day in enumerate(old.actual.DAYS):
        parts=[]
        for k in range(8):
            d,index,j,t,(x,v),seal=next(seq)
            require((d,index)==(day,k) and seal['arm']=='both','Frozen history')
            with src.market.model.installed(t,'both'):
                value,tail,gaps=compare(cells.cells(t,x,v,j,growth[i]))
            parts.append((value,tail))
            for key,val in gaps.items():
                errs[key]=max(errs.get(key,0.),float(val))
            n+=len(value)
        months.append(tuple(np.concatenate(a) for a in zip(*parts,strict=True)))
        print('conditional activation',i+1,n,errs,flush=True)
    require(next(seq,None) is None,'All dates')
    data=dict(id=711,source=stamp,targets=n,errors=errs,all=group(months),
              events={d:group([months[old.actual.DAYS.index(d)]]) for d in ref.DATES})
    verify(data)
    return data


def verify(data):
    bound=read(ref.PUBLIC)
    require(bound['id']==709 and bound['source']==ref.signature() and data['source']==signature() and
            data['id']==read(REG)['id']==711 and read(REG)['tol']==TOL and data['targets']==1856 and
            set(data['errors'])=={'replay','original','entry','kkt','base_kkt'} and
            all(0.<=x<=TOL for x in data['errors'].values()) and set(data['events'])==set(ref.DATES),
            'Registered objectives, universe, checks and programs')
    center=bound['cases']['center']
    for date,panel in {'all':data['all'],**data['events']}.items():
        b=center['all'] if date=='all' else center['events'][date]
        tail=b['tail']['tests']['active']
        require(b['batch']['tests']['active']['mass']==1. and abs(panel['tail']-tail['mass'])<=1.e-12 and
                panel['tail_months']==tail['any'] and set(panel['lines'])==set(ROUTES) and
                panel['n']==(22 if date=='all' else 1) and set(panel['gap'])==set(TERMS),'Support across histories')
        for v in panel['lines'].values():
            require(set(v)==set(TERMS+METRICS) and all(np.isfinite(list(v.values()))) and
                    abs(sum(v[k] for k in TERMS[:-1])-v['total'])<1.e-12 and
                    all(v[k]>=-TOL for k in TERMS if k!='residual') and
                    all(0.<=v[k]<=1. for k in METRICS if k not in ('change','slack')) and
                    -1.<=v['change']<=v['upward']+TOL and v['slack']>=-TOL,'Decomposition by line')
        for key in TERMS:
            require(abs(sum(v[key] for v in panel['lines'].values())-panel['gap'][key])<1.e-12,
                    'Plant total')
    return digest(data)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
