"""#662. Production headroom at unchanged shipments. No price or control optimization."""
import argparse
from pathlib import Path
import numpy as np
# Load the shared empirical factory before descending through the long audit chain.
from . import live_tree as _factory
from . import (dispatch_defer_joint as joint, dispatch_capacity_rows as rows,
               dispatch_capacity_bound as bound, dispatch_capacity_joint as bands)
from .record import ROOT, read, require, write_json, fingerprints, digest

REG=ROOT/'references/lc_evidence_dispatch_capacity_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_capacity_20261228.json'
FILES=list(dict.fromkeys([*joint.FILES,joint.PUBLIC,*rows.FILES,*bound.FILES,*bands.FILES,
                          REG, Path(__file__).resolve()]))
solve,trace=joint.solve,joint.trace
EPS=read(REG)['eps']
MODES=('base','safe','now','slot','open')


def signature():
    return joint.release.hash_object(fingerprints(FILES))


def panel(root):
    report=read(joint.PUBLIC)
    joint.verify(report)
    path=root/'joint661/panel.npz'
    require(read(path.parent/'receipt.json')==dict(digest=digest(path),report=report),'Paired responses')
    with np.load(path,allow_pickle=False) as f:
        data={k:[f[k+'_'+str(i)] for i in range(22)] for k in ('old','new','change','g','u','stock')}
    require(joint.impact(data['change'])==report['impact']
            and joint.eligibility(np.concatenate(data['g']),np.concatenate(data['u']))==report['eligibility'],
            'Original paired decisions')
    return data


def sources(base,root):
    cases=joint.release.review(root)
    require(joint.release.tally(cases)==read(joint.release.PUBLIC)['summary'],'All signed cases')
    return cases,solve.inputs.generate(base,root,solve.RULE,'B',0,1)


def by_branch(z,logs,truth,observed):
    units=z['scale']
    before=z['old']/units
    production=z['q']/units
    physical=(z['stock']-z['old'])/units
    trace.same(production,np.exp(logs[:,1]))
    trace.same(physical,before*np.expm1(logs[:,2]))
    b=bound.bounds(z['room'],z['ore'],z['future'])
    n=len(units)
    need=observed-physical
    restore=z['free_gap']/units
    out={'numerical':b['numerical'],'free_draw':restore>EPS,'survey_above':need>EPS,
         'survey_below':need< -EPS,'net_exit_equal':abs(production-physical-(np.exp(truth[1])-observed))<=EPS,
         'ore_limits_now':b['now']<b['slot']-EPS*units,
         'ore_limits_next':b['safe']<b['now']-EPS*units}
    for i,route in enumerate(('spod','mica','brine')):
        out[route+'_at_capacity']=z['room'][:,i]<=EPS*units
        out[route+'_toll_binding']=z['toll_room'][:,i]<=EPS*units
    for mode in MODES:
        cap=np.full(n,np.inf if mode=='open' else 0.) if mode in ('base','open') else b[mode]/units
        closed=b.get(mode+'_closed',np.ones(n,dtype=bool))
        a=bound.classify(cap,closed,need,EPS)
        r=bound.classify(cap,closed,restore,EPS)
        support=bands.support(logs,truth,before,cap,closed)
        out.update({mode+'_band_'+k:support[:,i] for i,k in enumerate(bands.FIELDS)})
        out[mode+'_restore']=r['within']&out['free_draw']
        out[mode+'_physical']=a['within']
        out[mode+'_positive']=out['survey_above']&a['within']
        out[mode+'_unattained']=a['edge']
        gap=np.exp(truth[1])-production
        left=np.maximum(0.,np.maximum(need,gap)-EPS)
        right=np.minimum(cap,np.minimum(need,gap)+EPS)
        out[mode+'_output_and_physical']=(left<right)|((left==right)&((right<cap)|closed))
        if mode=='base':
            masks=(trace.old.prior.directions(logs)==trace.old.prior.directions(truth))&(abs(logs-truth)<=.01)
            np.testing.assert_array_equal(support[:,4],masks.all(1))
    for key in ('restore','physical','positive',*('band_'+k for k in bands.FIELDS)):
        for a,c in zip(MODES,MODES[1:]):
            require((~out[a+'_'+key]|out[c+'_'+key]).all(),'Increasing feasible increments')
    return out


def summary(seq):
    require(seq and all(r.keys()==seq[0].keys() for r in seq),'One comparison grid')
    result={}
    for k in seq[0]:
        arrays=[v[k] for v in seq]
        require(all(a.dtype.kind=='b' and a.shape in ((64,),(512,)) for a in arrays),'Every address')
        result[k]=[int(sum(a.any() for a in arrays)),int(sum(a.all() for a in arrays)),
                   round(float(np.mean([a.mean() for a in arrays])),3)]
    return result


def project(base,root):
    stamp=signature()
    truth,_=trace.load(root)
    survey=joint.stock._survey(base,truth)
    data=panel(root)
    cases,stream=sources(base,root)
    stats={arm:[] for arm in ('old','new')}
    for i,d in enumerate(joint.DATES):
        pile={key:[] for key in stats}
        for k in range(8):
            day,pair,j,t,(x,v),seal=next(stream)
            folder,head,trial,_=cases[d,k]
            require(day==d and k==pair and seal==head['parent'],'Same signed family')
            X,V=solve.load(folder,trial['sha'],4-j)
            with solve.model.model.installed(t,'both'):
                problem=solve.model.Forest(t,x,v,j)
                pile['old'].append(rows.row(t,x,v,j))
                pile['new'].append(rows.row(t,x,v,j,problem,X,V))
        for arm in stats:
            z={k:np.concatenate([r[k] for r in pile[arm]]) for k in pile[arm][0]}
            actual=data['stock'][i]
            if arm=='new':
                actual=actual+data['change'][i][:,joint.KEYS.index('stock_change')]
            trace.same((z['stock']-z['old'])/z['scale'],actual)
            stats[arm].append(by_branch(z,data[arm][i],truth[i],survey[i,0]))
    require(next(stream,None) is None and (survey[:,0]>EPS).sum()==11,'Same target support')
    body=dict(id=662,source=stamp,series={k:dict(all=summary(seq),build=summary(
            [a for a,b in zip(seq,survey[:,0],strict=True) if b>EPS])) for k,seq in stats.items()})
    verify(body)
    return body


def verify(body):
    parent=read(joint.PUBLIC)
    joint.verify(parent)
    require(body['id']==662 and body['source']==signature() and EPS==1.e-10 and
            set(body['series'])=={'old','new'},'Capacity registration')
    for arm,label in (('old','reference'),('new','candidate')):
        for group,n in (('all',22),('build',11)):
            a=body['series'][arm][group]
            for any_day,all_day,mass in a.values():
                require(0<=all_day<=any_day<=n and 0<=mass<=1.
                        and all_day/n-.00051<=mass<=any_day/n+.00051,'Support and marginal mass')
            for k in ('restore','physical','positive',*('band_'+f for f in bands.FIELDS)):
                values=np.asarray([a[m+'_'+k] for m in MODES])
                require((np.diff(values,axis=0)>=0.).all(),'No support lost when relaxing')
            require(a['base_band_PQIB'][0]==parent['physical'][group]['joint_close'][label]['support'],
                    'Unchanged dispatch reproduces four-variable comparison')
            for key in MODES:
                require(a[key+'_output_and_physical'][0]<=a[key+'_physical'][0],
                        'Both quantity bands require the stock band')
    return joint.release.hash_object(body)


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
