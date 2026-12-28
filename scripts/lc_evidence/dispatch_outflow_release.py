"""#694. Net plant balance, denominator effects, menu accounting and plan support."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_contingent_market as market, dispatch_outflow_data as survey,
               dispatch_outflow_menu as menu)
from .record import ROOT, require, read, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_outflow_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_outflow_20261228.json'
FILES=list(dict.fromkeys([*market.FILES,market.PUBLIC,*survey.FILES,*menu.FILES,REG,Path(__file__).resolve()]))
spread=market.spread
ARMS=market.ARMS
GROUPS=dict(all=22,build=11,other=11)
TYPES=('current','prior')
TERMS=('picked','flex','loss','denominator','total')


def signature():
    return market.prior.hash_object(fingerprints(FILES))


def same(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0.)


def ratio(z,kind):
    den=z[{'current':'q','prior':'prev_q'}[kind]]
    require(den.ndim==1 and den.min()>0.,'Own branch production denominator')
    components=np.column_stack((z['picked'],z['flex'],.01*z['prev_physical']))
    rate=(z['q']-z['physical']+z['prev_physical'])/den
    same(components[:,:2].sum(1),z['gate'])
    same(components.sum(1)/den,rate)
    require(np.isfinite(rate).all(),'Finite exit')
    return rate,components,1./den


def change(a,b):
    u,x,m=a
    v,y,n=b
    pieces=(x-y)*((m+n)*.5)[:,None]
    denominator=(x+y).sum(1)*.5*(m-n)
    same(pieces.sum(1)+denominator,u-v)
    return np.column_stack((pieces,denominator,u-v))


def score(z,control,obs,mask,distance):
    """One monthly grid, then one equal weight per month. No attainable-path claim."""
    ix=np.flatnonzero(mask)
    branch=[z[i][0] for i in ix]
    target,lo,hi=obs[ix].T
    require(np.all(lo<=target) and np.all(target<=hi),'Ordered bulletin bounds')
    errors=np.array([x.mean() for x in branch])-target
    delta=np.stack([change(z[i],control[i]).mean(0) for i in ix]).mean(0)
    nearest=[]
    mass=[]
    above=below=0
    for levels,l,h in zip(branch,lo,hi,strict=True):
        gap=np.maximum(0.,np.maximum(l-levels,levels-h))
        nearest.append(float(gap.min()))
        mass.append(float((gap<=distance).mean()))
        above+=int(levels.min()>h+distance)
        below+=int(levels.max()<l-distance)
    return dict(n=len(ix),bias=float(errors.mean()),mae=float(abs(errors).mean()),
                rmse=float(np.sqrt(np.mean(errors**2))),nearest_mae=float(np.mean(nearest)),
                any_hit=int(np.count_nonzero(np.array(nearest)<=distance)),mass=float(np.mean(mass)),
                above=above,below=below,change=dict(zip(TERMS,delta.tolist(),strict=True)))


def physical(data,truth,observed):
    rise=truth[:,2]>market.scores.EPS
    masks=dict(all=np.ones(22,bool),build=rise,other=~rise)
    require(sum(rise)==11,'Unchanged rising months')
    out={}
    for kind in TYPES:
        r={a:[ratio(z,kind) for z in blocks] for a,blocks in data.items()}
        out[kind]={key:{a:score(v,r['D'],observed[kind],mask,.01) for a,v in r.items()}
                   for key,mask in masks.items()}
    return out


def schedules(base,data,truth):
    f=spread.f
    days=f.titles.DAYS
    flags,actual=f.observed(base,truth)
    flags['regular']=f.bulletin.load(base.parent,'A',days)['regular']
    dates=[spread.draw.window(day) for day in days]
    lo,hi=spread.bulletin.load(base.parent,'A',days)
    for x,y in zip((lo,hi),spread.bulletin.load(base.parent,'B',days),strict=True):
        np.testing.assert_array_equal(x,y)
    levels={}
    for a,z in data.items():
        for key in ('plan','selected'):
            if (a,key)==('D','selected'):
                continue
            levels[a+'_'+key]=[f.plans(dict(q=w['q'],current_plan=w[key],next_plan=w['forecast']))
                                for w in z]
    saved=read(spread.PUBLIC)
    out={}
    for label,mask in flags.items():
        row=spread.panel(mask,dates,actual,lo,hi,levels,.01)
        require(row['observed']==saved['groups'][label]['observed'] and
                row['panels']['D_plan']==saved['groups'][label]['panels']['D'],'Reproduce #688 D clocks')
        out[label]={}
        for k,v in row['panels'].items():
            out[label][k]=dict(limit=[s['max_calendar'] for s in v['sd']],
                               any_max=[s['max_any'] for s in v['sd']],direction=v['direction'])
    return out


def project(base,root):
    stamp=signature()
    before=read(market.PUBLIC)
    market.verify(before)
    truth,_=spread.f.advance.trace.load(root)
    observed=survey.observed(base,truth,market.prior.DAYS)
    data=market.gather(base,root)
    means={}
    for arm,axis in market.solve.PLAN['arms'].items():
        rows=[menu.check(z,axis) for z in data[arm]]
        means[arm]=dict(zip(('jensen','abs_half'),np.mean(rows,axis=0).tolist(),strict=True))
    result=dict(id=694,source=stamp,menus=means,balance=physical(data,truth,observed),
                schedules=schedules(base,data,truth))
    verify(result)
    return result


def verify(body):
    old=read(market.PUBLIC)
    market.verify(old)
    require(body['id']==read(REG)['id']==694 and body['source']==signature() and
            read(REG)['distance']==.01 and set(body['balance'])==set(TYPES) and
            set(body['menus'])==set(ARMS[1:]) and set(body['schedules'])==set(spread.GROUPS),
            'Same menu arms, sources and target')
    for v in body['menus'].values():
        require(0<=v['abs_half']<1. and 0<=v['jensen'] and np.isfinite(v['jensen'])
                and v['jensen']+1.e-12>=-.5*np.log1p(-v['abs_half']**2),'Log schedule denominator')
    for kind,groups in body['balance'].items():
        require(set(groups)==set(GROUPS),'All observed segments')
        for label,panel in groups.items():
            n=GROUPS[label]
            require(set(panel)==set(ARMS),'Original and both alternatives')
            for arm,row in panel.items():
                require(row['n']==n and all(type(row[k]) is int and 0<=row[k]<=n
                        for k in ('above','below','any_hit')) and
                        row['above']+row['below']+row['any_hit']<=n and
                        0<=row['mass']<=row['any_hit']/n+1.e-12 and row['nearest_mae']>=0 and
                        abs(row['bias'])<=row['mae']+1.e-12 and row['mae']<=row['rmse']+1.e-12,
                        'Monthly support and error bounds')
                if kind=='current':
                    require(row['nearest_mae']+1.e-12>=(n-row['any_hit'])*.01/n,'Absolute distance')
                c=row['change']
                require(set(c)==set(TERMS) and np.isfinite(list(c.values())).all(),'Quantity and denominator')
                same(c['total'],sum(c[k] for k in TERMS[:-1]))
                same(c['total'],row['bias']-panel['D']['bias'])
        for arm in ARMS:
            a,b,c=[groups[k][arm] for k in GROUPS]
            for k in ('bias','mae','mass','nearest_mae'):
                same(a[k],.5*(b[k]+c[k]))
            for k in ('above','below','any_hit'):
                require(a[k]==b[k]+c[k],'Complete monthly counts')
            same(a['rmse']**2,.5*(b['rmse']**2+c['rmse']**2))
    for name,group in body['schedules'].items():
        require(set(group)=={'D_plan','demand_plan','demand_selected','material_plan','material_selected'},
                'Posted and selected clocks')
        for label,x in group.items():
            arm,key=label.split('_')
            v,w,h=x['limit'],x['any_max'],x['direction']
            require(len(v)==len(w)==3 and all(0<=a<=b for a,b in zip(v,w,strict=True))
                    and len(h)==4 and 0<=h[3]<=min(h[:3])<=max(h[:3])<=spread.GROUPS[name],
                    'Calendar bounds and common rows')
            if name=='all':
                same(w,old['panels'][arm]['plans'][key]['max_any'])
            same(v[2],group[arm+'_plan']['limit'][2])
    return market.prior.hash_object(body)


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
