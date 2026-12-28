"""#680. A one-sided carry certificate even with favourable future storage choices."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_reserve_release as reserve
from .record import ROOT, read, write_json, require, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_service_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_service_20261228.json'
FILES=list(dict.fromkeys([*reserve.FILES,reserve.PUBLIC,REG,Path(__file__).resolve()]))
carry=reserve.carry
same=carry.titles.same
FIELDS=('old_gap','spot','storage','current_adjustment','future_adjustment','rush','frozen',
        'service','rolled','optimistic','upper_share')
COUNTS=('high','rolled_possible','rolled_high','overhang')


def signature():
    return carry.advance.hash_object(fingerprints(FILES))


def adjustments(s,t,free,following):
    """Gradient shift from a changed successor free inventory and rush charge."""
    require(following.shape==t['index'].shape and following.shape==(len(free),8),'Full support')
    idx=t['index']+s['charge'][:,None]*(s['free_next']-following)
    old=t['index']-t['unit'][:,None]*t['original'][:,None]
    new=idx-t['unit'][:,None]*free[:,None]
    shift=t['weight']*(np.maximum(old,0.)-np.maximum(new,0.))
    return shift+s['discount']*(s['free_next']-following)/8.


def record(b,t,s,z):
    r=carry.analytic.bounds(b)
    i=np.maximum(b['slo']-b['floor'],0.)
    di=i-t['original']
    require(np.all(r['high']) and (i>b['itol']).all() and (di>0.).all(),'Positive inventory gap in builds')
    same(s['purchase'],s['own_next']+.99*t['original'][:,None]-s['free_next'])
    same(b['floor'],z[:,4]-z[:,7])
    same(t['original'],z[:,7])
    same(t['slope'],s['change']+s['holding']+s['discount'].mean(1))
    base=t['offset']+t['slope']*t['original']+s['spotratio']
    old=t['rush']*np.maximum(z[:,12]-z[:,4]+t['shift'],0.)
    new=t['rush']*np.maximum(b['qhi']-b['slo']+t['shift'],0.)
    components=dict(old_gap=base-old,spot=b['plo']-s['spotratio'],storage=s['holding']*di,
                    current_adjustment=s['change']*di,future_adjustment=s['discount'].mean(1)*di,rush=old-new)
    gradient=sum(components.values())
    same(gradient,r['distance']+t['gtol'])
    change=lambda a:adjustments(s,t,i,a)
    adjusted=gradient+change(s['free_next']).sum(1)
    ceiling=s['own_next']+.99*i[:,None]
    require((ceiling>0.).all() and np.all(adjusted>=gradient-1.e-10),'Inventory increases cannot increase rush')
    # Following the old change means adding the same current stock displacement.
    rolled=s['free_next']+di[:,None]
    ok=np.all((rolled>=0.)&(rolled<=ceiling),axis=1)
    groll=gradient+change(rolled).sum(1)
    left=change(np.zeros_like(ceiling))
    right=change(ceiling)
    best=gradient+np.minimum(left,right).sum(1)
    require(np.all(ceiling>=s['free_next']) and np.all(best<=adjusted+1.e-10)
            and np.all(~ok|(best<=groll+1.e-10)),'Upper envelope contains feasible alternatives')
    # The change at the mid point has to respect concavity of the gradient.
    require(np.all(change(ceiling/2)>=.5*(left+right)-1.e-10),'Successor endpoint certificate')
    values=dict(**components,frozen=gradient,service=adjusted,rolled=groll,optimistic=best,
                upper_share=(right<left).mean(1))
    events=dict(high=best>t['gtol'],rolled_possible=ok,rolled_high=ok&(groll>t['gtol']),
                overhang=np.all(rolled>ceiling,axis=1))
    return values,events


def project(base,root):
    stamp=signature()
    ref=read(reserve.PUBLIC)
    reserve.verify(ref)
    t=carry.load(root)
    s=reserve.inputs.load(root,ref)
    z=carry.titles.panel(root)
    truth,_=carry.advance.trace.load(root)
    carry.titles.joint.stock._survey(base,truth)
    output={}
    for a in carry.ARMS:
        rows=[]
        for j in np.flatnonzero(carry.window(truth,'build')):
            b=carry.bands.rows(z[a][j],truth[j],a,t[a][j],False)
            rows.append(record(b,t[a][j],s[a][j],z[a][j]))
        v,e=zip(*rows,strict=True)
        stats={k:round(float(np.mean([r[k].mean() for r in v])),8) for k in FIELDS if k!='rolled'}
        weight=np.mean([r['rolled_possible'].mean() for r in e])
        stats['rolled']=None if not weight else round(float(np.mean([
            (r['rolled']*event['rolled_possible']).mean() for r,event in rows])/weight),8)
        output[a]=dict(means=stats,limits=carry.orders.earlier.summary(e))
    body=dict(id=680,source=stamp,panels=output)
    verify(body)
    return body


def verify(body):
    reserve.verify(read(reserve.PUBLIC))
    prior=read(reserve.lines.PUBLIC)
    require(body['id']==read(REG)['id']==680 and body['source']==signature() and
            set(body['panels'])==set(carry.ARMS),'Entire carry archive')
    for a,d in body['panels'].items():
        v=d['means']
        m=d['limits']
        require(set(v)==set(FIELDS) and set(m)==set(COUNTS) and
                abs(sum(v[k] for k in FIELDS[:6])-v['frozen'])<=5.e-8
                and v['optimistic']<=v['service'] and v['service']>=v['frozen'] and
                0<=v['upper_share']<=1.,'Endpoint and component accounts')
        for key,version in (('frozen','frozen'),('service','updated')):
            expected=prior['panels'][a]['spot']['open'][version]['build']['mean_distance']
            require(abs(v[key]-expected)<1.e-6,'Original distance plus residual allowance')
        for some,all_branches,mass in m.values():
            require(0<=all_branches<=some<=11 and all_branches/11-.00051<=mass<=some/11+.00051,
                    'Support and mass of necessary exclusions')
        require((v['rolled'] is None)==(m['rolled_possible'][0]==0)
                and (np.asarray(m['rolled_high'])<=m['rolled_possible']).all(),'Rollover support')
    return carry.advance.hash_object(body)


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
