"""#702. Two mineral lines must draw from a single pool of customer orders."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_recourse_release as prior, dispatch_overlap_cut as analytic,
               dispatch_overlap_lp as linear)
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_overlap_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_overlap_20261228.json'
FILES=list(dict.fromkeys([*prior.FILES,prior.PUBLIC,*analytic.FILES,*linear.FILES,
                         REG,Path(__file__).resolve()]))
RULES=('unchanged','dedicated','fresh','shared')
SINGLE=('unchanged','dedicated_high','fresh_only','shared_high')
FIELDS=('joint','single_min','overstatement','joint_at_ceiling')


def signature():
    return prior.signed.advance.hash_object(fingerprints(FILES))


def pools(t,x,z):
    cell,arms=prior.limits(t,x,z)
    fresh=(1.-t.m.e)*x[:,19]
    residual=(1.-t.m.share)*(z['ds']+fresh)-t.m.tau*fresh
    own=z['batch_new']-z['toll']
    quota=np.minimum((1.-t.m.tau)*fresh,residual)
    require(np.all((own>=quota)&(quota>0.)),'New batches only and valid sales margin')
    caps=(0.*own,own,quota,own)
    return cell,[(arms[k],cap) for k,cap in zip(SINGLE,caps,strict=True)]


def check(args,result):
    a,b,u,c,y,d,w,h=args
    f,x,v=result
    require(0.<=f<=1. and x.shape==(2,) and v.shape==(8,2) and
            np.isfinite(x).all() and np.isfinite(v).all(),'Two current decisions and eight later pairs')
    peak=max(float(np.max(z)) for z in (-x,-v,x-u,v-w,x.sum()-c,v.sum(1)-h,
                                       f*a-b-x,f*y-d-x-v))
    require(peak<=1.e-10,'Original flow and common contract constraints')
    single=np.minimum(1.,np.minimum((b+u)/a,((d+u+w)/y).min(0)))
    require(f<=single.min()+1.e-10,'Relaxing joint contracts cannot reduce individual limits')
    return [float(f),float(single.min()),float(single.min()-f),float(f==1.)],single,max(0.,peak)


def extract(t,x,v,j):
    require(j in (1,2) and len(x)==len(v)==5,'Both dates dynamic')
    data=[]
    floors=[]
    for i in range(j,5):
        z=t.allocation(x[i],v[i])
        if i<=j+1:
            cell,p=pools(t,x[i],z)
            data.append((cell,p))
        opened=(1.+x[i][:,25:27])*t.m.feed0
        closed=(1.+z['raw_end'])*t.m.feed0
        own=np.column_stack([z['q_'+r]-z['toll_'+r] for r in prior.ROUTES])
        np.testing.assert_allclose(opened+z['raw_buy']*t.m.feed0-own,closed,atol=1.e-10,rtol=0.)
        if i>j:
            np.testing.assert_allclose(opened,np.repeat(last,8,axis=0),atol=1.e-10,rtol=0.)
            floors.append(closed.reshape(8**j,8,-1,2).min(2))
        last=closed
    (cur,one),(following,two)=data
    n=8**j
    a,b=cur['arrivals'],cur['closing']
    y=a[:,None]+following['arrivals'].reshape(n,8,2)
    d=np.minimum.reduce(floors)
    require(a.min()>0. and b.min()>0. and y.min()>0. and d.min()>0.,'Positive original stocks')
    errors=np.zeros(2)
    all_rows=[]
    for k in range(n):
        choices=[]
        for (u,c),(w,h) in zip(one,two,strict=True):
            args=(a[k],b[k],u[k],c[k],y[k],d[k],w.reshape(n,8,2)[k],h.reshape(n,8)[k])
            result=analytic.cut(*args)
            v0,single,e=check(args,result)
            errors[0]=max(errors[0],e)
            if k in (0,n-1):
                independent=linear.solve(*args)
                errors[1]=max(errors[1],abs(independent-result[0]))
            choices.append(v0+list(single))
        all_rows.append(choices)
    return np.array(all_rows),errors


def project(base,root):
    stamp=signature()
    old=read(prior.PUBLIC)
    prior.verify(old)
    days=prior.signed.titles.DAYS
    seq=prior.prior.generate(base,root,'i1_near','B',0,1)
    monthly=[]
    worst=[]
    errors=np.zeros(2)
    n=0
    for day in days:
        rows=[]
        for k in range(8):
            date,ix,j,t,(x,v),seal=next(seq)
            require((date,ix)==(day,k) and seal['arm']=='both','Paired D openings')
            with prior.prior.market.model.installed(t,'both'):
                block,e=extract(t,x,v,j)
                rows.append(block)
                errors=np.maximum(errors,e)
        values=np.concatenate(rows)
        monthly.append(values.mean(0))
        worst.append(values[:,:,0].min(0))
        n+=len(values)
    require(next(seq,None) is None,'No other openings')
    q1=np.array([int(s[5:])<=3 for s in days])
    panels={}
    for name,mask in dict(all=np.ones(22,bool),q1=q1,rest=~q1).items():
        table=np.array(monthly)[mask].mean(0)
        minima=np.array(worst)[mask].min(0)
        out={}
        for k,method in enumerate(RULES):
            for i,r in enumerate(prior.ROUTES):
                require(abs(table[k,4+i]-old['panels'][name][r][SINGLE[k]]['protected'])<1.e-10,
                        'Independently reproduce each single-mine relaxation from #701')
            out[method]=dict(zip(FIELDS,table[k,:4].tolist(),strict=True),minimum=float(minima[k]))
        panels[name]=out
    body=dict(id=702,source=stamp,targets=n,linear_checks=22*8*2*4,peak=errors.tolist(),panels=panels)
    verify(body)
    return body


def verify(body):
    prior.verify(read(prior.PUBLIC))
    require(body['id']==read(REG)['id']==702 and body['source']==signature() and
            body['targets']==1856 and body['linear_checks']==1408 and
            0<=body['peak'][0]<=1.e-10 and 0<=body['peak'][1]<=1.e-8 and
            set(body['panels'])==set(prior.GROUPS),'Every target and all independent LP checks')
    for name,panel in body['panels'].items():
        require(set(panel)==set(RULES),'Fixed physical alternatives')
        for key,v in panel.items():
            require(0<=v['minimum']<=v['joint']+1.e-10 and v['joint']<=v['single_min']+1.e-10
                    and v['single_min']<=1.+1.e-10 and 0<=v['joint_at_ceiling']<=1.
                    and abs(v['overstatement']+v['joint']-v['single_min'])<1.e-10
                    and panel['unchanged']['joint']<=v['joint']+1.e-10 and
                    v['joint']<=panel['shared']['joint']+1.e-10,'Nested opportunity sets')
            if name=='all':
                for field in FIELDS:
                    expected=sum(prior.GROUPS[k]*body['panels'][k][key][field]/22. for k in ('q1','rest'))
                    require(abs(expected-v[field])<=1.e-10,'Same target weights as 701')
    return prior.signed.advance.hash_object(body)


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
