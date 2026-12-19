"""Compare log movements under the same calendars, without estimating the model."""
import argparse
from pathlib import Path

import numpy as np

from . import region_audit as au,scale_cost as sc
from .record import (VERIFY,check_hashes,digest,finish,fingerprints,private_directory,read,require)

PLAN=sc.PLAN
rp=au.rp
FILES=list(dict.fromkeys([*sc.FILES,*au.FILES,sc.OUT,au.OUT,Path(__file__).resolve()]))
OUT=VERIFY/'lc_evidence_scale_paths_20261219.json'
UNITS='Natural log changes. Count, sign fraction, correlations and scale ratios dimensionless.'


def extract(base,root):
    v=au.validate(read(au.OUT))
    m,info,index=au.header(base,root,rp.HB)
    require(v['signature']==digest(root/rp.HB/'index.json') and v['policy']==info['weights'],
            'Validation manifest')
    paths=[]
    for k,g,s,tapes in rp.benchmark():
        if k!='random':
            continue
        a,_,f=au.read_part(root/rp.HB,index,k,g,s,tapes,[])
        require(au.timeline(m,a,tapes)<1.e-12,'Replay IID')
        z=au.table(a)
        x=np.stack([z[name] for name in ('P','Q','F','m')],axis=-1)
        require(np.all(x>0) and np.isfinite(x).all(),'Defined measurements')
        paths.append(np.log(x.reshape(len(tapes),rp.T,4)))
    x=np.concatenate(paths)
    require(x.shape==(2048,69,4),'No exclusions')
    return x,v


def corr(u,v):
    a=u-u.mean(axis=-1,keepdims=True)
    b=v-v.mean(axis=-1,keepdims=True)
    scale=np.sqrt(np.sum(a*a,axis=-1)*np.sum(b*b,axis=-1))
    require(np.min(scale)>0,'Undefined correlation')
    return (a*b).sum(axis=-1)/scale


def statistics(x,mask):
    v=x[:,mask]
    link=mask[1:]&mask[:-1]
    require(np.isfinite(v).all() and link.sum()>=2,'Masked moments')
    return dict(sd=v.std(axis=1,ddof=1),median_abs=np.median(abs(v),axis=1),
        largest_abs=np.max(abs(v),axis=1),acf1=corr(x[:,1:][:,link],x[:,:-1][:,link]),
        negative=(v<0).mean(axis=1),rms=np.sqrt(np.mean(v**2,axis=1)))


def describe(v):
    obs=float(v[0])
    y=v[1:]
    q=np.percentile(y,[2.5,50.,97.5])
    return dict(observed=obs,minimum=float(y.min()),p025=float(q[0]),median=float(q[1]),
        p975=float(q[2]),maximum=float(y.max()),below=int((y<obs).sum()),
        above=int((y>obs).sum()),ratio=obs/float(q[1]) if q[1]>0 else None)


def measures(data,sim):
    def log(k):
        return np.log([float(r[k]) if r[k] else np.nan for r in data])
    p=log('monthly_spot')
    q=log('book_t')
    real=p-log('cpi')
    growth=np.array([float(r['first_mom_pct']) for r in data])
    quote=log('settle')-log('spot')
    require(np.nanmin(growth)>-100 and len(data)==35,'Proxy growth')
    values={'real_price':(np.diff(real),0),'nominal_price':(np.diff(p),0),
            'national':(np.diff(q),1),'alternative':(np.diff(log('case_t')),1),
            'spodumene':(np.diff(log('sc_t')),1),'release':(np.log1p(growth[1:]/100.),1),
            'cost':(np.diff(log('real_cost')),3),
            'futures':(quote,2),'close_basis':(log('close')-log('spot'),2)}
    conditions=[]
    for start in ['tail','front']:
        sub=sim[:,-35:] if start=='tail' else sim[:,:35]
        moment={}
        for name,(real_series,key) in values.items():
            y=sub[:,:,2]-sub[:,:,0] if key==2 else np.diff(sub[:,:,key],axis=1)
            require(len(real_series)==y.shape[1],'Same calendar')
            x=np.vstack([real_series,y])
            moment[name]=x
            mask=np.isfinite(real_series)
            scores=statistics(x,mask)
            require(list(scores)==PLAN['moments'],'Complete moments')
            for metric,v in scores.items():
                conditions.append(dict(start=start,variable=name,metric=metric,
                    n=int((mask[1:]&mask[:-1]).sum() if metric=='acf1' else mask.sum()),**describe(v)))
        for name in ('national','alternative','spodumene','release','cost'):
            u,v=moment['real_price'],moment[name]
            common=np.isfinite(u[0])&np.isfinite(v[0])
            sign=np.mean(np.sign(u[:,common])==np.sign(v[:,common]),axis=1)
            for k,value in [('correlation',corr(u[:,common],v[:,common])),('same_sign',sign)]:
                conditions.append(dict(start=start,variable='real_price_'+name,metric=k,
                    n=int(common.sum()),**describe(value)))
    return conditions


def run(base,root,out):
    sig=fingerprints(FILES)
    x,v=extract(base,root)
    results=measures(sc.panel(base),x)
    saved=[r for r in results if r['metric'] in ('sd','correlation','same_sign','acf1')]
    m=dict(paths=len(x),weights=v['policy'],all_groups_ok=v['accepted'],
           random_rejected=v['groups']['random']['failed'],n=len(results),metrics=saved,
           units=UNITS,estimated=False,scope=PLAN)
    rec=dict(sha256_lf=sig,summary=m)
    validate(rec)
    return finish(private_directory(out),rec,{'comparison.csv':results})


def validate(r):
    check_hashes(r,FILES)
    z=r['summary']
    v=au.validate(read(au.OUT))
    require(z['paths']==2048 and z['n']==128 and z['weights']==v['policy'] and
            z['random_rejected']==v['groups']['random']['failed'] and z['all_groups_ok']==v['accepted']
            and len(z['metrics'])==56 and z['scope']==PLAN and not z['estimated'],'Study scope')
    for h in z['metrics']:
        require(h['minimum']<=h['p025']<=h['median']<=h['p975']<=h['maximum'] and
                h['below']+h['above']<=z['paths'],'Comparative distribution')
    return z


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['base','root','out']:
        p.add_argument('--'+k,type=Path)
    x=p.parse_args()
    require(bool(x.base)==bool(x.root)==bool(x.out),'Use all three paths')
    rec=run(x.base,x.root,x.out) if x.base else read(OUT)
    print([r for r in validate(rec)['metrics'] if r['metric']=='sd' and r['start']=='tail'])
