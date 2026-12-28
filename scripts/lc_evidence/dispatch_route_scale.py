"""#681. Own-route growth errors separately from the effect of route weight differences."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_reserve_release as reserve, dispatch_attribution_release as prior
from .record import ROOT, require, write_json, read, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_route_scale_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_route_scale_20261228.json'
FILES=list(dict.fromkeys([*reserve.FILES,reserve.PUBLIC,*prior.FILES,prior.PUBLIC,REG,Path(__file__).resolve()]))
clock=prior.process.clock
same=reserve.inputs.same


def signature():
    return reserve.carry.advance.hash_object(fingerprints(FILES))


def weights(x,y):
    def logmean(p,q):
        return np.divide(q-p,np.log(q/p),where=q!=p,out=p.astype(float,copy=True))
    require(x.shape==y.shape and x.ndim==2 and x.shape[1]==3 and min(x.min(),y.min())>0,
            'Three native routes observed at both endpoints')
    b,a=x.sum(1),y.sum(1)
    w=logmean(x,y)/logmean(b,a)[:,None]
    g=np.log(y/x)
    same((w*g).sum(1),np.log(a/b))
    return w,g


def empirical(base):
    ref=clock.observed(base)
    days=prior.test.advance.DAYS
    needed=set(days)|{clock._previous(k) for k in days}
    x,_=clock._read(base.parent,'A',read(clock.routes.OUT),read(clock.market.OUT),needed)
    w,g=weights(np.stack([x[clock._previous(k)] for k in days]),np.stack([x[k] for k in days]))
    same(w*g,np.column_stack([ref[key] for key in clock.FIELDS]))
    return w,g


def components(rows,w,g):
    u,r=weights(rows['start'],rows['end'])
    growth=.5*(u+w)*(r-g)
    weight=.5*(r+g)*(u-w)
    same(growth+weight,u*r-w*g)
    return growth.mean(0),weight.mean(0),r.mean(0)-g


def project(base,root):
    stamp=signature()
    ref=read(reserve.PUBLIC)
    reserve.verify(ref)
    prior.verify(read(prior.PUBLIC))
    data=reserve.inputs.load(root,ref)
    w,g=empirical(base)
    flags=prior.test.clock.observed(base)
    _,_,accounts=prior.test.inputs(base,root)
    out={}
    for a,seq in data.items():
        growth,weight,diff=np.asarray([components(row,x,y) for row,x,y in zip(seq,w,g,strict=True)]).transpose(1,0,2)
        same(growth+weight,accounts[a][:,8:11]-w*g)
        result={}
        for k,m in (('all',np.ones(22,bool)),('regular',~flags['expanded'])):
            e=(growth[m]+weight[m]).sum(1,keepdims=True)
            same((growth[m]*e+weight[m]*e).mean(0).sum(),np.mean(e*e))
            result[k]=prior.test.reported(dict(n=int(m.sum()),mse=float(np.mean(e*e)),
                growth=(growth[m]*e).mean(0).tolist(),weight=(weight[m]*e).mean(0).tolist(),
                route_mae=np.abs(diff[m]).mean(0).tolist(),route_rmse=np.sqrt(np.mean(diff[m]**2,0)).tolist()))
        out[a]=result
    body=dict(id=681,source=stamp,panels=out)
    verify(body)
    return body


def verify(body):
    reserve.verify(read(reserve.PUBLIC))
    prior.verify(read(prior.PUBLIC))
    ref=read(prior.process.PUBLIC)
    require(body['id']==read(REG)['id']==681 and body['source']==signature()
            and set(body['panels'])==set(prior.ARMS),'Actual native routes')
    for a,d in body['panels'].items():
        require(set(d)=={'all','regular'},'Dates')
        for key,n in (('all',22),('regular',20)):
            r=d[key]
            change=np.array(r['growth'])+r['weight']
            require(r['n']==n and change.shape==(3,) and abs(change.sum()-r['mse'])<=4.e-9
                    and np.all(np.array(r['route_rmse'])>=r['route_mae']) and min(r['route_mae'])>=0,
                    'Signed route allocation and own-scale RMSE')
            if key=='all':
                np.testing.assert_allclose(change,ref['panels'][a][key]['primary']['contribution']['mean'],
                                           rtol=0.,atol=2.e-9)
    return prior.test.advance.hash_object(body)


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
