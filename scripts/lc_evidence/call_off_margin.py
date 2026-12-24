"""232. Necessary fees for unmade call-off changes at the original frozen policies."""
import argparse
from pathlib import Path

import numpy as np

from . import pickup_option as op
from .record import (VERIFY, check_hashes, digest, fingerprints, private_directory, read,
                     require, write_json)

OUT = VERIFY/'lc_evidence_call_off_margin_20261224.json'
FILES = list(dict.fromkeys([*op.FILES,op.OUT,Path(__file__).resolve()]))
PLAN = dict(source=op.PLAN, directions=['postpone','advance','either'],
            quantiles=[0.,.50,.95,1.], normalization=['unit','point_bp','spot_bp'],
            fee='Current real resource cost per unit moved. Positive movement delays pickup.',
            scope='Local inequality at no rescheduling, conditional on old equilibrium. '
                  'No realization of physical delays, no estimation, no policy changes.')
TOL = op.PLAN['tolerance']


def margin(v,p,future,point,w):
    """Loss for a positive change; no extra physical survival on an unmade tonne."""
    require(v.shape==p.shape==w.shape[:-1] and future.shape==point.shape==w.shape
            and (w>0).all() and (p>0).all() and (point>0).all(),'Contract prices and weights')
    return (v-p)-(w*(future-point)).sum(axis=-1)


def fees(g):
    return np.stack([np.maximum(-g,0.),np.maximum(g,0.),abs(g)])


def build(d):
    v,p = d['now_v'],d['now_point_price']
    vf,pf,w = d['next_v'],d['next_point_price'],d['weight']
    g = margin(v,p,vf,pf,w)
    stock = d['slack'][0]
    # Compare two distinct rights at the same information set. Mature lots
    # have already been paid. Unmade lots move the entire processing bill.
    erosion = (1-op.PLAN['a'])*(w*vf).sum(-1)
    invoice = p-(w*pf).sum(-1)
    np.testing.assert_allclose(g,stock-erosion-invoice,atol=1.e-12,rtol=0.)
    Cprev = d['x'][:,:,5]
    prior = d['now_due']
    next_due = d['next_due']
    first,last = .75*.75*Cprev,.75*.25*Cprev
    require(min(first.min(),last.min())>0. and np.min(.75*prior-first)>0.
            and np.min(.75*next_due-last[:,:,None])>0.,'Both directions feasible')
    np.testing.assert_allclose(prior[1:],.75*Cprev[1:]+.25*Cprev[:-1],atol=1.e-13,rtol=0.)
    unit = fees(g)
    return dict(gap=g,stock=stock,erosion=erosion,invoice=invoice,first=first,last=last,
                unit=unit,point_bp=unit*(1.e4/p),spot_bp=unit*(1.e4/d['now_spot']),
                tape=d['tape'],eps=d['eps'])


def signs(g):
    a,b = int((g>0).sum()),int((g<0).sum())
    pos,neg = int((g>TOL).sum()),int((g<-TOL).sum())
    return dict(n=int(g.size),minimum=float(g.min()),maximum=float(g.max()),mean=float(g.mean()),
                positive=a,negative=b,zero=int(g.size-a-b),
                advance=pos,postpone=neg,flat=int(g.size-pos-neg),
                switching=int(((g.max(axis=0)>TOL)&(g.min(axis=0)<-TOL)).sum()))


def cost_check(data):
    """Post hoc match by innovation. Only t=0 has paired current states."""
    shocks = data['eps'][data['tape'].T]
    u = shocks[:,:,1]
    g = data['gap']
    v = data['stock']-data['erosion']
    invoice = data['invoice']
    by_sign = {}
    for x in (-1,1):
        mask = u==x
        by_sign[str(x)] = dict(n=int(mask.sum()),advance=int(np.sum(g[mask]>TOL)),
                              postpone=int(np.sum(g[mask]<-TOL)),
                              mean_use=float(v[mask].mean()),mean_bill=float(invoice[mask].mean()),
                              low=float(g[mask].min()),high=float(g[mask].max()))
    require(len(np.unique(shocks[0],axis=0))==16 and (abs(shocks)==1).all(),'Shock support')
    pairs = []
    for i in np.flatnonzero(u[0]<0):
        other = shocks[0,i].copy()
        other[1] *= -1
        j, = np.flatnonzero((shocks[0]==other).all(axis=1))
        pairs.append([int(i),int(j),float(g[0,i]),float(g[0,j])])
    return dict(groups=by_sign,opposite=int(np.sum(g*u < -TOL)),initial=pairs,
                min_use=float(v.min()),min_bill=float(invoice.min()))


def summarize(data):
    g = data['gap']
    require(g.shape==(120,16) and np.isfinite(g).all(),'Complete panel')
    thresholds = {}
    for j,key in enumerate(PLAN['directions']):
        thresholds[key] = {}
        for k in PLAN['normalization']:
            arr = data[k][j]
            t,i = map(int,np.unravel_index(arr.argmax(),arr.shape))
            thresholds[key][k] = dict(levels=np.quantile(arr,PLAN['quantiles']).tolist(),
                                      peak_at=[t,i],sign=int(data['tape'][i,t]),gap=float(g[t,i]))
    return dict(full=signs(g),early=signs(g[:60]),late=signs(g[60:]),thresholds=thresholds,
                cost_check=cost_check(data),
                capacity=[float(data[k].min()) for k in ('first','last')],
                means={k:float(data[k].mean()) for k in ('stock','erosion','invoice')},
                breakdown=float(abs(g-data['stock']+data['erosion']+data['invoice']).max()),
                stock_failures=int((data['stock'] < -TOL).sum()))


def validate(v):
    check_hashes(v,FILES)
    prior = op.validate(read(op.OUT))
    require(v['plan']==PLAN and not v['estimated'] and not v['solved'] and len(v['cases'])==3,
            'Scope')
    for r,b in zip(v['cases'],prior['cases'],strict=True):
        require(r['factor']==b['factor'] and r['input']==b['file'] and len(r['output'])==64
                and min(r['capacity'])>0. and r['stock_failures']==b['terms'][0]['failures']
                and r['breakdown']<1.e-12,'Same stored branches')
        for k,n in [('full',1920),('early',960),('late',960)]:
            x = r[k]
            require(x['n']==n==x['advance']+x['postpone']+x['flat']==x['positive']+
                    x['negative']+x['zero'] and 0<=x['switching']<=16 and
                    0<=x['postpone']<=x['negative'] and 0<=x['advance']<=x['positive'] and
                    x['minimum']<=x['mean']<=x['maximum'],'Signs')
        for k in ('advance','postpone','flat','positive','negative','zero'):
            require(r['full'][k]==r['early'][k]+r['late'][k],'Time partition')
        audit = r['cost_check']
        lo,hi = (audit['groups'][s] for s in ('-1','1'))
        require(lo['n']+hi['n']==1920 and lo['advance']+hi['postpone']==audit['opposite']
                and len(audit['initial'])==8 and sorted(j for p in audit['initial'] for j in p[:2])==
                list(range(16)),'Material signs')
        for field in ('advance','postpone'):
            require(lo[field]+hi[field]==r['full'][field],'Conditional direction')
        for panel in (lo,hi):
            require(panel['low']<=panel['mean_use']-panel['mean_bill']<=panel['high'],'Value split')
        u = r['means']
        require(abs(r['full']['mean']-u['stock']+u['erosion']+u['invoice'])<1.e-12,'Mean bridge')
        for k in PLAN['normalization']:
            top = []
            for j,label in enumerate(PLAN['directions']):
                item = r['thresholds'][label][k]
                t,i = item['peak_at']
                values = item['levels']
                require(len(values)==4 and 0.<=values[0] and values==sorted(values)
                        and 0<=t<120 and 0<=i<16 and op.ext.tape()[i,t]==item['sign'],
                        'Fee distribution')
                top.append(values[-1])
                if k=='unit':
                    require(values[-1]==fees(np.asarray(item['gap']))[j],'Directional fee')
            require(top[2]==max(top[:2]),'Two-sided fee')
            if k=='unit':
                require(top[:2]==[max(-r['full']['minimum'],0.),max(r['full']['maximum'],0.)],
                        'Common fee floor')
    return v


def run(src,out,publish):
    private_directory(out)
    prior = op.validate(read(src/'audit.json'))
    require(prior==read(op.OUT),'Source 230')
    record = dict(plan=PLAN,sha256_lf=fingerprints(FILES),estimated=False,solved=False,cases=[])
    for old in prior['cases']:
        s = old['factor']
        path = src/str(s)/'branches.npz'
        require(digest(path)==old['file'],'Original valuations')
        with np.load(path) as bank:
            data = build(bank)
        target = out/(str(s)+'.npz')
        with target.open('xb') as file:
            np.savez_compressed(file,**data)
        report = dict(factor=s,input=old['file'],output=digest(target),**summarize(data))
        print(s,report['full'],flush=True)
        record['cases'].append(report)
    write_json(out/'audit.json',validate(record))
    if publish:
        write_json(OUT,record)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--src',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    run(args.src,args.out,args.publish)
