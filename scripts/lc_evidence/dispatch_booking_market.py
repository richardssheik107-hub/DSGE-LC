"""#704. Test advance scheduling of flexible receipts against the original D."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_booking_release as prior, dispatch_booking_rows as rows
from .record import ROOT, read, require, write_json

REG=ROOT/'references/lc_evidence_dispatch_booking_market_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_booking_market_20261228.json'
FILES=list(dict.fromkeys([*prior.FILES,prior.PUBLIC,*rows.FILES,REG,Path(__file__).resolve()]))
s=prior.solve
out=prior.outflow
market=out.market
same=out.same
LEVELS=('q','gate','picked','flex','orders','prev_orders','free','physical','prev_physical')
SPREAD=('spot','output','stock','basis','q','gate','flex','picked','orders','change')


def gather(base,root,release,which):
    trial=prior.review(base,root,which)
    require(prior.summarize(trial)==read(release.PUBLIC)['summary'],'Signed aggregate')
    seq=s.inputs.stream(base,root,'B',0,1)
    data=dict(D=[],candidate=[])
    for day in prior.DAYS:
        pile={k:[] for k in data}
        for k in range(8):
            date,pair,j,t,(x,v),seal,ratio,key=next(seq)
            folder,h,item=trial[date,pair]
            require((date,pair)==(day,k) and h['original']==seal and item['passed'] and
                    h['id']==which,'Matched signed opening')
            X,V=s.archive.load(folder,item['sha'],j)
            with s.model.installed(t,'both'):
                pile['D'].append(market.original(t,x,v,j))
                cell=rows.extract(t,X,V,j)
                if which==705:
                    same(cell['booked'],t.m.c0.flexible)
                pile['candidate'].append(cell)
        for arm,pieces in pile.items():
            data[arm].append({key:np.concatenate([y[key] for y in pieces]) for key in pieces[0]})
    require(next(seq,None) is None,'Every dated address')
    return data


def moments(d,x):
    den=d['prev_q']
    require(den.shape==x['q'].shape and len(den) in (64,512) and den.min()>0.,'All signed targets')
    pieces={k:x[k]/den for k in LEVELS}
    pieces.update({k:x[k] for k in market.rows.MARKET})
    pieces['change']=pieces['physical']-pieces['prev_physical']
    same(pieces['gate'],pieces['picked']+pieces['flex'])
    same(pieces['change'],pieces['q']-pieces['gate']-.01*pieces['prev_physical'])
    means={k:float(a.mean()) for k,a in pieces.items()}
    spread={}
    for k in SPREAD:
        v=pieces[k].reshape(-1,8)
        spread[k]=float(np.sqrt(np.mean((v-v.mean(1,keepdims=True))**2)))
    same(spread['picked'],0.)
    same(spread['flex'],spread['gate'])
    return dict(means=means,spread=spread)


def average(rows_,mask):
    sub=[z for z,use in zip(rows_,mask,strict=True) if use]
    return {k:{name:float(np.mean([z[k][name] for z in sub])) for name in row} for k,row in sub[0].items()}


def diagnostics(data,truth):
    rise=truth[:,2]>market.scores.EPS
    masks=dict(all=np.ones(22,bool),build=rise,other=~rise)
    output={}
    for arm,blocks in data.items():
        z=[moments(b,x) for b,x in zip(data['D'],blocks,strict=True)]
        output[arm]={k:average(z,mask) for k,mask in masks.items()}
    appointment=[]
    for b,x in zip(data['D'],data['candidate'],strict=True):
        den=b['prev_q']
        gap=x['booking_gap']/den
        appointment.append([np.mean(x['booked']/den),gap.mean(),np.mean(abs(gap)),
                            np.mean(x['booking_cost']),np.mean(gap>1.e-10),np.mean(gap< -1.e-10)])
    output['appointment']={k:dict(zip(('booked','gap','mae','bill','up','down'),
                          np.mean(np.array(appointment)[mask],axis=0).tolist(),strict=True))
                          for k,mask in masks.items()}
    return output


def compare(z,arm,w,baseline):
    return dict(lower_dispersion=z['diagnostics'][arm]['all']['spread']['flex']<
                  w['diagnostics'][baseline]['all']['spread']['flex'],
                lower_exit_mae=z['balance']['current']['build'][arm]['mae']<
                  w['balance']['current']['build'][baseline]['mae'])


def aggregate(base,root,release,which,files):
    stamp=prior.signature(files)
    saved=read(release.PUBLIC)
    release.verify(saved)
    require(saved['summary']['passed']==176,'No scoring selected successes')
    truth,_=out.spread.f.advance.trace.load(root)
    obs=out.survey.observed(base,truth,prior.DAYS)
    data=gather(base,root,release,which)
    result=dict(id=which+1,source=stamp,
                market={k:market.scores.score(truth,market.samples(v)) for k,v in data.items()},
                balance=out.physical(data,truth,obs),diagnostics=diagnostics(data,truth))
    result['relative_to_D']=compare(result,'candidate',result,'D')
    return result


def check(body,release,which,files,reg):
    previous=read(release.PUBLIC)
    release.verify(previous)
    require(previous['summary']['passed']==176 and body['id']==read(reg)['id']==which+1 and
            body['source']==prior.signature(files) and read(reg)['distance']==.01 and
            read(reg)['direction']==1.e-10 and set(body['market'])=={'D','candidate'} and
            body['market']['D']==read(market.PUBLIC)['panels']['D']['market'] and
            body['relative_to_D']==compare(body,'candidate',body,'D'),'Unchanged observations, schedule and tests')
    old=read(out.PUBLIC)
    for kind in out.TYPES:
        for group,n in out.GROUPS.items():
            y=body['balance'][kind][group]
            require(y['D']==old['balance'][kind][group]['D'],'Match D plant exit')
            u=y['candidate']
            # A discrete set can straddle the survey interval without a hit.
            # Its mean can also be closer than every single realization.
            require(u['n']==n and all(type(u[k]) is int and 0<=u[k]<=n
                    for k in ('any_hit','above','below')) and u['any_hit']+u['above']+u['below']<=n and
                    0<=u['mass']<=u['any_hit']/n+1.e-12 and 0.<=u['nearest_mae'] and
                    abs(u['bias'])<=u['mae']+1.e-10<=u['rmse']+2.e-10,'Exit count and distances')
            if kind=='current':
                require(u['nearest_mae']+1.e-12>=(n-u['any_hit'])*.01/n,'Unmatched exit distances')
            same(u['bias']-y['D']['bias'],u['change']['total'])
        a,b,c=[body['balance'][kind][g]['candidate'] for g in out.GROUPS]
        for field in ('bias','mae','mass','nearest_mae'):
            same(a[field],.5*(b[field]+c[field]))
        for field in ('above','below','any_hit'):
            require(a[field]==b[field]+c[field],'All dates accounted for')
    for arm,m in body['market'].items():
        require(0<=m['joint_close']<=m['joint_sign']<=min(m['direction'])<=22 and
                0<=m['calendar_max_builds']<=m['max_builds']<=22 and
                0<=m['calendar_all_build_dates']<=m['calendar_at_least_11']<=1.,'Original gates')
        panel=body['diagnostics'][arm]
        for group,r in panel.items():
            v=r['means']
            same(v['change'],v['q']-v['gate']-.01*v['prev_physical'])
            same(v['gate'],v['flex']+v['picked'])
            same(r['spread']['flex'],r['spread']['gate'])
            require(set(r['spread'])==set(SPREAD) and min(r['spread'].values())>=0.,'Nonnegative RMS')
            if arm=='candidate':
                p=body['diagnostics']['appointment'][group]
                same(p['booked']+p['gap'],v['flex'])
                require(p['booked']>0. and p['bill']>=0. and abs(p['gap'])<=p['mae']+1.e-10 and
                        0<=p['up']<=1.-p['down']+1.e-10<=1.+1.e-10,'Valid booking magnitudes')
        for z,fields in panel['all'].items():
            for k,v in fields.items():
                same(v,.5*(panel['build'][z][k]+panel['other'][z][k]))
    return prior.hash_object(body)


def project(base,root):
    result=aggregate(base,root,prior,703,FILES)
    verify(result)
    return result


def verify(body):
    return check(body,prior,703,FILES,REG)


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
