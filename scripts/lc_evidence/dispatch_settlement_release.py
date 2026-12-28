"""#710. Expected spot, pricing of future exposure and basis errors on the signed trees."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import dispatch_settlement_rows as rows, dispatch_sequence_release as seq
from .record import ROOT, read, require, fingerprints, write_json

REG=ROOT/'references/lc_evidence_dispatch_settlement_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_settlement_20261228.json'
FILES=list(dict.fromkeys([*seq.FILES,seq.PUBLIC,*rows.FILES,REG,Path(__file__).resolve()]))
market,prior,ARMS=seq.market,seq.prior,seq.ARMS
AGENTS=('I','D','F')
CONTROLS=('inventory','free_change','gate','orders')
same=market.same


def signature():
    return prior.hash_object(fingerprints(FILES))


def gather(base,root):
    src=prior.advance.source.review(root)
    menus={a:prior.review(root,a,src) for a in prior.ARMS}
    for a,archive in menus.items():
        require(prior.advance.tally(archive)==read(prior.PUBLIC)['panels'][a],'All original menus')
    solve=market.solve
    stream=solve.s.inputs.generate(base,root,solve.s.RULE,'B',0,1)
    out={a:[] for a in ARMS}
    for index,day in enumerate(seq.DAYS):
        data={a:[] for a in ARMS}
        for k in range(8):
            d,i,j,t,(x,v),seal=next(stream)
            require((d,i)==(day,k),'Entire 22-month pricing sample')
            with solve.s.model.model.installed(t,'both'):
                for a in ARMS:
                    if a=='D':
                        X,V,problem=x,v,None
                        ref=market.original(t,x,v,j)
                    else:
                        f,h,trial,_=menus[a][day,k]
                        require(h['parent']==seal,'Matched histories and signs')
                        problem=solve.model.Contingent(t,x,v,j,a)
                        X,V=solve.load(f,trial['sha'],problem)
                        ref=market.rows.extract(problem,X,V)
                    cell=rows.extract(t,X,V,j,problem)
                    same(cell['logbasis'],ref['basis'])
                    same(cell['inventory'],ref['stock'])
                    same(cell['gate'],ref['gate']/ref['prev_q'])
                    data[a].append(cell)
        for a,pieces in data.items():
            out[a].append({k:np.concatenate([t[k] for t in pieces]) for k in pieces[0]})
        print('pricing',index+1,flush=True)
    require(next(stream,None) is None,'Complete pricing cohort')
    return out


def covariance(x,y):
    return float(np.mean((x-np.mean(x))*(y-np.mean(y))))


def decompose(z):
    require(min(z['P'].min(),z['F'].min(),z['mean'].min())>0.,'Positive quotes and expectations')
    value={k:float(z[k].mean()) for k in (*CONTROLS,'logbasis','outlook','premium_log')}
    normalized={k:z[k]/z['P'] for k in ('growth','premium','spread',
                     *(f'{kind}_{a}' for a in AGENTS for kind in ('risk','limit')))}
    value.update({k:float(x.mean()) for k,x in normalized.items()})
    value.update({f'bound_{a}':float(np.mean(z[f'bound_{a}'])) for a in AGENTS})
    value['relative_sigma']=float(np.mean(np.sqrt(z['variance'])/z['P']))
    sign=market.scores.titles._sign
    value['reversal']=float(np.mean(sign(z['spread'])*sign(z['growth'])<0))
    value['positive_cost']=float(np.mean(z['premium']>seq.EPS))
    for k in CONTROLS:
        for term in ('logbasis','outlook','premium_log'):
            value[f'within_{term}_{k}']=covariance(z[term],z[k])
    return value


def metric(z,obs):
    gap=z-obs
    return dict(n=len(z),bias=float(gap.mean()),mae=float(abs(gap).mean()),
                rmse=float(np.sqrt(np.mean(gap**2))),matches=int(seq.matches(z,obs).sum()))


def panel(arrays,obs,ix):
    x={k:v[ix] for k,v in arrays.items()}
    means={k:float(u.mean()) for k,u in x.items()}
    for k in CONTROLS:
        for term in ('logbasis','outlook','premium_log'):
            means[f'between_{term}_{k}']=covariance(x[term],x[k])
    return dict(means=means,score=metric(x['logbasis'],obs[ix]))


def project(base,root):
    stamp=signature()
    seq.verify(read(seq.PUBLIC))
    actual=seq.obs.targets(base,root)
    obs=actual['basis']
    rise=actual['stock']>seq.EPS
    pairs=np.asarray(seq.pairs(),dtype=int)
    windows={'all':np.arange(22),'build':rise,'other':~rise,'successor':pairs+1}
    models=gather(base,root)
    result={}
    for a,blocks in models.items():
        values=[decompose(z) for z in blocks]
        arrays={k:np.array([v[k] for v in values]) for k in values[0]}
        result[a]={g:panel(arrays,obs,ix) for g,ix in windows.items()}
        if a=='D':
            base_values=arrays
        for name,ix in windows.items():
            raw={k:arrays[k][ix]-base_values[k][ix] for k in ('logbasis','outlook','premium_log')}
            result[a][name]['shift']={k:float(x.mean()) for k,x in raw.items()}
            result[a][name]['rms_shift']={k:float(np.sqrt(np.mean(x*x))) for k,x in raw.items()}
    zero={k:metric(np.zeros_like(obs[ix]),obs[ix]) for k,ix in windows.items()}
    body=dict(id=710,source=stamp,targets=sum(len(z['P']) for z in models['D']),panels=result,
              zero=zero,lag=metric(obs[pairs],obs[pairs+1]))
    verify(body)
    return body


def check_score(row,n):
    require(row['n']==n and 0<=row['matches']<=n and
            abs(row['bias'])<=row['mae']+1.e-10<=row['rmse']+2.e-10,'Signed forecast errors')


def verify(body):
    seq.verify(read(seq.PUBLIC))
    reg=read(REG)
    require(body['id']==reg['id']==710 and reg['tol']==1.e-8 and reg['epsilon']==seq.EPS and
            body['source']==signature() and body['targets']==1856 and set(body['panels'])==set(ARMS),
            'Signed market sample')
    sizes=dict(all=22,build=11,other=11,successor=20)
    old=read(market.PUBLIC)['panels']
    check_score(body['lag'],20)
    for g,n in sizes.items():
        check_score(body['zero'][g],n)
    for a,p in body['panels'].items():
        require(set(p)==set(sizes),'No lost opening')
        for g,n in sizes.items():
            y=p[g]
            check_score(y['score'],n)
            v=y['means']
            require(np.isfinite(list(v.values())).all() and v['relative_sigma']>=0.
                    and all(0<=v[k]<=1. for k in ('reversal','positive_cost','bound_I','bound_D','bound_F')),
                    'Conditional moments and regime probabilities')
            same(v['spread'],v['growth']-v['premium'])
            same(v['logbasis'],v['outlook']-v['premium_log'])
            for o in AGENTS:
                same(v['premium'],v['risk_'+o]+v['limit_'+o])
            for k in CONTROLS:
                for label in ('between','within'):
                    same(v[f'{label}_logbasis_{k}'],v[f'{label}_outlook_{k}']-v[f'{label}_premium_log_{k}'])
            z=y['shift']
            same(z['logbasis'],z['outlook']-z['premium_log'])
            for k,u in z.items():
                same(u,v[k]-body['panels']['D'][g]['means'][k])
                require(abs(u)<=y['rms_shift'][k]+1.e-10,'Change of full pricing policy')
        same(p['all']['score']['rmse'],old[a]['market']['rmse'][3])
        require(p['all']['score']['matches']==old[a]['market']['direction'][3],'Reconcile #690')
        for k,z in p['all']['means'].items():
            if not k.startswith('between_'):
                same(z,.5*(p['build']['means'][k]+p['other']['means'][k]))
    return prior.hash_object(body)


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
