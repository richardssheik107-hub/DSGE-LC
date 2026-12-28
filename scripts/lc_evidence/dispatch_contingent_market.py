"""#690. Market and quantity comparisons of the two fully solved plan menus."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_contingent_release as prior, dispatch_contingent_rows as rows,
               dispatch_contingent_scores as scores, dispatch_spread_release as spread)
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_contingent_market_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_contingent_market_20261228.json'
FILES=list(dict.fromkeys([*prior.FILES,prior.PUBLIC,*rows.FILES,*scores.FILES,*spread.FILES,
                         spread.PUBLIC,REG,Path(__file__).resolve()]))
ARMS=('D',*prior.ARMS)
solve=prior.solve
same=spread.f.same
PHYSICAL=rows.FIELDS[4:]
METRICS=(*rows.MARKET,*PHYSICAL,'change','loss')


def signature():
    return prior.hash_object(fingerprints(FILES))


def original(t,x,v,j):
    p=t.allocation(x[j-1],v[j-1])
    b=t.allocation(x[j],v[j])
    def prev(key):
        return np.repeat(p[key],8)
    growth=[np.log(b[k]/prev(k)) for k in ('spot','q','plant_stock')]
    q=prev('q')
    values=(*growth,np.log(b['forward']/b['spot']),q,prev('planned'),np.zeros_like(q),
            x[j][:,17],b['q'],b['q_sc'],b['q_mica'],b['q_salt'],b['gate_out'],b['picked'],
            b['ds'],b['plant_stock'],prev('plant_stock'),b['inv'],b['c'],prev('c'),b['planned'],
            b['batch_new'],b['unassigned'])
    r=dict(zip(rows.FIELDS,values,strict=True))
    same(r['selected'],r['plan'])
    return r


def gather(base,root):
    source=prior.advance.source.review(root)
    audited={a:prior.review(root,a,source) for a in prior.ARMS}
    for a,r in audited.items():
        require(prior.advance.tally(r)==read(prior.PUBLIC)['panels'][a],'Original reviewed archive')
    output={a:[] for a in ARMS}
    seq=solve.s.inputs.generate(base,root,solve.s.RULE,'B',0,1)
    for day in prior.DAYS:
        data={a:[] for a in ARMS}
        for k in range(8):
            date,pair,j,t,(x,v),seal=next(seq)
            require((date,pair)==(day,k),'Same signed address')
            with solve.s.model.model.installed(t,'both'):
                data['D'].append(original(t,x,v,j))
                for a in prior.ARMS:
                    folder,h,trial,_=audited[a][day,k]
                    require(h['parent']==seal,'Identical opening and inputs')
                    problem=solve.model.Contingent(t,x,v,j,a)
                    X,V=solve.load(folder,trial['sha'],problem)
                    data[a].append(rows.extract(problem,X,V))
        for a in ARMS:
            output[a].append({key:np.concatenate([d[key] for d in data[a]]) for key in rows.FIELDS})
    require(next(seq,None) is None,'All original openings')
    return output


def normalize(record,den):
    result={k:record[k] for k in rows.MARKET}
    result.update({k:record[k]/den for k in PHYSICAL})
    result.update(change=result['physical']-result['prev_physical'],loss=.01*result['prev_physical'])
    return np.column_stack([result[k] for k in METRICS])


def paired(records,baseline,axis):
    mean=[]
    on=[]
    off=[]
    for z,d in zip(records,baseline,strict=True):
        den=d['prev_q']
        a=normalize(z,den)
        b=normalize(d,den)
        sign=np.tile(rows.SIGNS[1::2,axis],len(den)//8)
        same(z['selected'],z['plan']+z['menu']*sign)
        def gap(r):
            return r[sign>0.].mean(0)-r[sign<0.].mean(0)
        mean.append((a-b).mean(0))
        on.append(gap(a))
        off.append(gap(b))
    def avg(r):
        return dict(zip(METRICS,np.mean(r,axis=0).tolist(),strict=True))
    return dict(change=avg(mean),menu_gap=avg(on),original_gap=avg(off),increment=avg(np.subtract(on,off)))


def samples(data):
    return [np.column_stack([z[key] for key in rows.MARKET]) for z in data]


def plans(data,actual):
    result={}
    for label in ('plan','selected'):
        values=[np.column_stack((np.log(z['q']/z[label]),np.log(z['forecast']/z[label]),
                                 np.log(z['forecast']/z['q']))) for z in data]
        x=np.stack([v.mean(0) for v in values])
        maximum=[spread.ranges.bounds(np.array([v[:,j].min() for v in values]),
                                       np.array([v[:,j].max() for v in values]))[1] for j in range(3)]
        result[label]=dict(sd=x.std(0).tolist(),max_any=maximum,
                           rmse=np.sqrt(np.mean((x-actual)**2,axis=0)).tolist(),
                           mean_within_sd=np.sqrt(np.mean([v.var(0) for v in values],axis=0)).tolist())
    return result


def project(base,root):
    stamp=signature()
    before=read(prior.PUBLIC)
    prior.verify(before)
    require(all(z['passed']==176 for z in before['panels'].values()),'Both arms before scoring')
    spread.verify(read(spread.PUBLIC))
    truth,_=spread.f.advance.trace.load(root)
    spread.f.titles.joint.stock._survey(base,truth)
    _,actual=spread.f.observed(base,truth)
    data=gather(base,root)
    old=spread.f.titles.inputs(root)[0]['D']
    for d,q in zip(samples(data['D']),old,strict=True):
        same(d,q)
    panels={a:dict(market=scores.score(truth,samples(x)),plans=plans(x,actual['monthly']))
            for a,x in data.items()}
    effect={a:paired(data[a],data['D'],axis) for a,axis in solve.PLAN['arms'].items()}
    result=dict(id=690,source=stamp,panels=panels,contrasts=effect)
    verify(result)
    return result


def identities(row):
    require(set(row)==set(METRICS) and np.isfinite(list(row.values())).all(),'All physical fields')
    same(row['gate'],row['picked']+row['flex'])
    same(row['change'],row['physical']-row['prev_physical'])
    same(row['change'],row['q']-row['gate']-row['loss'])
    same(row['q'],row['sc']+row['mica']+row['salt'])
    same(row['q'],row['batch']+row['unassigned'])


def verify(body):
    prior.verify(read(prior.PUBLIC))
    old=read(spread.PUBLIC)
    spread.verify(old)
    require(body['id']==read(REG)['id']==690 and body['source']==signature() and
            set(body['panels'])==set(ARMS) and set(body['contrasts'])==set(prior.ARMS) and
            all(r['passed']==176 for r in read(prior.PUBLIC)['panels'].values()),'Both complete cohorts')
    for arm,t in body['panels'].items():
        y=t['market']
        c=y['covariance']
        branch=y['branch_joint_close']
        require(len(y['direction'])==len(y['rmse'])==4 and min(y['rmse'])>=0. and
                0<=y['joint_close']<=y['joint_sign']<=min(y['direction'])<=max(y['direction'])<=22 and
                0<=y['build_hits']<=min(11,y['max_builds']) and 0<=y['calendar_max_builds']<=y['max_builds']<=22
                and 0<=y['calendar_all_build_dates']<=y['calendar_at_least_11']<=1.
                and (y['calendar_at_least_11']>0.)==(y['calendar_max_builds']>=11)
                and 0<=branch['mass']<=branch['support']/22+1.e-12<=1.+1.e-12 and
                np.isfinite(list(c.values())).all(),'Joint directions and conditional support')
        same(c['independent'],c['between']+21./22*c['within'])
        plans=t['plans']
        for x in plans.values():
            require(set(x)=={'sd','max_any','rmse','mean_within_sd'} and
                    all(len(v)==3 and np.isfinite(v).all() and min(v)>=0. for v in x.values()),
                    'Midpoint and selected target records')
        for k in plans['plan']:
            same(plans['plan'][k][2],plans['selected'][k][2])
        if arm=='D':
            same(np.array(plans['plan']['max_any']),
                 np.array([v['max_any'] for v in old['groups']['all']['panels']['D']['sd']]))
            same(c['calendar'],read(spread.draw.PUBLIC)['panels']['D']['exact']['calendar'])
            require(plans['plan']==plans['selected'],'No contingent choices in D')
    for z in body['contrasts'].values():
        for p in z.values():
            identities(p)
        for k in METRICS:
            same(z['increment'][k],z['menu_gap'][k]-z['original_gap'][k])
        for k in ('prev_orders','prev_q','prev_physical','plan','menu','picked'):
            same(z['menu_gap'][k],0.)
            same(z['original_gap'][k],0.)
        same(z['change']['plan'],z['change']['selected'])
        same(z['menu_gap']['selected'],2.*z['change']['menu'])
        same(z['increment']['gate'],z['increment']['flex'])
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
