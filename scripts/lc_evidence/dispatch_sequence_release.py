"""#708. Follow each realization into its next decision without a monthly reset."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_sequence_targets as obs, dispatch_sequence_rows as rows,
               dispatch_contingent_market as market)
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_sequence_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_sequence_20261228.json'
OLD=ROOT/'docs/validation/lc_evidence_dispatch_review_20261227.json'
FILES=list(dict.fromkeys([*obs.FILES,*rows.FILES,*market.FILES,market.PUBLIC,OLD,REG,Path(__file__).resolve()]))
DAYS=obs.DAYS
ARMS=market.ARMS
EPS=1.e-10
GAP=.01
EVENTS=('2025-08','2026-04','2026-05')
TESTS=('pq','both','close','primary','pq_daily','primary_daily','split','routes','route_close',
       'split_price','line_market','first','second')
LADDER=('price','spodumene','split','production','draw','reversal','daily','own_growth','toll_growth')
prior=market.prior


def signature():
    return prior.hash_object(fingerprints(FILES))


def pairs():
    out=[i for i in range(len(DAYS)-1) if obs.quarter.previous(DAYS[i+1])==DAYS[i]]
    require(len(out)==20 and all(DAYS.index(d) in out for d in EVENTS),'Natural two-month windows only')
    return out


def matches(z,y):
    sign=market.scores.titles._sign
    return sign(z)==sign(y)


def score(z,y):
    """All comparisons in a row use both realized months of that row."""
    ds=y['days']
    p,q,s,b=[matches(z[k],y[k]) for k in rows.MARKET]
    rp=matches(z['output'],y['primary'])
    qd=matches(z['output']+ds,y['output']+ds)
    rd=matches(z['output']+ds,y['primary']+ds)
    a,c,l=[matches(z[k]+ds,y[k]+ds) for k in rows.ROUTES]
    four=p&q&s&b
    within=np.logical_and.reduce([abs(z[k]-y[k])<=GAP for k in rows.MARKET])
    tight=np.logical_and.reduce([abs(z[k]-y[k])<=GAP for k in rows.ROUTES])
    both=lambda cond:cond.all(axis=1)
    masks=(both(p&q),both(four),both(four&within),both(p&rp&s&b),both(p&qd),both(p&rd),
           both(a&c),both(a&c&l),both(a&c&l&tight),both(p&a&c),both(a&c&l&four),four[:,0],four[:,1])
    return {k:float(u.mean()) for k,u in zip(TESTS,masks,strict=True)}


def event(z,days):
    """August price and route divergence, then follow the same plant and signs."""
    first=z['spot'][:,0]>EPS
    sc=first&(z['sc'][:,0]+days[0]>EPS)
    split=sc&(z['mica'][:,0]+days[0]<-EPS)
    build=split&(z['output'][:,0]+days[0]>EPS)
    draw=build&(z['stock'][:,0]<-EPS)
    fall=draw&(z['spot'][:,1]<-EPS)
    sustain=fall&(z['output'][:,1]+days[1]>EPS)
    ratio=np.exp(days[0])
    own=ratio*z['own_sc'][:,0]-z['prev_own_sc'][:,0]
    toll=ratio*z['toll_sc'][:,0]-z['prev_toll_sc'][:,0]
    flags=(first,sc,split,build,draw,fall,sustain,split&(own>EPS),split&(toll>EPS))
    results={k:float(v.mean()) for k,v in zip(LADDER,flags,strict=True)}
    return results


def flow(z,days):
    """Separate gross output, gate and ownership on all model paths with the split."""
    flag=(z['spot'][:,0]>EPS)&(z['sc'][:,0]+days[0]>EPS)&(z['mica'][:,0]+days[0]<-EPS)
    if not flag.any():
        return None
    u={k:v[flag] for k,v in z.items()}
    a=u['prev_q'][:,0]
    result={}
    for k in ('q','orders','gate','picked','flex','unassigned','toll'):
        result[k]=float(((u[k][:,1]*np.exp(days[1])-u[k][:,0])/a).mean())
    for k in ('physical','free'):
        result[k]=float(((u[k][:,1]-u[k][:,0])/a).mean())
    result['nonfree']=result['physical']-result['free']
    return result


def signed(base,root):
    src=prior.advance.source.review(root)
    menus={a:prior.review(root,a,src) for a in prior.ARMS}
    for a,archive in menus.items():
        require(prior.advance.tally(archive)==read(prior.PUBLIC)['panels'][a],'All original menus')
    solve=market.solve
    stream=solve.s.inputs.generate(base,root,solve.s.RULE,'B',0,1)
    take=pairs()
    for i,day in enumerate(DAYS):
        data={a:[] for a in ARMS}
        for k in range(8):
            d,index,j,t,(x,v),seal=next(stream)
            require((d,index)==(day,k),'All dates and paired signs')
            if i not in take:
                continue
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
                    block=rows.extract(t,X,V,j,problem)
                    opened=(problem or t).allocation(X[j-1],V[j-1])
                    for name in set(ref)&set(block):
                        # #690 stores line tonnes, #708 the log change per line.
                        previous=ref[name]
                        if name in rows.ROUTES:
                            previous=np.log(previous/np.repeat(opened['q_'+name],8))
                        np.testing.assert_allclose(block[name][:,0],np.repeat(previous,8),
                                                   atol=EPS,rtol=0.,err_msg=name)
                    data[a].append(block)
        if i in take:
            yield i,{a:{name:np.concatenate([t[name] for t in items]) for name in rows.FIELDS}
                     for a,items in data.items()}
    require(next(stream,None) is None,'No other dates')


def project(base,root):
    stamp=signature()
    market.verify(read(market.PUBLIC))
    actual=obs.targets(base,root)
    outputs={a:dict(paths=0,events={},checks=[]) for a in ARMS}
    for i,trees in signed(base,root):
        y={k:v[i:i+2] for k,v in actual.items()}
        for a,z in trees.items():
            dst=outputs[a]
            values=score(z,y)
            n=len(z['spot'])
            require(n==(4096 if DAYS[i]=='2026-03' else 512),'Equal pair weights with one delayed opening')
            dst['paths']+=n
            dst['checks'].append(values)
            if DAYS[i] in EVENTS:
                dst['events'][DAYS[i]]=values
            if DAYS[i]==EVENTS[0]:
                dst['august']=event(z,y['days'])
                dst['flow']=flow(z,y['days'])
        print('reviewed pairs',len(outputs['D']['checks']),flush=True)
    for dst in outputs.values():
        checks=dst.pop('checks')
        require(len(checks)==20,'Every natural pair')
        dst['support']={k:sum(v[k]>0. for v in checks) for k in TESTS}
        dst['mass']={k:float(np.mean([v[k] for v in checks])) for k in TESTS}
    result=dict(id=708,source=stamp,panels=outputs)
    verify(result)
    return result


def verify(body):
    market.verify(read(market.PUBLIC))
    reg=read(REG)
    require(body['id']==reg['id']==708 and body['source']==signature() and reg['epsilon']==EPS and
            list(EVENTS)==reg['events'] and reg['distance']==GAP and reg['pairs']==len(pairs()) and
            set(body['panels'])==set(ARMS),'Frozen tree and sequence clocks')
    old=read(OLD)['markets']['i1_near']['both']['markets']
    for arm,d in body['panels'].items():
        require(d['paths']==reg['addresses']==13824 and set(d['events'])==set(EVENTS) and
                set(d['mass'])==set(d['support'])==set(TESTS),'All paired histories')
        if arm=='D':
            for key,k in (('steel','both'),('primary','primary')):
                require(old[key]['matching_path'][1]==d['support'][k],'Match original #625 direction count')
        for k,m in d['mass'].items():
            require(0<=m<=d['support'][k]/20.+EPS<=1.+EPS and
                    m>=d['support'][k]/(20*4096.),'Equal window weights')
        for z in [d['mass'],d['support'],*d['events'].values()]:
            require(set(z)==set(TESTS) and min(z.values())>=0. and
                    z['close']<=z['both']<=min(z['pq'],z['first'],z['second']) and
                    z['line_market']<=min(z['routes'],z['both'],z['split_price']) and
                    z['route_close']<=z['routes']<=z['split'] and z['split_price']<=z['split'],
                    'Same row and both dates')
        a=d['august']
        require(set(a)==set(LADDER) and 1.>=a['price']>=a['spodumene']>=a['split']>=a['production']
                >=a['draw']>=a['reversal']>=a['daily']>=0. and
                min(a['own_growth'],a['toll_growth'])>=0. and max(a['own_growth'],a['toll_growth'])<=a['split']
                and (d['flow'] is None)==(a['split']==0.),'Nested route and offtake event')
        if d['flow']:
            f=d['flow']
            require(abs(f['gate']-f['flex']-f['picked'])<=EPS and
                    abs(f['physical']-f['free']-f['nonfree'])<=EPS,'Paired implied offtake')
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
