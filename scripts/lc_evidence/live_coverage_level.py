"""#467. Absolute stock coverage of the frozen physical decisions in #452."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import live_dated_children as c
from .record import (ROOT,VERIFY,digest,read,mapped,months,intake,rows,check_hashes,require,
                     fingerprints,private_directory,write_json,finish)

DOC = ROOT/'references/lc_evidence_live_coverage_level_20261225.json'
require(digest(DOC,True)=='499be04bd3b7149e846931d5868793d42ecbdfbbd042d75199920a433668fcd5',
        'Registration changed')
OUT,P = VERIFY/DOC.name,read(DOC)
PIN = {k:VERIFY/('lc_evidence_'+k+'_20261225.json') for k in P['sources']}
FILES = list(dict.fromkeys([*c.FILES,DOC,*PIN.values(),Path(__file__).resolve()]))
DATES = [m for m in months(*P['dates']) if m!=P['exclude']]
PAIRED = [m for m in DATES if m<=P['paired_end']]
EPS = P['tol']
METHOD = ('prior','kernel')
GROUPS = ('all','dynamic')
MATCH = [('paired','steel'),('paired','smm'),('long','steel')]
SCOPES = ('matched','primary','band')
BOOK = ('levels.csv','forecasts.csv','support.csv','scores.csv','bounds.csv')


def equal(x,y):
    np.testing.assert_allclose(np.asarray(x,dtype=float),np.asarray(y,dtype=float),atol=1.e-11,rtol=1.e-11)


def sources(study,v):
    def get(key,folder,file):
        area = '真实校准_20261225' if key.startswith('emp_') else '实据校核_20261225'
        return rows(study/area/(folder+v)/file,read(PIN[key])['local_sha256'][file])
    for key,f in PIN.items():
        require(digest(f,True)==P['sources'][key],'Changed source '+key)
    notices = mapped(get('live_plan','排产','issues.csv'),'target')
    market = mapped(get('emp_market','市场','monthly.csv'),'month')
    routes = mapped(get('emp_routes','工艺','routes.csv'),'month')
    home = study/'第一阶段_产业依据与方程检验/研究复核'
    monthly = mapped(intake(home,'monthly_context.csv'),'month')
    labels = mapped([r for r in get('live_inventory_clock','厂库月界','labels.csv')
                     if r['archive']=='intake'],'month')
    prior = get('live_stock_target','库存目标','links.csv')
    require(len(prior)==182 and sorted(set(x['month'] for x in prior))[:12]==PAIRED,
            'Same matched months')
    visible = get('live_dated_children','消息更新','response.csv')
    response = {(x['name'],x['method'],x['month']):x for x in visible
                if x['leg']=='same' and x['quote']=='spot_close' and x['method'] in METHOD}
    require(len(response)==616,'Fixed both curves')
    levels = []
    for t in DATES:
        r,a,p = market[t],routes[t],notices[t]
        require(p['forecast'][:10]<r['day']<p['release'][:10] and r['published'][:7]>t,
                'Contemporaneous quantities not used as inputs')
        primary = sum(float(a[k+'_t']) for k in ('sc','mica','salt'))
        equal(primary,r['q'])
        for survey in ('steel','smm') if t in PAIRED else ('steel',):
            if survey=='steel':
                label,posterior = '',r['published']
                right = stock = float(r['mysteel'])
                q,h = float(p['reported']),float(p['actual_half'])
            else:
                b = labels[t]
                label,posterior = b['last_label'],b['right_label']
                require(label[:7]==t==r['smm_label'][:7] and label==r['smm_label'] and
                        label<=posterior and b['right'],'Two weekly observations')
                stock,right = float(b['last']),float(b['right'])
                equal(stock,r['smm'])
                q,h = float(monthly[t]['lc_output_t']),0.
                equal(q,float(a['recycle_t'])+primary)
            require(min(stock,right,q-h,primary-1.5)>0 and h>=0,'Physical amount')
            lower = min(stock,right)/max(q+h,primary+1.5)
            upper = max(stock,right)/min(q-h,primary-1.5)
            require(lower<=min(stock/q,stock/primary) and upper>=max(stock/q,stock/primary),
                    'Optimistic combined envelope')
            levels.append(dict(month=t,survey=survey,forecast=p['forecast'],quote=r['day'],
                     measured=label,published_or_right=posterior,inventory=stock,other=right,
                     output=q,half=h,original=primary,matched=stock/q,primary=stock/primary,
                     low=lower,high=upper))
    return levels,response


def ratios(w,q,own,client):
    """First weight the ratios, then compute and reconcile the separate ratio of means."""
    require(w.ndim==2 and w.shape[1]==len(q)==len(own)==len(client)
            and np.min(w)>0 and min(q.min(),own.min())>0 and client.min()>=0,'Positive support')
    equal(w.sum(1),1.)
    total = own+client
    low = w@(own/q)
    high = w@(total/q)
    quantity = w@q
    no_client = (w@own)/quantity
    full = (w@total)/quantity
    equal(high-low,w@(client/q))
    qw = w*q[None,:]/quantity[:,None]
    equal(qw@(total/q),full)
    equal(qw@(own/q),no_client)
    require(np.all(low<=high+EPS) and np.all(no_client<=full+EPS)
            and np.min([low.min(),no_client.min()])>=(own/q).min()-EPS
            and max(high.max(),full.max())<=(total/q).max()+EPS,'Mixture bounds')
    return np.column_stack((low,high,no_client,full,quantity,w@total))


def recover(study,v,archive,reference):
    cases = c.validate(read(c.OUT))['cases']
    plan,_ = c.sc.sources()
    dates,_,inputs,shifts,_ = c.load(study,v)
    active,signal,sigma = shifts['close']
    require(len(cases)==14 and list(dates)==DATES and active.all(),'Common valid dates')
    a = inputs['spot_close']
    out,witness = [],[]
    last = None
    for ref,(tag,mode,h,j,source,_) in zip(cases,plan,strict=True):
        if last!=(tag,mode,h):
            if last:
                del t,x,policy
            t,x,policy,key = c.sc.recovered(study,v,archive,tag,mode,h)
            last = tag,mode,h
        name = ref['name']
        require(key==ref['source']==source and name==f'{tag}_{mode}_{h}_{j}' and
                j+1<len(policy)-1,'Same saved parent and dynamic child')
        z,raw = c.layer(t,x,policy,j)
        g = t.allocation(x[j+1],policy[j+1])
        q,inventory,own,client = g['q'],g['physical'],g['inv']+g['earmarked'],g['client']
        equal(own+client,inventory)
        require(np.min(g['inv'])>=-EPS and min(g['earmarked'])>=0 and len(q)==8**(j+1),
                'Unchanged stock ledger')
        lo,hi = own/q,inventory/q
        dynamic = j+2<h
        witness.append(dict(name=name,dynamic=int(dynamic),artifact=key,branches=len(q),
                            lower=min(lo),upper=max(hi),floor=min(hi),own_max=max(lo)))
        base = c.sc.probabilities(z,a[:,1],a[:,0],'both')
        for method in METHOD:
            weights = []
            for i in range(len(dates)):
                score = c.likelihood(raw[:,:,0],signal[i,0],sigma[i],method)
                mass = base[i,:,None]*score
                weights.append(mass.ravel()/mass.sum())
            weights = np.stack(weights)
            saved = [reference[name,method,m] for m in DATES]
            equal(np.column_stack([weights@raw.reshape(-1,4),1./np.square(weights).sum(1),
                                   signal[:,0],sigma]),
                  [[float(s[k]) for k in ('x','quantity','stock','basis','ess','shift','sigma')]
                   for s in saved])
            for month,levels in zip(DATES,ratios(weights,q,own,client),strict=True):
                out.append(dict(name=name,method=method,month=month,**dict(zip(
                        ['own','physical','own_means','means','q','inventory'],levels,strict=True))))
        print('Verified',name,len(q),flush=True)
    require(len(out)==616 and sum(d['branches'] for d in witness)==172032
            and sum(d['dynamic'] for d in witness)==4,'All verified layers')
    return out,witness


def distances(left,right,lower,upper):
    """Conservative distance between nonempty intervals, in units of production months."""
    require(np.all(left<=right+EPS) and np.all(lower<=upper+EPS),'Ordered endpoints')
    short = np.maximum(0.,left-upper)
    excess = np.maximum(0.,lower-right)
    return dict(above=int((short>EPS).sum()),below=int((excess>EPS).sum()),
                shortage=float(short.mean()),floor=float(np.sqrt(np.mean((short+excess)**2))))


def shared(left,right,own,full):
    """Allow the same client share at every date; never optimize fit to realized prices."""
    require(np.all(full>=own-EPS),'Only a reduction in measured inventory')
    span = full-own
    active = span>0.
    if np.any((~active)&((left>full+EPS)|(right<own-EPS))):
        return False
    low = max([0.,*((left[active]-EPS-own[active])/span[active])])
    high = min([1.,*((right[active]+EPS-own[active])/span[active])])
    return bool(low<=high)


def score(left,right,measured,series):
    low,full,other_low,other = map(lambda k:np.array([r[k] for r in series]),
                                  ('own','physical','own_means','means'))
    rms = lambda y:float(np.sqrt(np.mean(y*y)))
    b = distances(left,right,low,full)
    d = distances(left,right,other_low,other)
    return dict(mean=full.mean(),own=low.mean(),ratio=other.mean(),absolute=np.mean(abs(full-other)),
                bias=np.mean(full-measured),rmse=rms(full-measured),alternative=rms(other-measured),
                shared=int(shared(left,right,low,full)),
                ratio_shared=int(shared(left,right,other_low,other)),
                **b,**{'ratio_'+k:v for k,v in d.items()})


def summarise(r):
    names = ('mean','own','ratio','absolute','bias','rmse','alternative',
             'above','below','shortage','floor','ratio_above','ratio_below','ratio_shortage','ratio_floor')
    counts = ('above','below','ratio_above','ratio_below')
    def column(k):
        vals = [x[k] for x in r]
        return [f(vals) if k in counts else round(float(f(vals)),2) for f in (min,max)]
    return {**{k:column(k) for k in names},
            **{k:sum(x[k] for x in r) for k in ('shared','ratio_shared')}}


def evaluate(levels,forecasts,support):
    index = {(r['name'],r['method'],r['month']):r for r in forecasts}
    ledger,cases,bands = [],[],[]
    require(len(index)==len(forecasts),'Unique forecasts')
    for group in GROUPS:
        chosen = [s for s in support if group=='all' or s['dynamic']]
        lo,hi,physical = (f(x[k] for x in chosen) for f,k in
                          ((min,'lower'),(max,'upper'),(min,'floor')))
        for (window,survey),scope in product(MATCH,SCOPES):
            dates = PAIRED if window=='paired' else DATES
            rows0 = [x for x in levels if x['survey']==survey and x['month'] in dates]
            require([x['month'] for x in rows0]==dates,'Calendar alignment')
            measured = np.array([x[scope if scope!='band' else 'matched'] for x in rows0])
            left = np.array([x['low'] for x in rows0]) if scope=='band' else measured
            right = np.array([x['high'] for x in rows0]) if scope=='band' else measured
            common = dict(group=group,window=window,survey=survey,scope=scope)
            oracle = distances(left,right,lo,hi)
            for i,m in enumerate(dates):
                bands.append(dict(**common,month=m,low=left[i],high=right[i],bottom=lo,top=hi,
                                  short=max(0.,left[i]-hi),surplus=max(0.,lo-right[i])))
            estimates = {}
            for method in METHOD:
                sample = []
                for s in chosen:
                    v = [index[s['name'],method,m] for m in dates]
                    metrics = score(left,right,measured,v)
                    ledger.append(dict(**common,name=s['name'],method=method,**metrics))
                    sample.append(metrics)
                    for k in ('above','below','floor','shortage'):
                        require(min(metrics[k],metrics['ratio_'+k])+EPS>=oracle[k],'Raw support bound')
                estimates[method] = summarise(sample)
            cases.append(dict(**common,n=len(dates),observed=round(float(measured.mean()),2),
                         support=[round(float(x),2) for x in (lo,physical,hi)],
                         oracle={k:round(x,2) for k,x in oracle.items()},**estimates))
    return cases,ledger,bands


def calculate(study,v,archive):
    levels,reference = sources(study,v)
    forecasts,support = recover(study,v,archive,reference)
    cases,scores,bands = evaluate(levels,forecasts,support)
    tables = dict(zip(BOOK,(levels,forecasts,support,scores,bands),strict=True))
    r = dict(id=467,sha256_lf=fingerprints(FILES),records={k:len(v) for k,v in tables.items()},
             groups={grp:dict(count=sum(1 for s in support if grp=='all' or s['dynamic']),
                              states=sum(s['branches'] for s in support if grp=='all' or s['dynamic']))
                     for grp in GROUPS},cases=cases)
    return r,tables


def validate(r):
    check_hashes(r,FILES)
    require(set(r)=={'id','replicas','sha256_lf','records','groups','cases','local_sha256'}
            and r['id']==467 and r['replicas']==['A','B'] and
            r['groups']==dict(all=dict(count=14,states=172032),dynamic=dict(count=4,states=16384))
            and r['records']==dict(zip(BOOK,(34,616,14,324,276),strict=True))
            and set(r['local_sha256'])==set(BOOK) and all(len(bytes.fromhex(h))==32
                    for h in r['local_sha256'].values()),'Complete ledger')
    coarse = lambda x:type(x) in (int,float) and np.isfinite(x) and x==round(x,2)
    valid = lambda n,v:type(v) is int and 0<=v<=n
    require(len(r['cases'])==18,'Full comparison')
    for x,(group,(window,survey),scope) in zip(r['cases'],product(GROUPS,MATCH,SCOPES),strict=True):
        n = 12 if window=='paired' else 22
        require(set(x)=={'group','window','survey','scope','n','observed','support','oracle',*METHOD}
                and (x['group'],x['window'],x['survey'],x['scope'],x['n'])==(group,window,survey,scope,n)
                and coarse(x['observed']) and x['observed']>0. and len(x['support'])==3 and
                x['support']==sorted(x['support']) and all(coarse(v) and v>=0. for v in x['support']),
                'No branch or dated values')
        p = x['oracle']
        require(set(p)=={'above','below','shortage','floor'} and valid(n,p['above']) and
                valid(n-p['above'],p['below']) and 0<=p['shortage']<=p['floor']
                and all(coarse(v) for v in p.values()),'Conservative support')
        for m in METHOD:
            v = x[m]
            require(set(v)=={'mean','own','ratio','absolute','bias','rmse','alternative','shared','ratio_shared',
                 *p,*['ratio_'+k for k in p]},'Aggregate only')
            for k,a in v.items():
                if k in ('shared','ratio_shared'):
                    require(valid(r['groups'][group]['count'],a) and
                            (not (p['above'] or p['below']) or not a),'Common customer share')
                else:
                    require(len(a)==2 and a[0]<=a[1] and all(coarse(z) for z in a)
                            and (k=='bias' or a[0]>=0.),'Rounded ranges')
            for prefix in ('','ratio_'):
                for k in p:
                    bounds = v[prefix+k]
                    require(bounds[0]>=p[k] and (k not in ('above','below') or
                             all(valid(n,z) for z in bounds)),'Forecast subset')
            require(v['mean'][1]<=x['support'][-1] and v['ratio'][1]<=x['support'][-1]
                    and v['own'][1]<=v['mean'][1] and v['rmse'][0]>=v['floor'][0]
                    and v['alternative'][0]>=v['ratio_floor'][0],'Level checks')
    return r


def run(study,v,archive,dest,match=None,publish=False):
    require(not dest.resolve().is_relative_to(ROOT) and not archive.resolve().is_relative_to(ROOT)
            and (match is not None)==(v=='B') and (not publish or match),'A then B; private outputs')
    r,tables = calculate(study,v,archive)
    result = finish(private_directory(dest),r,tables)
    final = validate(dict(result,replicas=['A','B']))
    if match:
        require(match.resolve()!=dest.resolve() and read(match/'audit.json')==result and all(
                digest(match/f)==h for f,h in result['local_sha256'].items()),'Two source versions')
        if OUT.exists():
            require(read(OUT)==final,'Conflicting prior result')
        elif publish:
            write_json(OUT,final)
    print('Verified',v,r['records'])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--version',choices=('A','B'),required=True)
    cli.add_argument('--archive',type=Path,required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--match',type=Path)
    cli.add_argument('--public',action='store_true')
    a = cli.parse_args()
    run(a.study,a.version,a.archive,a.dest,a.match,a.public)
