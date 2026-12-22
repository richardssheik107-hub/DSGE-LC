"""Same LC contract, staggered ticks and expiry. All fitted replays are retrospective."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import expiry_clock as ec
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_quote_alignment_20261223.json'
FILES = list(dict.fromkeys([*ec.FILES,ec.OUT,Path(__file__).resolve()]))
K = [1,2,3,5]
PRICES = ['close','settle']
TIMES = ['early','fixed','late','trailing']
PLAN = dict(observations=20,day=10,window=[-1,0,1,2,3,4,5],first_year=11,horizon=K,minimum_contracts=8,
            width_minutes=[0,5,15,30,60,120,180,360],prices=PRICES,delivery=TIMES,bounds=['spot','staggered','intraday'],
            units='100 log. Real historical observations use quote-month CPI and expiry-month CPI. '
                  'All forecast comparisons use nominal prices. Forecast gain is loss without minus with.',
            support='Twenty verified links from 79. For one-day replay use origins ten to fourteen, '
                    'one outcome per date. Hold out one contract at a time in the expanding replay. '
                    'Daily closing and indicative settlement have no certified intraday time or vintage. '
                    'Exploratory. No causal or parameter claim. Alternative expiry dates, lead spots '
                    'and attainable interval bounds are ex post comparisons only.')


def cc(x,y):
    return (x-x.mean())@(y-y.mean())


def rho(x,y):
    a,b = np.ravel(x),np.ravel(y)
    den = np.sqrt(cc(a,a)*cc(b,b))
    require(a.shape==b.shape and den>1e-12,'Covariance inputs')
    return float(cc(a,b)/den)


def paired(x,y):
    """Remove one row (entire contract for stacked daily changes)."""
    a = [rho(x[j!=np.arange(len(x))],y[j!=np.arange(len(x))]) for j in range(len(x))]
    return [rho(x,y),min(a),max(a)]


def loss(y,pred,baseline=None):
    """Elementwise historical gains in log points. Subsamples omit scores without refitting."""
    r = y if baseline is None else y-baseline
    e = y-pred
    a = abs(r)-abs(e)
    by_contract = a.reshape(len(y),-1).mean(1)
    leave = (by_contract.sum()-by_contract)/(len(y)-1)
    return dict(n=y.size,base=float(abs(r).mean()),gain=float(a.mean()),
                mse=float((r*r-e*e).mean()),wins=int((a>1e-12).sum()),
                low=float(leave.min()),high=float(leave.max()))


def lead_replay(own,other,b,dates,log):
    """Forecast tomorrow from today's changes and yesterday's basis. Never train within a contract."""
    n,m = own.shape
    require(own.shape==other.shape==(n,6) and b.shape==(n,m+1) and dates.shape==b.shape,
            'Daily panels')
    days = dates[:,1:-1]
    outcomes = dates[:,2:]
    require(len(np.unique(outcomes))==n*5 and (dates[:,:-1]<dates[:,1:]).all() and
            (outcomes[:-1,-1]<days[1:,0]).all(),'Overlapping daily labels')
    x = np.stack([np.ones_like(own[:,:-1]),own[:,:-1],b[:,:-2],other[:,:-1]],axis=-1)
    y = own[:,1:]
    warm = PLAN['minimum_contracts']
    require(n>=warm+3,'Training span')
    base,update = [],[]
    for i in range(warm,n):
        train = y[:i].ravel()
        require(outcomes[i-1,-1]<days[i,0],'Unpublished label')
        for k,group in [(3,base),(4,update)]:
            mat = x[:i,:,:k].reshape(-1,k)
            coeff,_,rank,_ = np.linalg.lstsq(mat,train,rcond=None)
            require(rank==k,'Daily projection')
            group.append(x[i,:,:k]@coeff)
        for j in range(5):
            log.append(dict(index=i,day=days[i,j],label=outcomes[i,j],trained=len(train),
                            last=outcomes[i-1,-1],target=y[i,j],base=base[-1][j],plus=update[-1][j]))
    values = np.array([y[warm:],base,update])
    def score(s):
        target,ref,pred = values[:,:,s]
        return dict(added=loss(target,pred,ref),vs_zero=loss(target,pred))
    return dict(r=paired(other[:,:-1],y),single=paired(other[:,0],y[:,0]),
                full=score(slice(None)),tenth=score(0),alternate=score(slice(0,None,2)))


def lower(g,b,spot_box,future_box,keep=None):
    """Exact minimum centered product. Coordinatewise concavity in spot, affinity in F.
    Fix endpoints of every retained run to determine the adjusted growth mean.
    For each ending spot, the best preceding spot follows a two-state recursion.
    """
    n = len(g)
    if keep is None:
        keep = np.ones(n,dtype=bool)
    require(b.shape==g.shape==(n,) and spot_box.shape==(n+1,2) and future_box.shape==(n,2)
            and (spot_box[:,0]<=spot_box[:,1]).all() and (future_box[:,0]<=future_box[:,1]).all()
            and keep.shape==(n,) and keep.sum()>=3,'Support')
    # Sum over retained changes telescopes to a linear combination of boundary levels.
    edge = np.diff(np.r_[0,keep.astype(int),0])*(-1)
    ends = np.flatnonzero(edge)
    require(len(ends)<=4,'Expected at most two runs')
    best = float('inf')
    for chosen in product([0,1],repeat=len(ends)):
        fixed = dict(zip(ends,chosen))
        avg = (g[keep].sum()+edge[ends]@spot_box[ends,list(chosen)])/keep.sum()
        options = [fixed[0]] if 0 in fixed else [0,1]
        states = {j:(0.,[j],[]) for j in options}
        for i in range(n):
            move = {}
            for j in [fixed[i+1]] if i+1 in fixed else [0,1]:
                u = spot_box[i+1,j]
                candidates = []
                for prev,(cost,path,hedge) in states.items():
                    z = g[i]+u-spot_box[i,prev]-avg if keep[i] else 0.
                    h = int(z<0)
                    candidates.append((cost+z*(b[i]-u+future_box[i,h]),path+[j],hedge+[h]))
                move[j] = min(candidates)
            states = move
        value,a,c = min(states.values())
        if value<best:
            best = value
            ds = spot_box[np.arange(n+1),a]
            df = future_box[np.arange(n),c]
    left,right = (g+np.diff(ds))[keep],(b+df-ds[1:])[keep]
    close(best,cc(left,right),1.e-9)
    return float(best),ds,df


def box(p,f,g,b,range_f,k,typ,detail):
    shifted = p[:,1:k+2]-p[:,1,None]
    spot = np.column_stack([shifted.min(1),shifted.max(1)])
    rev = f[:,:2]-f[:,1,None]
    options = dict(spot=np.zeros_like(rev),staggered=np.sort(rev,axis=1),
                   intraday=range_f-f[:,1,None])
    low = options[typ]
    den = np.sqrt(cc(g,g)*cc(b,b))
    value,ds,df = lower(g,b,spot,low)
    for i in range(len(g)):
        detail.append(dict(scenario=typ,k=k,index=i,prior=ds[i],current=ds[i+1],future=df[i],
                           adjusted_g=g[i]+ds[i+1]-ds[i],adjusted_b=b[i]+df[i]-ds[i+1]))
    leave = []
    if k==1:
        for j in range(len(g)):
            obs = np.arange(len(g))!=j
            leave.append(lower(g,b,spot,low,obs)[0]/den)
    return dict(minimum=value/den,leave=[min(leave),max(leave)] if leave else [],
                witness=rho(g+np.diff(ds),b+df-ds[1:]))


def logs(a):
    z = np.array(a,dtype=float)
    require(np.isfinite(z).all() and z.min()>0,'Positive level')
    return 100*np.log(z)


def build(src):
    main,spot,bars,sessions,cpi,counts = src
    ref = ec.validate(read(ec.OUT))
    require(counts==ref['counts'],'Review source')
    dates = np.array([sessions[z['day'][:7]][8:15] for z in main])
    require(dates.shape==(21,7) and list(dates[:,1])==[r['day'] for r in main],'Quote window')
    cp = logs([cpi[r['day'][:7]][0] for r in main])
    p = logs([[spot[d] for d in row] for row in dates])
    cp_end = logs([cpi[r['end'][:7]][0] for r in main[1:]])
    g = np.diff(p[:,1]-cp)
    dst,info,rows = [],[],[]
    for i,z in enumerate(main[1:]):
        c,end = z['contract'],z['end']
        target = sessions[end[:7]]
        days = dates[i+1]
        require(days[-1]<target[5]<target[9]==end and target[10]>end,'Fixed expiry')
        require(end[:4]==('2024' if i<PLAN['first_year'] else '2025'),'Delivery month')
        dst.append([spot[target[8]],spot[end],spot[target[10]],np.mean([spot[d] for d in target[5:10]])])
        a = []
        for j,d in enumerate(days):
            r = bars[c,d]
            quote = [float(r[key]) for key in ['close_price','settlement_raw','low_price','high_price']]
            close(quote[1],float(r['settlement_price']))
            require(float(r['volume'])>0 and r['expiry_rule_proxy']==end and
                    r['settlement_flag']=='in_range' and
                    all(0<quote[2]<=q<=quote[3] for q in quote[:2]),'Daily quote')
            a.append(quote)
            rows.append(dict(index=i,contract=c,expiry=end,early_date=target[8],late_date=target[10],
                             day=d,k=j-1,previous_tenth=dates[i,1],previous_price=spot[dates[i,1]],
                             prior_day=dates[i,j],prior_price=spot[dates[i,j]],price=spot[d],close=quote[0],settle=quote[1],low=quote[2],high=quote[3],
                             log_cpi=cp[i+1],prior_log_cpi=cp[i],expiry_log_cpi=cp_end[i],
                             **dict(zip(TIMES,dst[-1],strict=True))))
        info.append(a)
    require(len(set(dates[1:,2:].ravel()))==100,'Overlapping one-day horizons')
    original = logs(dst)-p[1:,1,None]
    actual = original-(cp_end-cp[1:])[:,None]
    close(np.max(abs(actual[:-1,1]-g[1:])),0.,1e-10)
    return p,g,logs(info),original,actual,dates[1:],rows


def clocks(base,folder,src,p,g,b,y):
    """Intraday comparison on the original twenty days only. No certified spot time."""
    name = '期货与报价/source_hashes.csv'
    cert = read(ec.st.SUP)['tables_read_or_catalogued'][name]
    home = base/'第一阶段_产业依据与方程检验/研究复核/缺口补采_20261217'
    source = ec.st.ca.keymap(rows(home/name,cert),'contract','frequency')
    seen,local = [],[]
    for i,z in enumerate(src[0][1:]):
        c,d = z['contract'],z['day']
        meta = source[c,'5min']
        path = folder/(c+'.csv')
        require(meta['filename']==path.name and path.stat().st_size==int(meta['bytes']),'Bar file')
        points = {}
        for r in rows(path,meta['sha256']):
            if r['date'][:10]!=d:
                continue
            tm = r['date'][11:]
            require(r['StockID'].upper()==c and float(r['vol'])>=0 and tm not in points,'Contract')
            if float(r['vol'])>0:
                points[tm] = r
                local.append(dict(index=i,contract=c,stamp=r['date'],price=r['close'],sha=meta['sha256']))
        require(list(points)==sorted(points) and list(points)[-1]=='15:00:00','Active intervals')
        prices = ec.st.ca.aggregate(list(points.values()))
        for k,v in prices.items():
            close(v,float(src[2][c,d][k]))
        seen.append({tm:float(z['close']) for tm,z in points.items()})
    grid = sorted(set.union(*(set(z) for z in seen)))
    common = sorted(set.intersection(*(set(z) for z in seen)))
    same = logs([[z[u] for z in seen] for u in common])-p[1:,1]
    close(np.max(abs(same[-1]-b)),0.,1e-9)
    ref = np.sqrt(cc(g,g)*cc(b,b))
    dp = np.sort(p[:,1:3]-p[:,1,None],axis=1)
    def span(values):
        return [float(np.min(values)),float(np.max(values))]
    def rg(left,right):
        vals = np.array([paired(left,row) for row in right])
        return dict(full=span(vals[:,0]),leave=span(vals[:,1:]))
    def minute(stamp):
        return 60*int(stamp[:2])+int(stamp[3:5])
    support = {}
    for width in PLAN['width_minutes']:
        scores = []
        for t in grid:
            grouped = [[z[u] for u in z if abs(minute(u)-minute(t))<=width] for z in seen]
            if not all(grouped):
                continue
            bounds = logs([[min(q),max(q)] for q in grouped])-p[1:,1,None]-b[:,None]
            scores.append(lower(g,b,dp,bounds)[0]/ref)
        support[str(width)] = dict(n=len(scores),span=span(scores))
    adjusted = p[:,2]-p[:,1]
    return dict(active=len(local),union=len(grid),common=len(common),same=rg(g,same),
                next_day=rg(g+np.diff(adjusted),same-adjusted[1:]),to_expiry=rg(y,same),
                ahead_expiry=rg(y-adjusted[1:],same-adjusted[1:]),timing=support),local


def horizons(src,p):
    """Common support, including spot observations after the issue month if needed."""
    main,spot,_,_,cpi,_ = src
    all_days = sorted(spot)
    before,after,local,spans = [],[],[],[]
    for i,z in enumerate(main[1:]):
        d,e = z['day'],z['end']
        days = all_days[all_days.index(d):all_days.index(e)+1]
        spans.append(len(days)-1)
        require(len(days)>2*max(K)+1,'Insufficient time to expiry')
        def real(t):
            return 100*np.log(spot[t]/cpi[t[:7]][0])
        close(100*np.log(spot[d]),p[i+1,1])
        a = [real(t)-real(d) for t in days[:11]]
        b = [real(days[-k-1])-real(d) for k in range(6)]
        before.append(a)
        after.append(b)
        for t in days:
            local.append(dict(index=i,contract=z['contract'],date=t,spot=spot[t],cpi=cpi[t[:7]][0]))
    return np.array(before),np.array(after),local,[min(spans),max(spans)]


def arrival(b,y,dp,df,z,history,tail,k):
    """Audit whether the repriced basis simply captures a shared spot observation."""
    close(np.max(abs(history[:,k]-dp)),0.,1.e-9)
    close(np.max(abs(tail[:,0]-y)),0.,1.e-9)
    scale = np.sqrt(cc(z,z)*cc(y-dp,y-dp))
    parts = [cc(b,y),-cc(b,dp),cc(df,y-dp),-cc(dp,y-dp)]
    close(sum(parts)/scale,rho(z,y-dp),1e-9)
    skip = {str(h):paired(z,y-history[:,k+h]) for h in K}
    matched = paired(b,tail[:,k])
    return dict(terms=[float(q/scale) for q in parts],skip=skip,shorter=matched,
                early18=rho(z[:-2],(y-dp)[:-2]),odd=rho(z[::2],(y-dp)[::2]),
                even=rho(z[1::2],(y-dp)[1::2]))


def verify_seconds(info):
    require(info['common']==31 and info['union']==45 and info['active']==884,
            'Five minute dates')
    for key in ['same','next_day','to_expiry','ahead_expiry']:
        for block in ['full','leave']:
            x,y = info[key][block]
            require(-1<=x<=y<=1,'Fixed-clock range')
    t = info['timing']
    require(list(t)==[str(k) for k in PLAN['width_minutes']] and
            t['0']['n']==info['common'] and t['360']['n']==info['union'],'Grid')
    low = 1.e30
    count = 0
    for v in t.values():
        x,y = v['span']
        require(x<=y and x<=low+1.e-10 and count<=v['n']<=info['union'],'Clock nesting')
        low,count = x,v['n']
    close(x,y,1.e-10)


def by_year(y,b):
    t = PLAN['first_year']
    return dict(first=loss(y[:t],b[:t]),second=loss(y[t:],b[t:]),
                early18=loss(y[:-2],b[:-2]),median=float(np.median(abs(y)-abs(y-b))))


def analyze(p,g,f,range_f,nominal,actual,dates,key,history,tail):
    n = len(g)
    s = p[1:]
    raw = f-s
    b,y = raw[:,1],actual[:,1]
    dp,df = np.diff(s),np.diff(f)
    denominator = cc(b,b)
    scale = np.sqrt(denominator*cc(g,g))
    def project(z):
        return float(cc(b,z)/denominator)
    def now(z):
        return float(cc(g,z)/scale)
    def same(method):
        return [method(z) for z in (raw[:,0],df[:,0],-dp[:,0])]
    current = dict(now=paired(g,b),expiry=paired(b,y),day0=same(project),pieces=same(now),
                   before=paired(g-dp[:,0],raw[:,0]),through_nine=paired(g-dp[:,0],b),
                   lag_f=paired(g,f[:,0]-s[:,1]),full=project(y),
                   year=by_year(nominal[:,1],b),nominal=loss(nominal[:,1],b),nominal_r=paired(b,nominal[:,1]))
    targets = {name:dict(r=paired(b,actual[:,j]),slope=project(actual[:,j]),
                         gain=loss(nominal[:,j],b)) for j,name in enumerate(TIMES)}
    panels,forecasts,bounds = {},[],[]
    for k in K:
        dps = s[:,k+1]-s[:,1]
        dfs = f[:,k+1]-f[:,1]
        updated = raw[:,k+1]
        late = y-dps
        err = nominal[:,1]-dps
        lagged = b-dps
        future = np.diff(p[:,k+1]-p[:,1])
        items = {typ:box(p,f,g,b,range_f,k,typ,bounds) for typ in PLAN['bounds']}
        out = dict(spot=project(dps),future=project(dfs),carry=project(updated),late=project(late),
                   spot_r=paired(b,dps),future_r=paired(b,dfs),late_r=paired(b,late),
                   revised_r=paired(updated,late),prior_r=paired(lagged,late),
                   revised_now=paired(g+future,updated),ahead_now=paired(g+future,lagged),
                   unchanged_g=paired(g,updated),lagged_g=paired(g,lagged),
                   year=by_year(err,updated),early_gain=loss(dps,b),prior_gain=loss(err,lagged),revised_gain=loss(err,updated),
                   late_quote=loss(err,b),bounds=items,
                   update=arrival(b,y,dps,dfs,updated,history,tail,k))
        close(max(abs(updated+dps-dfs-b)),0.,1e-9)
        panels[str(k)] = out
    replays = {}
    for label,own,other in [('spot',dp,df),('future',df,dp)]:
        log = []
        replays[label] = lead_replay(own,other,raw,dates,log)
        forecasts.extend(dict(side=key,target_market=label,**r) for r in log)
    return dict(current=current,targets=targets,panels=panels,replays=replays),forecasts,bounds


def check_loss(v,n):
    require(v['n']==n and 0<=v['wins']<=n and 0<=v['base'] and v['gain']<=v['base']+1.e-10
            and v['low']<=v['gain']+1.e-10<=v['high']+2.e-10 and np.isfinite(list(v.values())).all(),
            'Historical losses')


def check_pair(x):
    require(len(x)==3 and -1.-1.e-10<=x[0]<=1.+1.e-10 and -1.-1.e-10<=x[1]<=x[2]<=1.+1.e-10,
            'Historical correlations')


def verify_year(a,reference):
    t,n = PLAN['first_year'],PLAN['observations']
    for k,size in [('first',t),('second',n-t),('early18',n-2)]:
        check_loss(a[k],size)
    for j in ['base','gain','mse']:
        close(reference[j],(t*a['first'][j]+(n-t)*a['second'][j])/n,1e-10)
    require(a['first']['wins']+a['second']['wins']==reference['wins'] and np.isfinite(a['median']),
            'Scored delivery years')


def validate(v):
    check_hashes(v,FILES)
    ref = ec.validate(read(ec.OUT))
    require(v['plan']==PLAN and v['counts']==ref['counts'] and list(v['prices'])==PRICES,'Design')
    n = PLAN['observations']
    verify_seconds(v['five_minute'])
    require(v['trading_span']==[15,23],'Expiry horizon')
    for key,data in v['prices'].items():
        c = data['current']
        for t,field in [('now','now'),('expiry','next'),('nominal_r','next')]:
            units = 'nominal' if t=='nominal_r' else 'real'
            r = ref['results']['chain']['tenth'][units]['log'][key][field]
            for i,m in enumerate(['corr','omit_min','omit_max']):
                close(c[t][i],r[m],1e-10)
            if t=='expiry':
                close(c['full'],r['ratio']*r['corr'],1e-10)
        for t in ['now','expiry','before','through_nine','lag_f','nominal_r']:
            check_pair(c[t])
        close(sum(c['day0']),1.,1.e-10)
        close(sum(c['pieces']),c['now'][0],1.e-10)
        check_loss(c['nominal'],n)
        verify_year(c['year'],c['nominal'])
        table = data['targets']
        require(list(table)==TIMES and table['fixed']['r']==c['expiry'] and
                table['fixed']['gain']==c['nominal'],'Terminal label')
        for q in table.values():
            check_pair(q['r'])
            check_loss(q['gain'],n)
            require(np.isfinite(q['slope']),'Expiry slope')
        require(list(data['panels'])==[str(k) for k in K],'Horizon')
        for key2,a in data['panels'].items():
            close(a['carry']+a['spot']-a['future'],1.,1e-10)
            close(a['spot']+a['late'],c['full'],1e-10)
            for label in ['spot_r','future_r','late_r','revised_r','prior_r','revised_now',
                          'ahead_now','unchanged_g','lagged_g']:
                check_pair(a[label])
            for label in ['early_gain','prior_gain','revised_gain','late_quote']:
                check_loss(a[label],n)
            verify_year(a['year'],a['revised_gain'])
            z = a['update']
            close(sum(z['terms']),a['revised_r'][0],1e-9)
            check_pair(z['shorter'])
            check_pair([z['early18'],min(z['odd'],z['even']),max(z['odd'],z['even'])])
            require(list(z['skip'])==[str(h) for h in K],'Skipped horizon')
            for col in z['skip'].values():
                check_pair(col)
            scenarios = a['bounds']
            require(list(scenarios)==PLAN['bounds'],'Staggered windows')
            for opt,t in scenarios.items():
                require(abs(t['witness'])<=1+1.e-10 and len(t['leave'])==(2 if key2=='1' else 0)
                        and t['minimum']*t['witness']>=-1e-10 and t['minimum']<=c['now'][0]+1.e-10,
                        'Attainable timing box')
                if key2=='1':
                    require(t['leave'][0]<=t['leave'][1],'Omissions')
                else:
                    last = str(K[K.index(int(key2))-1])
                    require(t['minimum']<=data['panels'][last]['bounds'][opt]['minimum']+1e-10,
                            'Nested support')
            require(scenarios['staggered']['minimum']<=scenarios['spot']['minimum']+1e-10 and
                    scenarios['intraday']['minimum']<=scenarios['spot']['minimum']+1e-10,
                    'Extended quote support')
        require(list(data['replays'])==['spot','future'],'Directions')
        for a in data['replays'].values():
            for col in ['r','single']:
                check_pair(a[col])
            for label,k in [('full',5),('tenth',1),('alternate',3)]:
                for m in ['added','vs_zero']:
                    check_loss(a[label][m],k*(n-PLAN['minimum_contracts']))
                q = a[label]
                close(q['vs_zero']['base']-q['vs_zero']['gain'],
                      q['added']['base']-q['added']['gain'],1e-10)
    return v


def run(base,book,bars,out):
    private_directory(out)
    src = ec.source(base,book)
    p,g,a,nom,actual,dates,rows = build(src)
    history,tail,paths,distance = horizons(src,p)
    intraday,quotes = clocks(base,bars,src,p,g,a[:,1,0]-p[1:,1],actual[:,1])
    prices,logs,proof = {},[],[]
    for j,key in enumerate(PRICES):
        prices[key],pred,bounds = analyze(p,g,a[:,:,j],a[:,1,2:],nom,actual,dates,key,history,tail)
        logs.extend(pred)
        proof.extend(dict(side=key,**r) for r in bounds)
    record = dict(plan=PLAN,sha256_lf=fingerprints(FILES),counts=src[-1],prices=prices,
                  trading_span=distance,five_minute=intraday)
    return finish(out,validate(record),{'daily.csv':rows,'replay.csv':logs,'witness.csv':proof,
                                        'bars.csv':quotes,'spot_path.csv':paths})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for field in ['base','book','bars','out']:
        cli.add_argument('--'+field,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.book,args.bars,args.out)
    if args.publish:
        write_json(OUT,result)
