"""Score complete audited paths under the same historical clocks. No calibration."""
import argparse
from pathlib import Path

import numpy as np

from . import chain_response as chain, dispatch_paths as paths, ore_index_check as oc
from . import summer_routes as summer, contract_pool_audit as pool
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, months, private_directory,
                     read, require, write_json)

rd = paths.rd
NAMES = [*rd.CASES,'pool']
OUT = VERIFY/'lc_evidence_dispatch_joint_20261222.json'
FILES = list(dict.fromkeys([*paths.FILES,*pool.FILES,*chain.FILES,chain.OUT,*oc.FILES,*summer.FILES,
                            summer.OUT,Path(paths.__file__).resolve(),Path(__file__).resolve()]))
PLAN = dict(pool=pool.cp.CASE,paths=paths.PLAN,route_levels=['2023-01','2025-04'],inventory_levels=['2024-05','2025-09'],
            chain_origins=['2024-01','2025-08'],price='Real close, tenth trading day',
            unit='Unscaled natural log changes. Invoice and price levels in synthetic units.',
            score='No independent identification or formal estimation. Only complete passing '
                  'groups scored. Range comparisons use each simulated history separately.')
PAIRS = [(0,1),(0,2),(1,2)]


def centered(a):
    return ((a-a.mean(axis=1,keepdims=True))/np.sqrt(len(a)*(a.shape[1]-1))).ravel()


def cor(u,v):
    x,y = map(centered,(u,v))
    return float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))


def route(p,q):
    """p is path x 28 levels; q is path x 28 x route, physical production."""
    require(q.shape==(*p.shape,3) and p.shape[1]==28 and min(q.min(),p.min())>0,'Panel')
    growth = np.diff(np.log(q),axis=1)
    price = np.diff(np.log(p),axis=1)
    moves = [growth[:,:,i] for i in range(3)]
    return dict(opposite=float(np.mean((growth.min(axis=2)<0)&(growth.max(axis=2)>0))),
                pair_opposite=[float(np.mean(moves[i]*moves[j]<0)) for i,j in PAIRS],
                cor=[cor(moves[i],moves[j]) for i,j in PAIRS],pq=[cor(price,v) for v in moves],
                sd=[float(np.linalg.norm(centered(v))) for v in moves])


def targets(base,e,d):
    t = paths.oi.dt.targets(base,e)
    t['inventory'] = {k:h for k,h in paths.stock.inventory(base,e).items() if k in t['stocks']}
    t['chain'] = chain.market(d/'价格共振/时点/正式')['real_close']
    data = summer.cost.panel(base)[2:30]
    seq = np.array([[float(v[k+'_t']) for k in rd.ROUTES] for v in data])
    p = np.array([float(v['monthly_spot'])/float(v['cpi']) for v in data])
    prior = summer.validate(read(summer.OUT))['samples']['average_monthly_27']
    require([data[0]['month'],data[-1]['month']]==PLAN['route_levels'],'Survey window')
    t['routes'] = route(p[None],seq[None])
    t['share_2023'] = (seq[:12].sum(0)/seq[:12].sum()).tolist()
    close(t['routes']['opposite']*27,prior['opposite'])
    close(t['route']['pq'],cor(np.diff(np.log(p[None])),np.diff(np.log(seq.sum(1)[None]))))
    return t


def observations(base,e,market):
    table = {}
    for tag,dates,q,_,s in paths.stock.sc.stock.surveys.panels(base,e/'库存口径/正式'):
        name = tag.replace('weekly','common')
        if name not in market['inventory']:
            continue
        require(list(dates[-17:])==months(*PLAN['inventory_levels']),'Inventory months')
        table[name] = s[-17:]/q[-17:]
        close(table[name].mean(),market['inventory'][name])
    require(set(table)==set(market['inventory']),'Survey panels')
    return table


def unmatched(observed,ceiling):
    # Even after an arbitrary permutation, months above any threshold must
    # fit into simulation slots with at least that much room.
    a,b = np.sort(observed),np.sort(ceiling)
    require(a.shape==b.shape and a.ndim==1 and min(a)>0 and min(b)>0,'Months')
    skip = 0
    for cap in b:
        if cap>=a[skip]:
            skip += 1
    return len(a)-skip


def backlog(panel,m,surveys):
    """Upper accounting allowance only. Hold simulated I, Q and signed C fixed."""
    q,free,c,due = [panel[k][:,52:] for k in ['q','inv','c','due_next']]
    prev = panel['c'][:,51:68]
    close(abs(due-(1-m.late)*c-m.late*prev).max(),0.,1.e-12)
    z = (free+due/m.loss)/q
    h = z+m.late*c/(m.loss**2*q)
    require(np.all(h>=z) and np.all(z+1e-12>=panel['physical'][:,52:]/q),'Stock cap')
    return dict(next_mean=float(z.mean()),all_mean=float(h.mean()),
                min_mean=float(h.mean(1).min()),max_mean=float(h.mean(1).max()),
                peak=float(h.max()),surveys={k:dict(
                    min_misses=min(unmatched(a,b) for b in h),
                    max_misses=max(unmatched(a,b) for b in h),
                    over_peak=int(sum(a>h.max()))) for k,a in surveys.items()})


def cash(panel,e,r,a):
    """Recover each signing cohort's own four invoices, through the last complete delivery."""
    C = panel['c'][:,:-2]
    next_spot = panel['point_price'][:,1:-1]
    second_spot = panel['point_price'][:,2:]
    prepaid = panel['advance_price']
    first,second = C*(1-r),C*r
    volume = [e*first/a,(1-e)*first,e*second/a,(1-e)*second]
    prices = [prepaid[:,:-2],next_spot,prepaid[:,1:-1],second_spot]
    billed = [u*v for u,v in zip(volume,prices)]
    # In calendar month t, the four components come from t, t-1, t-1, t-2.
    # Compare the full overlapping interior months t=2,...,66.
    matched = billed[0][:,2:]+billed[1][:,1:-1]+billed[2][:,1:-1]+billed[3][:,:-2]
    check = panel['point_price']*(1-e)*panel['due']+prepaid*e/a*panel['due_next']
    residual = max(abs(matched-check[:,2:-2]).max(),
                   abs(a*(volume[0]+volume[2])+volume[1]+volume[3]-C).max(),
                   abs(first[:,1:]+second[:,:-1]-panel['due'][:,2:-1]).max())
    close(residual,0.,1.e-12)
    total = sum(billed)
    info = dict(count=int(C.size),gap=float(residual),payment_share=[
        float(v.sum()/total.sum()) for v in [billed[0],billed[1]+billed[2],billed[3]]],
        mean_cost=float(total.sum()/C.sum()),arrival_months=1.+r)
    detail = [dict(path=i,signing=t,units=C[i,t],first=first[i,t],second=second[i,t],
                   advance1=billed[0][i,t],at_delivery1=billed[1][i,t],
                   advance2=billed[2][i,t],at_delivery2=billed[3][i,t])
              for i,t in np.ndindex(C.shape)]
    return info,detail


def impact(sample,m):
    order = sorted(sample,key=lambda u:u['path'])
    require([int(v['sign']) for v in order]==list(range(16)),'Initial signs')
    def pair(j):
        other = np.delete(m.eps,j,axis=1)
        idx = np.flatnonzero(m.eps[:,j]==1)
        diffs = []
        for i in idx:
            match = np.flatnonzero((other==other[i]).all(1)&(m.eps[:,j]==-1))
            require(len(match)==1,'Paired signs')
            diffs.append((i,int(match[0])))
        fields = ['spot','q','q_sc','q_mica','q_salt','c','planned','due','physical_delivery',
                  'toll','committed_own','unassigned','inv','earmarked','client','physical',
                  'active','capacity','forward','premium','basis','point_price','advance_price']
        return {k:float(np.mean([(order[i][k]-order[t][k])*.5 for i,t in diffs])) for k in fields}
    return {k:pair(j) for j,k in enumerate(m.p.shock_names)}


def checks(p,market):
    """Finite-history ranges, not statistical critical values or joint confidence sets."""
    P,Q,S,F = [p[k] for k in ['spot','q','physical','forward']]
    g,q = np.diff(np.log(P),axis=1)[:,36:63],np.diff(np.log(Q),axis=1)[:,36:63]
    b = np.log(F[:,48:68]/P[:,48:68])
    err = np.log(P[:,49:69]/F[:,48:68])
    x = dict(price=(g.std(1,ddof=1),[market['route']['sd_p']]),
             production=(q.std(1,ddof=1),[market['route']['sd_q']]),
             inventory=((S/Q)[:,52:].mean(1),list(market['inventory'].values())),
             spread=(b.std(1,ddof=1),[market['chain']['spread']]),
             surprise=(err.std(1,ddof=1),[market['chain']['surprise']]))
    return {k:dict(low=float(min(a)),high=float(max(a)),below=int((a<min(b)).sum()),
                   above=int((a>max(b)).sum())) for k,(a,b) in x.items()}


def moments(sample,n,m,market,surveys):
    data = sorted(sample,key=lambda z:(z['path'],z['t']))
    v = paths.oi.measured(sample,n)
    extra = oc.chain(sample,n)
    close(extra['sd_spread'],v['chain']['sd'],1.e-12)
    v['chain']['surprise'] = extra['sd_error']
    stats = paths.stock.stats(sample,n)['monthly']
    for metric in ['inventory_output','free_output','qs']:
        v['stock'][metric] = stats[metric]
    panel = {k:np.array([row[k] for row in data]).reshape(n,69) for k in paths.au.FIELDS}
    selected = np.s_[:,36:64]
    x = np.stack([panel['q_'+key][selected] for key in rd.ROUTES],axis=2)
    close(abs(x.sum(2)-panel['q'][selected]).max(),0.,1.e-12)
    g = np.diff(np.log(panel['spot']),axis=1)
    v['serial'] = cor(g[:,36:63],g[:,35:62])
    v['backlog'] = backlog(panel,m,surveys)
    v['routes'] = route(panel['spot'][selected],x)
    v['ranges'] = checks(panel,market)
    v['inventory'] = {k:float(np.mean((panel[k]/panel['q'])[:,52:]))
                      for k in ('inv','earmarked','client')}
    v['jobs'] = {k:float(np.mean((panel[k]/panel['q'])[selected]))
                 for k in ('toll','committed_own','unassigned')}
    ranges = np.ptp((panel['toll']/panel['q'])[selected],axis=1)
    v['toll_span'] = [float(f(ranges)) for f in (min,np.mean,max)]
    if 'seg_fee' in data[0]:
        old = np.array([x['seg_fee'] for x in data]).reshape(n,69)
        fee = panel['fee']-m.share*panel['U']
        v['fee_floor'] = dict(actual=float(fee.min()),before_increment=float((fee-old).min()))
    v['cash'],entries = cash(panel,m.e,m.late,m.loss)
    return v,entries


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==NAMES,'Design')
    require(len(set(r['policy'] for r in v['cases'].values()))==len(NAMES),'Duplicate')
    require(v['market']['routes']['opposite']==14/27 and
            all(q>0 for q in v['market']['routes']['pair_opposite']),'Route data')
    for name,c in v['cases'].items():
        require(len(c['policy'])==len(c['metadata'])==64,'Policy hashes')
        require(paths.passed(c)==c['accepted'],'Numerical result')
        for tag,tape in paths.tapes():
            item = c['groups'][tag]
            require(item['requested']==tape.size==item['attempted']+item['after_stop'] and
                    item['attempted']==item['passed']+item['failed_rows']==item['audited']+item['domain_stops'],
                    'Tally')
            require(('score' in item)==(item['passed']==tape.size),'Full histories')
            if 'score' not in item:
                continue
            s = item['score']
            require(item['peak']<=paths.PLAN['limit'] and item['minimum_slack']>0
                    and item['settlement']<=paths.PLAN['settlement'],'Gate')
            if tag=='impact':
                for z in s.values():
                    close(z['physical'],z['inv']+z['earmarked']+z['client'],1.e-12)
                    close(z['q'],z['unassigned']+z['committed_own']+z['toll'],1.e-12)
                    close(z['q'],sum(z['q_'+r] for r in rd.ROUTES),1.e-12)
                    close(z['due'],0.,1.e-12)
                continue
            close(sum(s['jobs'].values()),1.)
            close(sum(s['inventory'].values()),s['stock']['inventory_output'])
            close(sum(s['cash']['payment_share']),1.)
            require(s['cash']['count']==len(tape)*67 and s['cash']['gap']<=1e-12,'Invoices')
            require(all(a['below']+a['above']<=len(tape) and 0<a['low']<=a['high']
                        for a in s['ranges'].values()),'Ranges')
            b = s['backlog']
            require(s['stock']['inventory_output']<=b['next_mean']<=b['all_mean']+1e-12 and
                    b['min_mean']<=b['all_mean']<=b['max_mean']<=b['peak'] and
                    set(b['surveys'])==set(v['market']['inventory']) and
                    all(0<=z['over_peak']<=z['min_misses']<=z['max_misses']<=17
                        for z in b['surveys'].values()),'Backlog')
            lo,avg,hi = s['toll_span']
            require(0<=lo<=avg<=hi<1,'Toll variability')
            if name=='pool':
                require(min(s['fee_floor'].values())>0,'Toll fees')
                continue
            route_name = rd.CASES[name][0]
            fixed = [i for i,pair in enumerate(PAIRS)
                     if route_name not in [rd.ROUTES[k] for k in pair]]
            for k in fixed:
                close(s['routes']['cor'][k],1.,1e-10)
                close(s['routes']['pair_opposite'][k],0.)
    require(v['formal_estimation'] is False,'Estimation was not run')
    return v


def collect(name,folder,market,surveys):
    audit = pool.driver() if name=='pool' else paths
    rec,groups = audit.archive(folder/name)
    require(rec['name']==name,'Wrong policy folder')
    i = {k:rec[k] for k in ('policy','anchor','groups','direct','accepted','local_sha256')}
    m = pool.cp.Separate(pool.cp.CASE) if name=='pool' else rd.Dispatch(rd.design(name))
    logs = []
    for tag,tape in paths.tapes():
        s = i['groups'][tag]
        if s['passed']!=tape.size:
            continue
        if tag=='impact':
            s['score'] = impact(groups[tag],m)
        else:
            value,entries = moments(groups[tag],len(tape),m,market,surveys)
            if name=='split' and tag=='matched':
                old = read(paths.stock.OUT)['runs']['inventory1']['groups'][tag]['windows']['monthly']
                for key in ('ps','pq','inventory_output','qs'):
                    close(value['stock'][key],old[key],1e-10)
            logs.extend(dict(case=name,group=tag,**row) for row in entries)
            s['score'] = value
    return i,logs


def policy_check(d,folder,name,c):
    if name=='split':
        path = d/'库存调整/政策1/order6.npz'
        engine = rd.sa.engine(1.)
    else:
        path = folder.parent/'政策'/name/'order6.npz'
        engine = pool.cp.engine() if name=='pool' else rd.engine(name)
    meta = path.with_suffix('.json')
    z = read(meta)
    check_hashes(z,engine.FILES)
    require(z['policy_sha256']==c['policy']==digest(path) and z['case']==engine.CASE and
            z['order']==6 and len(z['history'])==5,'Frozen T6 receipt')
    c['metadata'] = digest(meta)


def run(base,e,d,folder,out):
    private_directory(out)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={},market=targets(base,e,d),
             formal_estimation=False)
    detail = []
    surveys = observations(base,e,v['market'])
    for name in NAMES:
        v['cases'][name],entries = collect(name,folder,v['market'],surveys)
        policy_check(d,folder,name,v['cases'][name])
        detail.extend(entries)
    return finish(out,validate(v),{'cohorts.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('base','e','d','folder','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    report = run(args.base,args.e,args.d,args.folder,args.out)
    if args.publish:
        write_json(OUT,report)
