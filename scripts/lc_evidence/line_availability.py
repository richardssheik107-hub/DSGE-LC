"""Line intensity and physical feasibility checks on the two frozen June-2024 to August-2025 tapes."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from . import main_candidate as mc, summer_routes as sr, line_denominator as ld
from .record import (VERIFY, check_hashes, fingerprints, finish, mapped, months,
                     private_directory, read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_line_availability_20261223.json'
wr = mc.pc.wr
FILES = list(dict.fromkeys([*mc.FILES,mc.OUT,*ld.FILES,ld.OUT,*sr.FILES,sr.OUT,Path(__file__).resolve()]))
ROUTES = ('sc','mica','salt')
PLAN = dict(roles=mc.ROLES, dates=months('2024-05','2025-09'), routes=list(ROUTES),
            periods={'short':11,'extended':15,'plus_sep':16},
            survey_pp=sr.PLAN['round_percent'], tonnes=sr.PLAN['round_t'], tolerance=1.e-10, paths=256, start=52, seed=wr.wr.PLAN['seed'],
            interpretation='Diagnostic only. September is a production follow-up. '
            'Synthetic routes aligned separately to June levels. No fitted shocks or new policies.')


def replay(root,key):
    ref = mc.fw.inputs()[key][0]
    info,archive = wr.repack(root/'双窗实物B'/key,key,ref)
    require(info['valid'] and info['rows']==read(wr.OUT)['cases'][key]['rows'],'Checked panel')
    tr = mc.tr
    with tr.settings() if key in tr.KEYS else nullcontext():
        m,f,meta = tr.pr.load_rule(key,root/'原料投影政策',root/'原料随机')
    require(meta['policy']==ref['policy'] and meta['correction']==ref['frozen'] and m.storage,
            'Frozen storage rule')
    tape = wr.wr.tape().reshape(-1,69)
    state = np.tile(m.base,(len(tape),1))
    state[:,:4] += m.eps[tape[:,0]]*np.array(m.p.shock_scales)
    cells = []
    error = 0.
    for t in range(69):
        z = f(state)
        check = np.column_stack([z[k] for k in wr.fo.pc.KEYS])
        error = max(error,float(np.max(np.abs(check-archive[:,t]))))
        def line(prefix):
            return np.column_stack([z[prefix+'_'+k] for k in ROUTES])
        q = line('q')
        active = line('a')*m.shares
        cap = z['capacity'][:,None]*m.shares
        toll = line('toll')
        start = (1.+z['raw_start'])*m.feed0
        end = (1.+z['raw_end'])*m.feed0
        supply = z['raw_buy']*m.feed0+toll[:,:2]
        np.testing.assert_allclose(start+supply-q[:,:2],end,atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(active.sum(1),z['active'],atol=1.e-12,rtol=0.)
        if t>=PLAN['start']:
            cells.append([q,active,cap,toll,start,end,supply])
        if t<68:
            state = m.successors(state,z)[np.arange(len(tape)),tape[:,t+1]]
    arrays = [np.stack(seq,axis=1) for seq in zip(*cells,strict=True)]
    q,active,cap,toll,start,end,supply = arrays
    np.testing.assert_allclose(end[:,:-1],start[:,1:],atol=1.e-12,rtol=0.)
    require(np.all(np.isfinite(q)) and min(a.min() for a in arrays)>0 and
            np.max(q/active)<m.usable and np.max(active/cap)<1 and error<1.e-11 and
            q.shape==(PLAN['paths'],len(PLAN['dates']),3),'Replayed physical levels')
    return arrays,dict(policy=ref['policy'],correction=ref['frozen'],panel=info['rows'],
                       max_difference=error,ceiling=float(m.usable))


def growth(x,margin):
    require(np.min(x)>margin>=0,'Positive levels')
    return np.log((x[1:]-margin)/(x[:-1]+margin)),np.log((x[1:]+margin)/(x[:-1]-margin))


def panel(base):
    table = mapped(sr.cost.panel(base),'month')
    def col(f):
        return np.array([[float(table[t][k+'_'+f]) for k in ROUTES] for t in PLAN['dates']])
    q,u = col('t'),col('pct')
    prev = sr.validate(read(sr.OUT))
    require(len(q)==17 and max(u.flat)<100 and list(prev['summer'])==PLAN['dates'][-3:],
            'Survey dates, rounding and route order')
    cap = ld.validate(read(ld.OUT))
    src = base/'排产时点_20261220/产能口径/正式核验/reports.csv'
    hist = rows(src,cap['local_sha256']['reports.csv'])
    c = {r['month']:float(r['C']) for r in hist if r['issue']=='2025-08-03' and r['C']}
    require(list(c)==ld.LEVELS and PLAN['dates'][:12]==ld.LEVELS[-12:],'No extrapolation')
    chart = np.array([c[t] for t in PLAN['dates'][:12]])
    chart_errors = [r['tonne_err'] for r in cap['editions'] if
                    r['base']=='latest' and r['issue']=='2025-08-03']
    lo = ((q-PLAN['tonnes'])/(u+PLAN['survey_pp'])*100).sum(1)[:12]
    hi = ((q+PLAN['tonnes'])/(u-PLAN['survey_pp'])*100).sum(1)[:12]
    require(len(chart_errors)==2 and np.all((lo<=chart+min(chart_errors)) &
            (hi>=chart-min(chart_errors))),'Three lines compatible with chart')
    return q,u,chart,chart_errors


def box(x):
    return [float(a) for a in (np.min(x),np.median(x),np.max(x))]


def gap(bounds,model):
    """Smallest spread of line residuals, allowing rounded observations and free common shifts.

    For a free nonnegative multiplier b, every ordered pair imposes w >= a-z*b.
    Enforce the upper bound for b from each negative slope against every lower
    bound from a positive slope, and against zero. This is exact in one period.
    Across periods the bounds relax shared rounding endpoints.
    """
    lo,hi = bounds
    require(lo.shape==hi.shape==model.shape[1:] and np.all(lo<=hi) and
            model.shape[-1]==3 and np.isfinite(model).all(),'Three matched growth intervals')
    i,j = np.where(~np.eye(3,dtype=bool))
    a = lo[:,i]-hi[:,j]
    z = model[:,:,i]-model[:,:,j]
    fixed = np.maximum(0.,(a-z).max(-1))
    w = np.where(z<=0.,a,0.).max(-1)
    for k in range(6):
        for m in range(6):
            y,v = z[:,:,k],z[:,:,m]
            ok = (y<0.) & (v>0.)
            lower = (a[:,k]*v-y*a[:,m])/np.where(ok,v-y,1.)
            w = np.maximum(w,np.where(ok,lower,0.))
    require(np.all((w>=0)&(w<=fixed+1.e-12)),'Relaxation')
    return {'fixed':fixed,'direction':w}


def difference(lo,hi,model):
    """Minimum distance from the observed growth interval across the model envelope, linewise."""
    return np.maximum.reduce([lo-model.max((0,1)),model.min((0,1))-hi,np.zeros_like(lo)])


def path_support(d):
    out = {}
    for name,n in PLAN['periods'].items():
        block = d[:,:n]
        out[name] = dict(count=box((block>PLAN['tolerance']).sum(1)),peak=box(block.max(1)),
                         every=int((block.min(0)>PLAN['tolerance']).sum()))
    out['summer'] = [box(x) for x in d[:,-3:].T]
    return out


def feed(q,arrays,calendar):
    """Extra feed required if shipments follow the same frozen history relative to June output.

    The processing client's input is already part of the inflow. Before the
    summer months only self-owned material can be released from the raw buffer.
    """
    v,_,_,_,start,_,supply = arrays
    den = v[:,[-4],:2]
    days = {'month':np.ones(3),'daily':np.array([31.,31.,30.])/30}[calendar]
    qmin = (q[-3:,:2]-PLAN['tonnes'])/(q[-4,:2]+PLAN['tonnes'])
    qmax = (q[-3:,:2]+PLAN['tonnes'])/(q[-4,:2]-PLAN['tonnes'])
    arrivals = supply[:,-3:,:]/den*days[:,None]
    initial = start[:,[-3],:]/den
    low,high = [np.cumsum(y-arrivals,axis=1) for y in (qmin,qmax)]
    return initial,low,high


def summarize(q,u,chart,errors,arrays):
    v,a,k,_,_,_,_ = arrays
    def delta(y):
        return np.diff(np.log(y),axis=1)
    changes = {'output':delta(v),'utilization':delta(v/k),'active':delta(a/k),
               'throughput':delta(v/a),'capacity':delta(k)}
    np.testing.assert_allclose(changes['active']+changes['throughput'],changes['utilization'],
                               atol=1.e-12,rtol=0)
    output = growth(q,PLAN['tonnes'])
    rate = growth(u,PLAN['survey_pp'])
    cap = (output[0]-rate[1],output[1]-rate[0])
    intervals = dict(output=output,utilization=rate,capacity=cap)
    envelopes = {name:[box(x) for x in y.T] for name,y in changes.items()}
    outside,summer,gaps = {},{},{}
    for label,(l,h) in intervals.items():
        d = difference(l,h,changes[label])
        outside[label] = (d>PLAN['tolerance']).sum(0).tolist()
        summer[label] = [np.sign(np.where(x>0.,x,np.minimum(y,0.))).astype(int).tolist()
                         for x,y in zip(l[-3:],h[-3:],strict=True)]
        if label!='capacity':
            gaps[label] = gap((l,h),changes[label])
    counts = {}
    for width,eps in zip(ld.PLAN['point_radius'],errors,strict=True):
        miss = difference(*growth(chart[:,None],eps),changes['capacity'][:,:11,:1])
        counts[str(width)] = int((miss>PLAN['tolerance']).sum())
    route = changes['utilization'][:,:,1]-changes['utilization'][:,:,0]
    rr = [rate[0][:,1]-rate[1][:,0],rate[1][:,1]-rate[0][:,0]]
    # Compare the observed ratio against every simulated month, not only its calendar position.
    relative = dict(samples=box(route),summer_bounds=np.stack(rr,axis=1)[-3:].tolist(),
                    decrease_minimum=np.maximum(0.,route.min()-rr[1][-3:]).tolist())
    profiles = {group:{key:path_support(t) for key,t in detail.items()}
                for group,detail in gaps.items()}
    ledger,rows1 = {},[]
    for clock in ['month','daily']:
        initial,low,high = feed(q,arrays,clock)
        require(np.all(low<=high),'Ordered material balance')
        ledger[clock] = {name:dict(initial=box(initial[:,:,j]),gap=box(low[:,-1,j]),
            residual=box((low-initial)[:,-1,j]),upper=box(high[:,-1,j]),
            need=box(np.maximum(low[:,:,j].max(1)-initial[:,0,j],0.)),
            unused=box(np.maximum(-high[:,-1,j],0.))) for j,name in enumerate(ROUTES[:2])}
        for i in range(len(v)):
            for j,name in enumerate(ROUTES[:2]):
                for t,date in enumerate(PLAN['dates'][-3:]):
                    rows1.append(dict(clock=clock,path=i,route=name,date=date,
                                      initial=initial[i,0,j],low=low[i,t,j],high=high[i,t,j]))
    rows2 = [dict(path=i,date=date,**{g+'_'+key:float(x[i,j]) for g,fields in gaps.items()
                                     for key,x in fields.items()})
             for i in range(len(v)) for j,date in enumerate(PLAN['dates'][1:])]
    return (dict(envelopes=envelopes,outside=outside,summer=summer,chart_outside=counts,
                 relative=relative,profiles=profiles,ledger=ledger),rows1,rows2)


def validate(v):
    check_hashes(v,FILES)
    check_hashes(read(mc.OUT),mc.FILES)
    require(v['plan']==PLAN and list(v['cases'])==list(PLAN['roles']),'Frozen roles')
    def check(a):
        require(len(a)==3 and a==sorted(a) and np.isfinite(a).all(),'Ordered extrema and median')
    for role,r in v['cases'].items():
        meta = r['replay']
        prev = read(mc.OUT)['summary']['cases'][PLAN['roles'][role]]
        require(meta['max_difference']<1.e-11 and all(meta[k]==prev[k] for k in ('policy','correction')),
                'Identical G6 policy')
        for e in r['envelopes'].values():
            for a in e:
                check(a)
        for p in r['profiles'].values():
            for label,n in PLAN['periods'].items():
                for field in ('count','peak'):
                    hi,lo = [p[key][label][field] for key in ('fixed','direction')]
                    check(lo)
                    check(hi)
                    require(np.all(np.array(hi)+1.e-12>=lo) and 0<=lo[0] and
                            (field!='count' or hi[-1]<=n),'Calendar limits')
        for d in r['ledger'].values():
            for entry in d.values():
                for a in entry.values():
                    check(a)
                require(entry['initial'][0]>0 and entry['need'][0]>=0 and
                        entry['unused'][0]>=0,'Raw accounting')
    return v


def run(base,out):
    private_directory(out)
    inputs = panel(base)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={})
    raw,gaps = [],[]
    for role,key in PLAN['roles'].items():
        print('G6',role,flush=True)
        arrays,meta = replay(base/'夜间推进_20261223',key)
        r,feed_rows,spread_rows = summarize(*inputs,arrays)
        v['cases'][role] = dict(replay=meta,**r)
        raw.extend(dict(role=role,**x) for x in feed_rows)
        gaps.extend(dict(role=role,**x) for x in spread_rows)
    return finish(out,validate(v),{'materials.csv':raw,'residuals.csv':gaps})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    summary = run(args.base,args.out)
    if args.publish:
        write_json(OUT,summary)
