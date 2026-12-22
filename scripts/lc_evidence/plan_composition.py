"""Dated quantitative reports versus route composition. No ex post route labels in forecasts."""
import argparse
from pathlib import Path

import numpy as np

from . import forward_orders as fo, summer_routes as sr
from .record import (VERIFY, check_hashes, close, fingerprints, finish, mapped, months,
                     private_directory, read, require, write_json)

OUT = VERIFY/'lc_evidence_plan_composition_20261223.json'
FILES = list(dict.fromkeys([*fo.FILES,fo.OUT,*sr.FILES,sr.OUT,Path(__file__).resolve()]))
ROUTES = [*sr.rc.ROUTES,'recycle']
SIGNALS = ['lc_plan','lfp_plan','earlier','initial','miss','spot','ore']
METRICS = ['mica_sc','mica_salt','sc_salt','sc_daily','mica_daily','salt_daily',
           'three_daily','three_monthly','price','log_util_ratio','util_difference']
CLOCKS = ['m','m1','m2']
PLAN = dict(levels=['2023-01','2025-09'],reports=['2023-02','2025-03'],routes=ROUTES,
            signals=SIGNALS,metrics=METRICS,clocks=CLOCKS,weights=['published','plan','surprise'],
            source='46c forecasts unchanged. Vintage month m targets at m, m+1, m+2. '
                   'Later route reports used only for retrospective comparison. '
                   'No measured order volume, firm response, private news date or causal design.',
            sensitivity='Subsequent contrasts chosen after inspecting historical data. '
                        'Omit observations after differencing. Calendar controls are retrospective.',
            rounding_t=5.,rounding_pp=.5,util_ceiling=100.)
lag,advance = fo.sc.lag_month,fo.language.advance


def corr(x,y):
    x,y = np.array(x,float),np.array(y,float)
    require(x.ndim==1 and len(x)==len(y)>=4,'Correlation support')
    x,y = x-x.mean(),y-y.mean(0)
    n = np.linalg.norm(x)*np.linalg.norm(y,axis=0)
    require(np.isfinite(n).all() and np.min(n)>1e-10,'Correlation variance')
    return x@y/n


def market(base):
    known = sr.validate(read(sr.OUT))
    tab = mapped(sr.cost.panel(base),'month')
    dates = months(*PLAN['levels'])
    levels = np.array([[float(tab[t][k+'_t']) for k in ROUTES] for t in dates])
    util = np.array([[float(tab[t][k+'_pct']) for k in ROUTES[:3]] for t in dates])
    p = np.array([float(tab[t]['monthly_spot'])/float(tab[t]['cpi']) for t in dates])
    require(levels.min()>PLAN['rounding_t'] and 0<util.min()<=util.max()<=100 and p.min()>0,
            'Panel levels')
    for t,q in zip(dates,levels,strict=True):
        close(q.sum()-float(tab[t]['paired_t']),float(t=='2023-03'))
        require(tab[t]['report_date']>fo.sc.stamp(t),'Retrospective route vintage')
    days = sr.rc.calendar_days(dates)
    growth = np.diff(np.log(levels[:,:3]),axis=0)
    a,b,c = growth.T
    q = np.diff(np.log(levels[:,:3].sum(1)))
    d = np.diff(np.log(days))
    prices = np.diff(np.log(p))
    for n in (27,32):
        for tag,w in [('monthly',q),('daily',q-d)]:
            close(corr(prices[:n],w[:n]),known['samples'][f'average_{tag}_{n}']['now']['total'])
    require([tab[t]['report'] for t in dates]==['TH2310']+8*['TH2310B']+24*['TH2603'],
            'Report boundary')
    stats = np.column_stack([b-a,b-c,a-c,growth-d[:,None],q-d,q,prices,
                             np.diff(np.log(util[:,1]/util[:,0])),np.diff(util[:,1]-util[:,0])])
    require(stats.shape==(len(dates)-1,len(METRICS)),'Calendar')
    return dates,levels,util,stats


def rate(x,m):
    if x is None:
        return None
    return 100*(np.log1p(x/100)-np.log(int(fo.sc.stamp(m)[-2:])/int(fo.sc.stamp(lag(m))[-2:])))


def quantities(row):
    m = row['month']
    require(row['early_end']<row['quote_end']<row['issue'][:10] and row['issue'][:7] in (lag(m),m),
            'Quote or edition timing')
    if row['prior_plan'] is not None:
        require(row['prior_issue'][:7]<m and row['prior_issue'][:10]<row['issue'][:10],'Old report')
    if row['miss'] is not None:
        close(row['miss'],row['lfp_previous']-row['prior_plan'])
    return dict(lc_plan=rate(row['lc_plan'],m),lfp_plan=rate(row['lfp_plan'],m),
                earlier=rate(row['prior_plan'],lag(m)),initial=rate(row['lfp_previous'],lag(m)),
                miss=row['miss'],spot=row['spot'],ore=row['ore'])


def sample(x,y,index,controls=None):
    u = np.column_stack([x,y])[index]
    if controls is not None:
        z = np.column_stack([np.ones(len(x)),controls])[index]
        require(len(u)-np.linalg.matrix_rank(z)>=4,'Residual degrees of freedom')
        u = u-z@np.linalg.lstsq(z,u,rcond=None)[0]
    return corr(u[:,0],u[:,1:])


def compare(x,y,t,controls=None):
    n = len(x)
    require(y.shape==(n,len(CLOCKS),len(METRICS)),'Timing table')
    vals = y.reshape(n,-1)
    keep = np.ones(n,bool)
    def run(i):
        return sample(x,vals,i,controls).reshape(len(CLOCKS),len(METRICS))
    all_months = run(keep)
    leave = np.stack([run(t!=k) for k in t])
    return dict(n=n,r=all_months.tolist(),low=leave.min(0).tolist(),high=leave.max(0).tolist())


def shared_loadings(x,t,n):
    """Weights on each monthly utilization level in the centered sum of cross-products."""
    require(len(x)==len(t) and len(set(t))==len(t) and min(t)>=0 and max(t)+1<n,'Calendar indices')
    u = np.asarray(x)-np.mean(x)
    w = np.zeros(n)
    np.add.at(w,t+1,u)
    np.add.at(w,t,-u)
    return u,w


def rounding_interval(w,levels,step):
    """Sharp interval for sum_t w_t log(mica_t/sc_t) with shared printed months."""
    z = levels[:,:2]
    require(z.min()>step>=0,'Positive reporting interval')
    weighted = w[:,None]*np.array([-1.,1.])
    return [float(np.sum(weighted*np.log(z+s*step*np.sign(weighted)))) for s in (-1,1)]


def timing(x,t,util,f,step,detail=None):
    """Smallest uniform pre/post utilization spread that can absorb the monthly covariance."""
    u,w = shared_loadings(x,t,len(util))
    require(len(f)==len(x) and min(f)>=0 and max(f)<1 and step>=0,'Day fractions')
    s = np.array([-1.,1.])
    nominal = float(w@(util[:,:2]@s))
    close(nominal,float(u@np.diff(util[:,:2]@s)[t]))
    high = PLAN['util_ceiling']
    require(util[:,:2].min()>=step and util[:,:2].max()<=high-step,'Rate boundaries')
    # The same reported level appears with opposite coefficients in successive differences.
    loss = 2*step*np.sum(abs(w))
    alpha = min(1.,max(0.,nominal)/loss) if loss else 0.
    z = util[:,:2]-alpha*step*np.sign(w[:,None])*s
    denom = 2*(np.abs(u)@f)
    require(denom>0,'At least one report during the month')
    critical = max(0.,nominal-loss)/denom
    d = critical*np.sign(u)[:,None]*s*(f>0)[:,None]
    before = z[t+1]+(1-f[:,None])*d
    after = z[t+1]-f[:,None]*d
    low,hi = min(before.min(),after.min()),max(before.max(),after.max())
    # The analytic lower bound is exact only if its witness is feasible.
    require(0<=low<=hi<=high,'Witness outside physical support')
    close(np.max(abs(f[:,None]*before+(1-f[:,None])*after-z[t+1])),0.,1e-10)
    close(np.max(np.abs(before-after)),critical,1e-10)
    gap = float(u@((after-z[t])@s))
    close(gap,min(0.,nominal),1.e-9)
    if detail is not None:
        for j,i in enumerate(t):
            for k,name in enumerate(ROUTES[:2]):
                detail.append(dict(month_index=int(i)+1,route=name,pre_fraction=f[j],
                                   previous=z[i,k],current=z[i+1,k],
                                   pre=before[j,k] if f[j]>0 else None,post=after[j,k]))
    return dict(monthly=nominal,rounding=float(loss),denominator=float(denom),
                min_spread=float(critical),post=gap,min_rate=float(low),max_rate=float(hi))


def issue_fraction(row,include):
    if row['issue'][:7]==lag(row['month']):
        return 0.
    require(row['issue'][:7]==row['month'],'Outside plan clock')
    return (int(row['issue'][8:10])-int(not include))/int(fo.sc.stamp(row['month'])[-2:])


def observed_at(d,key):
    if key=='earlier':
        return d['prior_issue'][:10]
    if key in ('spot','ore'):
        return d['quote_end']
    return d['issue'][:10]


def issuance(records,dates,levels,util,stats):
    sample_months = months(*PLAN['reports'])
    by_month = mapped([r for r in records if r['target']=='next'],'month')
    source = [by_month[m] for m in sample_months]
    table = [quantities(r) for r in source]
    periods = np.array([dates.index(m)-1 for m in sample_months])
    common = np.array([all(r[k] is not None for k in SIGNALS) for r in table])
    require(periods.min()==0 and periods.max()+2<len(stats),'All dated outcomes')
    info,local,witness = {},[],[]
    for key in SIGNALS:
        active = np.array([r[key] is not None for r in table])
        t = periods[active]
        x = np.array([r[key] for r in table if r[key] is not None])
        records0 = [r for r,k in zip(source,active) if k]
        y = stats[t[:,None]+np.arange(3)]
        entry = compare(x,y,t)
        entry['before_month'] = sum(observed_at(r,key)[:7]<r['month'] for r in records0)
        entry['same_vintage'] = int(sum(t>=9))
        overlap = common[active]
        entry['common'] = compare(x[overlap],y[overlap],t[overlap])
        for i,r in enumerate(records0):
            previous = by_month[lag(r['month'])]
            if r['prior_issue']:
                require(r['prior_issue']==previous['issue'],'Previous edition')
            row = dict(signal=key,m=r['month'],release=r['issue'],previous=r['prior_issue'],
                       report_sha=r['sha'],prior_sha=previous['sha'] if r['prior_issue'] else '',
                       available=observed_at(r,key),quote_end=r['quote_end'],input=x[i])
            for h,k in enumerate(CLOCKS):
                target = dates[t[i]+1+h]
                require(not h or r['issue'][:7]<target,'Entire target month must follow release')
                row[k+'_label'] = target
                row.update({k+'_'+label:y[i,h,j] for j,label in enumerate(METRICS)})
            local.append(row)
        info[key] = entry
        if key!='miss':
            continue
        # Compare earlier plan, first release and the difference on exactly the same dates.
        pair = [r for r,k in zip(table,active) if k]
        prior = np.array([r['earlier'] for r in pair])
        initial = np.array([r['initial'] for r in pair])
        entry['matched'] = {k:compare(v,y,t) for k,v in [('earlier',prior),('initial',initial)]}
        calendar = np.array([[fo.sc.calendar_features(r['month'])[k]
                              for k in ('sin','cos','spring','return_month')] for r in records0])
        quoted = np.array([[r['spot_old'],r['spot']] for r in records0])
        lc = np.array([[rate(r['previous'],lag(r['month'])),rate(r['lc_plan'],r['month'])]
                       for r in records0])
        entry['controls'] = {k:compare(x,y,t,z) for k,z in [
            ('calendar',calendar),('prior_quotes',np.column_stack([prior,quoted])),
            ('both_lc',np.column_stack([prior,quoted,lc])),
            ('both_calendar',np.column_stack([prior,quoted,lc,calendar]))]}
        windows = [(t<j)|(t>=j+3) for j in range(len(sample_months)-2)]
        omit = np.array([corr(x[m],y[m,:,0]) for m in windows if not m.all()])
        entry['block'] = [omit.min(0).tolist(),omit.max(0).tolist()]
        f = np.array([issue_fraction(r,True) for r in records0])
        winter = np.array([r['winter'] for r in records0])
        entry['cuts'] = {k:compare(x[i],y[i],t[i]) for k,i in [
            ('within_month',f>0),('summer',~winter),('later_table',t>=9)]}
        u,w = shared_loadings(x,t,len(util))
        entry['intervals'] = {}
        for j,label,z,v in [(0,'volume',levels,PLAN['rounding_t']),(9,'util',util,PLAN['rounding_pp'])]:
            denom = np.linalg.norm(u)*np.linalg.norm(y[:,0,j]-y[:,0,j].mean())
            close(float(w@np.log(z[:,1]/z[:,0]))/denom,entry['r'][0][j])
            entry['intervals'][label] = (np.array(rounding_interval(w,z,v))/denom).tolist()
        entry['clock'] = {}
        for include in [True,False]:
            frac = np.array([issue_fraction(r,include) for r in records0])
            for step in [0.,PLAN['rounding_pp']]:
                proof = []
                result = timing(x,t,util,frac,step,proof)
                for row in proof:
                    month = dates[row['month_index']]
                    witness.append(dict(month=month,issue=by_month[month]['issue'],
                                        through=include,tolerance=step,**row))
                if include:
                    loo = []
                    for k in t:
                        keep = t!=k
                        loo.append(timing(x[keep],t[keep],util,frac[keep],step)['min_spread'])
                    result['leave'] = [min(loo),max(loo)]
                entry['clock'][('through' if include else 'before')+str(step)] = result
        entry['quote'] = corr(x,quoted).tolist()
        # Compare the same strictly pre-month plan across target clocks. No new forecast here.
        entry['earlier_dates'] = [r['prior_issue'][:10] for r in records0]
        entry['report_dates'] = [r['issue'][:10] for r in records0]
    return info,local,witness


def allocate(previous,current,y,a,b):
    """Allocate national loss changes using lagged volume weights, with a separate vintage bridge."""
    require(previous.shape==current.shape==(len(a),4) and min(previous.min(),current.min())>0,
            'Paired four-route volumes')
    shares = previous/previous.sum(1,keepdims=True)
    rates = 100*(current/previous-1.)
    total = 100*(current.sum(1)/previous.sum(1)-1.)
    close(np.max(abs(np.sum(shares*rates,axis=1)-total)),0.,1e-10)
    d = b-a
    mid = (b+a)/2
    basis = shares*(rates-mid[:,None])
    mse = 2*d[:,None]*basis
    # Scale the leg through the midpoint, holding national rather than route losses fixed.
    cap = np.divide(np.abs(d),2*np.abs(total-mid),out=np.ones_like(d),where=total!=mid)
    mae = 2*(np.sign(d)*np.minimum(cap,1.))[:,None]*basis
    terms = {}
    for name,block,loss in [('mae',mae,np.abs),('mse',mse,np.square)]:
        original = loss(y-a)-loss(y-b)
        projected = loss(total-a)-loss(total-b)
        close(abs(block.sum(1)-projected).max(),0.,1.e-9)
        terms[name] = np.column_stack([original,projected,block,original-projected])
    return terms


def dated_score(data,prior,dates,levels,stats):
    runs,logs = {},[]
    for signal in PLAN['weights']:
        selected = fo.forecast(data,signal,'next')
        ref = prior['results'][signal]['targets']['next']
        require([r['month'] for r in selected]==ref['dates'],'Prediction dates')
        for key,v in fo.score(selected).items():
            close(v,ref['scores']['expanding'][key],1.e-9)
        for r in selected:
            require(r['last'][:10]<r['issue'][:10] and r['issue'][:7]<advance(r['month'])
                    and r['trained']>=fo.PLAN['minimum'],'Premature training label')
        t = np.array([dates.index(r['month']) for r in selected])
        y,a,b = [np.array([r[key] for r in selected]) for key in ['y','reference','augmented']]
        components = allocate(levels[t],levels[t+1],y,a,b)
        actual = 100*(levels[t+1]/levels[t]-1.)
        # Distinguish direct scores on each route from the national loss decomposition.
        direct = abs(actual-a[:,None])-abs(actual-b[:,None])
        ans = dict(n=len(y),before_end=sum(not r['complete'] for r in selected),
                   direct_gain=direct.mean(0).tolist(),
                   adjustment_corr=corr(b-a,stats[t]).tolist())
        for name,values in components.items():
            leave = (values.sum(0)-values)/(len(values)-1)
            ans[name] = dict(average=values.mean(0).tolist(),leave_low=leave.min(0).tolist(),
                             leave_high=leave.max(0).tolist())
        runs[signal] = ans
        for i,r in enumerate(selected):
            row = dict(signal=signal,issue=r['issue'],target=dates[t[i]+1],release=r['release'],
                       training=r['training'],last_label=r['last'],y=y[i],baseline=a[i],updated=b[i])
            for key,val in components.items():
                row.update({key+'_'+k:w for k,w in zip(['first','later',*ROUTES,'bridge'],val[i])})
            logs.append(row)
    return runs,logs


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['editions'])==SIGNALS and list(v['replay'])==PLAN['weights'],
            'Design')
    prior = read(fo.OUT)
    tab = [x for x in prior['clock'] if x['target']=='next' and x['month']>=PLAN['reports'][0]]
    require([x['month'] for x in tab]==months(*PLAN['reports']),'Calendar')
    old = {'earlier':'prior_plan','initial':'lfp_previous','lfp_plan':'lfp_plan','miss':'miss'}
    def check(z,n):
        a,b,c = [np.array(z[k]) for k in ('low','r','high')]
        require(z['n']==n and a.shape==b.shape==c.shape==(3,len(METRICS)) and
                min(a.min(),b.min())>=-1-1e-12 and max(b.max(),c.max())<=1+1e-12 and
                (a<=c).all(),'Score range')
    for k,z in v['editions'].items():
        sel = [q for q in tab if k not in old or q[old[k]]]
        check(z,len(sel))
        check(z['common'],sum(all(q[c] for c in old.values()) for q in tab))
        require(z['before_month']==sum(observed_at(q,k)[:7]<q['month'] for q in sel) and
                z['same_vintage']==sum(q['month']>='2023-11' for q in sel),'Report support')
    z = v['editions']['miss']
    for key,old_key in [('earlier_dates','prior_issue'),('report_dates','issue')]:
        require(z[key]==[d[old_key][:10] for d in tab if d['miss']],'Report dates')
    for item in [*z['controls'].values(),*z['matched'].values()]:
        check(item,z['n'])
    for k,n in [('within_month',z['n']-z['before_month']),('summer',sum(q['miss'] and not q['winter'] for q in tab)),
                ('later_table',z['same_vintage'])]:
        check(z['cuts'][k],n)
    for k,j in [('volume',0),('util',9)]:
        lo,hi = z['intervals'][k]
        require(lo<=z['r'][0][j]<=hi,'Log support')
    require(list(z['matched'])==['earlier','initial'] and
            list(z['controls'])==['calendar','prior_quotes','both_lc','both_calendar'],
            'Comparison design')
    require(set(z['clock'])=={'through0.0','before0.0','through0.5','before0.5'},'Timing bounds')
    for tag,item in z['clock'].items():
        if tag.endswith('0.0'):
            close(item['rounding'],0.)
        if tag.startswith('through'):
            require(0<=item['leave'][0]<=item['leave'][1],'Timing sensitivity')
        close(item['monthly'],z['clock']['through0.0']['monthly'],1.e-9)
        close(item['min_spread']*item['denominator'],max(0.,item['monthly']-item['rounding']),1e-9)
        close(item['post'],min(0.,item['monthly']),1e-9)
        require(0<=item['min_rate']<=item['max_rate']<=PLAN['util_ceiling'] and
                item['min_spread']>=0 and item['denominator']>0,'Feasible witness')
    for k,o in v['replay'].items():
        ref = prior['results'][k]['targets']['next']['scores']['expanding']
        require(o['n']==ref['n'] and len(o['adjustment_corr'])==len(METRICS),'Review dates')
        require(len(o['direct_gain'])==len(ROUTES) and np.isfinite(o['direct_gain']).all(),
                'Direct route scores')
        for name in ('mae','mse'):
            x = o[name]['average']
            close(x[0],ref['gain'] if name=='mae' else ref['rmse']**2-ref['with_rmse']**2,1e-9)
            close(x[0],x[1]+x[-1],1e-9)
            close(x[1],sum(x[2:-1]),1e-9)
            require(len(x)==7 and all(a-1.e-10<=b<=c+1.e-10 for a,b,c in zip(
                o[name]['leave_low'],x,o[name]['leave_high'],strict=True)),'Attribution')
    return v


def run(base,out):
    private_directory(out)
    prior = fo.validate(read(fo.OUT))
    data = fo.panel(*fo.sources(base))
    require(fo.metadata(data)==prior['clock'],'Vintage inputs')
    dates,levels,util,stats = market(base)
    editions,local,witness = issuance(data,dates,levels,util,stats)
    replay,losses = dated_score(data,prior,dates,levels,stats)
    report = dict(plan=PLAN,sha256_lf=fingerprints(FILES),editions=editions,replay=replay)
    return finish(out,validate(report),{'calendar.csv':local,'losses.csv':losses,'rates.csv':witness})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['base','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    value = run(a.base,a.out)
    if a.publish:
        write_json(OUT,value)
