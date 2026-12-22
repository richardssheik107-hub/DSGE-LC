"""Reconcile order language with dated route output. No order tonnage or exogenous shock."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from . import order_match as om, summer_routes as sr
from .record import (VERIFY, check_hashes, close, fingerprints, finish, mapped, measurement,
                     months, private_directory, read, require, write_json)

OUT = VERIFY/'lc_evidence_route_news_20261222.json'
FILES = list(dict.fromkeys([*om.FILES, om.OUT, *sr.FILES, sr.OUT, Path(__file__).resolve()]))
ADVANCE = om.lang.advance
VOLUME = ['sc','mica','salt','ore','three']
FIELDS = [*VOLUME,*['day_'+k for k in VOLUME],'spot','last','paired','first_log','first_pct']
CLOCKS = ['business','planned','published','first_full','second_full']
PLAN = dict(levels=['2023-01','2025-04'],clocks=CLOCKS,fields=FIELDS,source='45d',
            strong=['up','high'],core=['up','down'],winter=[12,1,2,3],
            spring=om.lang.sc.PLAN['spring'],windows=['before5','after5','before10','after10'],
            note='Retrospective. Preserve all 16 overlapping definitions and one deletion per '
                 'article in each. Calendar comparisons use only supported strata. Other-year '
                 'benchmarks exclude all 12 targets for that clock, even when tags are omitted.')


def clocks(row):
    business = row['month']
    published = datetime.fromisoformat(row['issue']).strftime('%Y-%m')
    require(published in (business,ADVANCE(business)),'Issue outside known scope')
    return dict(business=business,planned=ADVANCE(business),published=published,
                first_full=ADVANCE(published),second_full=ADVANCE(ADVANCE(published)))


def outcomes(base,items):
    old = sr.validate(read(sr.OUT))
    panel = mapped(sr.cost.panel(base),'month')
    releases = mapped(items,'month')
    days = measurement(base/'第一阶段_产业依据与方程检验/研究复核','daily_local.csv','计算结果')
    labels = months(*PLAN['levels'])
    levels = []
    prices = []
    initial = []
    for t in labels:
        row = panel[t]
        a,b,c = [float(row[k+'_t']) for k in sr.rc.ROUTES]
        national = float(row['paired_t'])
        close(a+b+c+float(row['recycle_t'])-national,int(t=='2023-03'))
        levels.append([a,b,c,a+b,a+b+c,national])
        quotes = sorted((v['date'],float(v['P'])) for v in days if v['date'][:7]==t and v['P'])
        require(len(quotes)>0 and len(set(d for d,_ in quotes))==len(quotes),'Spot calendar')
        avg = float(row['monthly_spot'])
        close(float(np.mean([v for _,v in quotes])),avg,1e-6)
        prices.append(np.array([avg,quotes[-1][1]])/float(row['cpi']))
        initial.append(float(row['first_mom_pct']))
        close(initial[-1],releases[t]['lc_now'])
    require(min(initial)>-100 and np.min(levels)>0 and np.min(prices)>0,'Historical levels')
    x = np.asarray(levels)
    growth = 100*np.diff(np.log(x),axis=0)
    daily = 100*np.diff(np.log(x[:,:5]/sr.rc.calendar_days(labels)[:,None]),axis=0)
    price = 100*np.diff(np.log(prices),axis=0)
    for j,rule in enumerate(['average','last']):
        for kind,y in [('monthly',growth[:,4]),('daily',daily[:,4])]:
            target = old['samples'][rule+'_'+kind+'_27']['now']['total']
            close(np.corrcoef(price[:,j],y)[0,1],target)
    raw = np.asarray(initial[1:])
    values = np.column_stack([growth[:,:5],daily,price,growth[:,5],100*np.log1p(raw/100),raw])
    require(values.shape==(27,len(FIELDS)) and np.isfinite(values).all(),'Data')
    return dict(zip(labels[1:],values,strict=True))


def gap(x,strong):
    """No estimate when there is no comparison group."""
    require(len(x)==len(strong) and strong.dtype==bool,'Group dimensions')
    if not strong.any() or strong.all():
        return None
    return x[strong].mean(0)-x[~strong].mean(0)


def season(t):
    return (int(t[5:7])-1)//3+1


def matched(x,strong,targets,key):
    """Average within supported strata, with one vote per stratum."""
    ids = np.array([key(t) for t in targets])
    support,values = [],[]
    for k in sorted(set(ids.tolist())):
        keep = ids==k
        value = gap(x[keep],strong[keep])
        if value is not None:
            support.append(dict(bin=k,counts=counts(strong[keep])))
            values.append(value)
    return support,np.mean(values,axis=0) if values else None


def calendar_control(outcomes,targets):
    """Exclude the complete target set, not just the retained subset."""
    require(len(set(targets))==len(targets) and set(targets)<=outcomes.keys(),'Target dates')
    return {m:[t for t in outcomes if t not in targets and m[5:7]==t[5:7]] for m in targets}


def counts(group):
    return [int(group.sum()),int((~group).sum())]


def summarize(values,fields):
    vals = [v for v in values if v is not None]
    if not vals:
        return dict(n=0)
    a = np.array(vals)
    require(a.shape==(len(vals),len(fields)) and np.isfinite(a).all(),'Gap panel')
    return dict(n=len(vals),**{k:[float(min(col)),float(max(col)),int((col>0).sum())]
                              for k,col in zip(fields,a.T,strict=True)})


def contrasts(x,strong,groups,fields,clock,private):
    full,leave = [],[]
    for j,ids in enumerate(groups):
        for cut in [None,*ids]:
            keep = ids if cut is None else ids[ids!=cut]
            delta = gap(x[keep],strong[keep])
            require(delta is not None,'Lost a group after one omission')
            (full if cut is None else leave).append(delta)
            if clock!='quotes':
                # Separate sample coverage, recycling and aggregate definition.
                keys = ['first_log','paired','three','ore']
                changes = np.diff(x[keep][:,[fields.index(k) for k in keys]],axis=1)
                bridge = gap(changes,strong[keep])
                close(sum(bridge),delta[fields.index('ore')]-delta[fields.index('first_log')])
            private.append(dict(clock=clock,definition=j,drop=-1 if cut is None else int(cut),
                                **dict(zip(fields,delta,strict=True))))
    return dict(all=summarize(full,fields),leave=summarize(leave,fields),
                core=full[0].tolist(),wide=full[-1].tolist())


def controls(x,strong,groups,targets,obs):
    spring = PLAN['spring']+[ADVANCE(m) for m in PLAN['spring']]
    outside_q1 = np.array([int(t[5:7])>3 for t in targets])
    normal = np.array([t not in spring for t in targets])
    base = calendar_control(obs,targets)
    available = np.array([bool(base[t]) for t in targets])
    gap0,gap1,cut,no_q1 = [],[],[],[]
    support = {}
    for index,ids in enumerate(groups):
        sub = ids[available[ids]]
        diffs = np.array([obs[targets[i]]-np.mean([obs[m] for m in base[targets[i]]],axis=0)
                          for i in sub])
        gap0.append(gap(x[sub],strong[sub]))
        gap1.append(gap(diffs,strong[sub]))
        keep = ids[normal[ids]]
        cut.append(gap(x[keep],strong[keep]))
        ren = ids[outside_q1[ids]]
        no_q1.append(gap(x[ren],strong[ren]))
        if index not in (0,len(groups)-1):
            continue
        info = dict(months=counts(strong[ids]),other_year=counts(strong[sub]),
                    excluding_holiday=counts(strong[keep]),excluding_q1=counts(strong[ren]))
        for key,fun in [('exact',lambda t:int(t[5:7])),('quarter',season),('year',lambda t:int(t[:4]))]:
            matches,diff = matched(x[ids],strong[ids],[targets[i] for i in ids],fun)
            # Do not publish any pair of source observations.
            info[key] = matches
            if key=='quarter' and diff is not None:
                info['quarter_direction'] = [int(np.sign(a)) for a in diff]
        support['core' if index==0 else 'wide'] = info
    cols = ['day_ore','day_three','spot','last']
    def subset(series):
        return summarize([None if a is None else a[[FIELDS.index(k) for k in cols]]
                          for a in series],cols)
    return dict(support=support,other_raw=subset(gap0),other_adjusted=subset(gap1),
                excluding_holiday=subset(cut),excluding_q1=subset(no_q1)),base


def cumulative(obs,dates,strong,groups):
    # Sum log changes of the same physical levels only. No chaining of survey first releases.
    columns = ['day_ore','day_three','spot','last']
    ix = [FIELDS.index(k) for k in columns]
    change = np.array([(obs[d['first_full']]+obs[d['second_full']])[ix] for d in dates])
    return summarize([gap(change[ids],strong[ids]) for ids in groups],columns)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and set(v['estimates'])==set(CLOCKS+['quotes']),'Clock plan')
    require(v['same_month']==1 and v['winter']==[1,4] and v['next_equals_first']==1,'Timing')
    for k,r in v['estimates'].items():
        fields = PLAN['windows'] if k=='quotes' else FIELDS
        for label,n in [('all',16),('leave',160)]:
            table = r[label]
            require(table['n']==n and set(table)==set(fields+['n']),'Sample count')
            for j,col in enumerate(fields):
                low,high,positive = table[col]
                require(np.isfinite([low,high]).all() and low<=high and 0<=positive<=n,'Range')
                require((low>0)==(positive==n) and (high>0)==(positive>0),'Signs')
                if label=='all':
                    require(all(low<=r[s][j]<=high for s in ('core','wide')),'Endpoint envelope')
        if k=='quotes':
            continue
        s = r['controls']
        require(s['other_raw']['n']==s['other_adjusted']['n']<=16,'Matched calendar')
        for label in ('core','wide'):
            require(len(r[label])==len(fields),'Columns')
        require(s['support']['core']['months']==[6,2] and s['support']['wide']['months']==[8,4],
                'Cohorts')
        for alt in ('other_raw','other_adjusted','excluding_holiday','excluding_q1'):
            part = s[alt]
            require(0<=part['n']<=16,'Calendar sample')
            if part['n']:
                for field in ('day_ore','day_three','spot','last'):
                    lo,hi,n = part[field]
                    require(lo<=hi and 0<=n<=part['n'] and (lo>0)==(n==part['n']) and
                            (hi>0)==(n>0),'Calendar range')
    require(v['two_months']['n']==16,'Log endpoints')
    release = v['estimates']['published']['controls']['support']
    require(not release['core']['exact'] and release['wide']['exact']==[dict(bin=4,counts=[1,1])],
            'Publication month overlap')
    for key in ('first_full','second_full'):
        s = v['estimates'][key]['controls']['support']['core']
        require(s['excluding_q1'][1]==0 and not s['exact'],'No matched nonwinter comparison')
    return v


def run(base,out):
    private_directory(out)
    prior = om.validate(read(om.OUT))
    src = om.lang.validate(read(om.lang.OUT))
    registry,items = om.lang.panel(base)
    require(registry==src['source'],'Tag evidence')
    cohort = [t for t in items if om.common(t)]
    require([[t['month'],t['label']] for t in cohort]==prior['months'],'Same 12 articles')
    cancelled = [key[6:13] for key in read(om.lang.sc.SPRING)['cancelled']]
    require(sorted(cancelled)==PLAN['spring'],'Lunar New Year months')
    obs = outcomes(base,items)
    strong = np.array([t['label'] in PLAN['strong'] for t in cohort])
    winter = np.array([int(t['month'][5:7]) in PLAN['winter'] for t in cohort])
    groups = []
    for known in prior['sets']:
        ids = np.array([i for i,t in enumerate(cohort)
                        if t['label'] in PLAN['core'] or t['month'] in known['added']])
        require(counts(strong[ids])==known['n'],'Composition')
        groups.append(ids)
    dates = [clocks(t) for t in cohort]
    quotes = np.array([[float(t[k]) for k in PLAN['windows']] for t in cohort])
    event,details,article = [],[],[]
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),winter=counts(strong[winter]),
             same_month=sum(d['business']==d['published'] for d in dates),
             next_equals_first=sum(d['planned']==d['first_full'] for d in dates),
             estimates={'quotes':contrasts(quotes,strong,groups,PLAN['windows'],'quotes',event)})
    v['two_months'] = cumulative(obs,dates,strong,groups)
    for ids,known in zip(groups,prior['sets'],strict=True):
        got = gap(quotes[ids],strong[ids])
        for value,k in zip(got,PLAN['windows'],strict=True):
            close(value,known[k]['gap'])
    for key in CLOCKS:
        targets = [d[key] for d in dates]
        x = np.array([obs[t] for t in targets])
        if key in ('planned','first_full'):
            name = 'paired_realized' if key=='planned' else 'lc_full'
            for ids,known in zip(groups,prior['sets'],strict=True):
                close(gap(x[ids],strong[ids])[-1],known[name]['gap'])
        r = contrasts(x,strong,groups,FIELDS,key,details)
        r['controls'],bench = controls(x,strong,groups,targets,obs)
        v['estimates'][key] = r
        for i,t in enumerate(targets):
            article.append(dict(index=i,business=cohort[i]['month'],stamp=cohort[i]['issue'],
                                tag=cohort[i]['label'],clock=key,target=t,
                                other_years='|'.join(bench[t]),**dict(zip(FIELDS,x[i],strict=True))))
    return finish(out,validate(v),{'targets.csv':article,'deletions.csv':details,'events.csv':event})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.base or args.out:
        require(args.base and args.out,'Input and new private output directory are both required')
        audit = run(args.base,args.out)
        if args.publish:
            write_json(OUT,audit)
    else:
        require(not args.publish,'Recompute before publishing')
        audit = validate(read(OUT))
    print(audit['estimates']['first_full']['all']['day_ore'])
