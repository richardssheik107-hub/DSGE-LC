"""Sequential industry nowcasts from dated LC production surveys, with no estimation of the DSGE."""
import argparse
import calendar
from datetime import date
from pathlib import Path
import re

import numpy as np

from . import cross_outlook as cross
from .record import (HERE, ROOT, VERIFY, check_hashes, close, digest, finish, fingerprints,
                     mapped, measurement, private_directory, read, require, rows, write_json)

SPEC = HERE/'schedule_clock_scope.json'
OUT = VERIFY/'lc_evidence_schedule_clock_20261220.json'
PLAN = read(SPEC)
smm = cross.survey
SPRING = ROOT/'references/lc_phase1_spring_20261216.json'
FILES = [SPEC,Path(__file__).resolve(),SPRING,*cross.FILES,cross.OUT,smm.SPEC,smm.PHASE1]
CASES = dict(smm_lc=('smm','lc'),steel_local=('steel','local'),steel_original=('steel','original'),
             steel_lc=('steel','lc'),smm_lfp=('smm','lfp'),steel_lfp=('steel','lfp'),
             smm_lfp_control=('smm','lfp'),smm_lc_control=('smm','lc'))
MODES = ('expanding','rolling','locked')
MODELS = ('zero','lagged','calendar','baseline','augmented')
MINIMUM,TAIL = PLAN['minimum'],PLAN['tail']


def stamp(m):
    y,n = map(int,m.split('-'))
    return date(y,n,calendar.monthrange(y,n)[1]).isoformat()


def lag_month(m):
    y,n = map(int,m.split('-'))
    return f'{y-(n==1)}-{(n-2)%12+1:02d}'


def calendar_features(m):
    day,lag = int(stamp(m)[8:]),int(stamp(lag_month(m))[8:])
    theta = 2*np.pi*int(m[5:])/12
    return dict(days=100*(day/lag-1),spring=int(m in PLAN['spring']),
                return_month=int(lag_month(m) in PLAN['spring']),sin=np.sin(theta),cos=np.cos(theta))


def quote_features(available,issue,delay=0):
    """Only completed quote intervals, using both prices on every endpoint."""
    vis = [row for row in available if row[0]<issue[:10]]
    n = PLAN['returns']
    require(delay>=0 and len(vis)>=n+delay+1,'Insufficient past prices')
    use = vis[len(vis)-delay-n-1:len(vis)-delay]
    require(len(use)==n+1 and [d for d,*_ in use]==sorted({r[0] for r in use}) and
            all(min(a,b)>0 for d,a,b in use),'Daily dates')
    return dict(quote_start=use[0][0],quote_end=use[-1][0],quote_path='|'.join(t[0] for t in use),
                spot=100*np.log(use[-1][1]/use[0][1]),ore=100*np.log(use[-1][2]/use[0][2]))


def downstream(sentence,m):
    first = sentence.split('。',1)[0]
    expected = str(int(m[5:]))+'月'
    require(first.startswith((expected,m[:4]+'年'+expected)) and '磷酸铁锂' in first and
            '产量' in first and '环比' in first,'First LFP statement '+m)
    entry = smm.PATT.search(first)
    require(entry and '预计' not in first[:entry.start()].split('（')[0],'Actual LFP')
    value = smm.rate(first[:entry.end()])[0]
    require(value[0]==value[1],'Ambiguous growth')
    return value[0],bool(re.search('约|近',entry[1]))


def observation(m,at,y,source,approx=False):
    require(np.isfinite(y) and y>-100 and at[:7]>=m,'Publication')
    return dict(month=m,release=at,value=float(y),sha=source,approx=bool(approx))


def origins(base,lab):
    from bs4 import BeautifulSoup
    cross.validate(read(cross.OUT))
    smm.validate(read(smm.OUT))
    require(['issue_'+t for t in PLAN['spring']]==[k[:-2] for k in read(SPRING)['cancelled']],'Calendar')
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    folder = lab/'产量预期'
    clock = rows(folder/'核算/clock.csv',read(smm.OUT)['local_sha256']['clock.csv'])
    k = '产量版本.csv'
    metadata = rows(home/'第一阶段交付_20261217'/k,read(smm.PHASE1)['local_sha256'][k])
    daily = [(v['date'],float(v['P']),float(v['sc6_usd'])) for v in measurement(home,'daily_local.csv','计算结果')
             if v['P'] and v['sc6_usd']]
    require([v[0] for v in daily]==sorted({v[0] for v in daily}) and
            [v['month'] for v in clock]==[v['month'] for v in metadata]==smm.DATES,'Calendar panel')
    reports,targets = dict(smm=[],steel=[]),dict(lc=[],lfp=[],local=[],original=[])
    for i in range(-1,len(clock)):
        if i<0:
            r = clock[0]
            src = folder/'原件/SMM2210.html'
            m,publication,sig = lag_month(r['month']),r['reported'],r['sha256']
        else:
            r,meta = clock[i],metadata[i]
            m,publication,sig = r['month'],r['release'],r['actual_sha256']
            src = home/('补充核验' if m=='2024-08' else '来源原件')/(meta['source_key']+'.html')
            require(sig==meta['source_sha256'] and publication==meta['published_at'],'Release date')
        require(digest(src)==sig,'Article hash '+m)
        if m!='2024-08':
            soup = BeautifulSoup(src.read_bytes(),'lxml',from_encoding='utf8')
            pts = [z.get_text(strip=True) for z in soup.find_all('p')]
            require(publication in soup.get_text(' ',strip=True),'Page timestamp')
            y,approx = downstream(pts[pts.index('磷酸铁锂')+1],m)
            targets['lfp'].append(observation(m,publication,y,sig,approx))
        if i<0:
            q = smm.rate(pts[pts.index('碳酸锂')+1].split('。')[0])[0][0]
        else:
            q = float(r['actual_pct'])
        targets['lc'].append(observation(m,publication,q,sig))
        if i>=0 and r['low']:
            previous = targets['lc'][-2]
            require(previous['release']==r['reported'] and previous['sha']==r['sha256'] and
                    previous['month']==lag_month(m),'Same issue')
            reports['smm'].append(dict(month=m,issue=r['reported'],sha=r['sha256'],previous=previous['value'],
                low=float(r['low']),high=float(r['high']),lfp_plan=float(r['lfp_pct']) if r['lfp_pct'] else None,
                expanded=False))
    myst = lab/'Mysteel'
    archive = mapped(rows(myst/'archive.csv',read(cross.REF)['private_sha256']['archive.csv']),'code')
    for i,r in enumerate(cross.archived(myst)):
        m = r['month']
        a = archive[r['plan_code']]
        require(a['month']==lag_month(m),'Mysteel issue month')
        b = float(r['prior_t'])
        forecast = 100*(float(r['planned_t'])/b-1)
        reports['steel'].append(dict(month=m,issue=r['plan_reported'],sha=r['plan_sha256'],
            previous=float(a['actual_pct']),low=forecast,high=forecast,lfp_plan=None,expanded=bool(r['old_t'])))
        for target,amount in [('local',r['actual_t']),('original',r['old_t'] or r['actual_t'])]:
            if not i:
                targets[target].append(observation(lag_month(m),a['reported'],float(a['actual_pct']),a['sha256']))
            targets[target].append(observation(m,r['reported'],100*(float(amount)/b-1),r['sha256']))
    require([len(targets[k]) for k in ('lc','lfp','local','original')]==[36,35,18,18] and
            [len(reports[k]) for k in ('smm','steel')]==[29,17],'Release counts')
    return reports,targets,daily


def at_issue(report,history,quotes,delay=0,asof=None):
    m = report['month']
    cutoff = asof or report['issue']
    require(report['issue']<=cutoff,'Forecast not known')
    latest = max((r for r in history if r['month']<m and r['release']<=cutoff),key=lambda q:q['release'])
    return dict(**report,origin=cutoff,lag=latest['value'],lag_date=latest['release'],lag_month=latest['month'],
                lag_sha=latest['sha'],signal=.5*(report['low']+report['high']),**calendar_features(m),
                **quote_features(quotes,cutoff,delay))


def panel(case,reports,targets,quotes,delay=0):
    provider,target = CASES[case]
    bymonth = mapped(targets[target],'month')
    result = []
    for r in reports[provider]:
        m = r['month']
        if (case.endswith('_control') and r['lfp_plan'] is None) or m not in bymonth:
            continue
        x = at_issue(r,targets[target],quotes,delay)
        prev = bymonth.get(str(int(m[:4])-1)+m[4:])
        known = prev is not None and prev['release']<=x['origin']
        x.update(year_ago=prev['value'] if known else None,year_date=prev['release'] if known else '')
        v = bymonth[m]
        require(x['origin']<v['release'] and x['quote_end']<x['origin'][:10],'Predictor timing')
        result.append(dict(**x,release=v['release'],y=v['value'],outcome_sha=v['sha'],approx=v['approx']))
    require([r['origin'] for r in result]==sorted({r['origin'] for r in result}),'Order')
    return result


def ridge(history,current,features):
    """Minimize mean squared error plus a fixed penalty using only training moments."""
    design = np.array([[r[k] for k in features] for r in history],float)
    y = np.array([r['y'] for r in history],float)
    x = np.array([current[k] for k in features],float)
    require(np.isfinite(design).all() and np.isfinite(x).all() and np.isfinite(y).all(),'Finite values')
    mu,sd = design.mean(axis=0),design.std(axis=0)
    keep = sd>1e-12
    if not keep.any():
        return float(y.mean())
    z = (design[:,keep]-mu[keep])/sd[keep]
    h = (x[keep]-mu[keep])/sd[keep]
    coef = np.linalg.solve(z.T@z+len(y)*PLAN['penalty']*np.eye(z.shape[1]),z.T@(y-y.mean()))
    return float(y.mean()+h@coef)


def training(data,cutoff,rolling=False):
    # The prior month can be a contemporaneous input, never a same-day training label.
    train = [t for t in data if t['release'][:10]<cutoff[:10]]
    require(all(r['origin']<r['release'] for r in train),'Publication order')
    return train[-MINIMUM:] if rolling else train


def models(case,train,test):
    fields = list(PLAN['features'])
    if case in ('steel_lc','smm_lfp','steel_lfp','smm_lfp_control'):
        fields += ['lag']
    if case.endswith('_control'):
        fields += ['lfp_plan']
    cal = ridge(train,test,fields)
    no_quotes = ridge(train,test,fields+['signal'])
    fields += PLAN['prices']
    pred = dict(zero=0.,lagged=test['lag'],calendar=cal,baseline=ridge(train,test,fields),
                augmented=ridge(train,test,fields+['signal']),no_quotes=no_quotes)
    if CASES[case][1]!='lfp':
        pred['direct'] = test['signal']
    if case=='smm_lfp_control':
        pred['own'] = test['lfp_plan']
    if CASES[case][0]=='smm':
        for k in ('low','high'):
            pred[k] = ridge(train,test,fields+[k])
    return pred


def forecast(case,raw,mode):
    require(mode in MODES,'Evaluation mode')
    eligible = [r for r in raw if len(training(raw,r['origin']))>=MINIMUM]
    require(len(eligible)>=TAIL,'Tail too short '+case)
    if mode=='locked':
        eligible = eligible[-TAIL:]
    output = []
    for row in eligible:
        freeze = eligible[0]['origin'] if mode=='locked' else row['origin']
        sample = training(raw,freeze,mode=='rolling')
        require(len(sample)>=MINIMUM and max(t['release'][:10] for t in sample)<freeze[:10] and
                max(t['month'] for t in sample)<row['month'],'Training availability')
        pred = models(case,sample,row)
        output.append(dict(month=row['month'],origin=row['origin'],cutoff=freeze,release=row['release'],
                           year_ago=row['year_ago'],year_date=row['year_date'],
                           trained=len(sample),last_label=max(r['release'] for r in sample),
                           training='|'.join(r['month'] for r in sample),y=row['y'],pred=pred,
                           approx=row['approx'],expanded=row['expanded']))
    return output


def losses(records,first='baseline',second='augmented'):
    if not records:
        return dict(n=0)
    y = np.array([r['y'] for r in records])
    def errors(k):
        return np.abs(np.array([r['pred'][k] for r in records])-y)
    a,b = errors(first),errors(second)
    gain = a-b
    return dict(n=len(y),reference=float(a.mean()),with_signal=float(b.mean()),
                gain=float(gain.mean()),wins=int((gain>1e-12).sum()))


def performance(pred):
    y = np.array([r['y'] for r in pred])
    stats = {}
    for k in pred[0]['pred']:
        z = np.array([r['pred'][k] for r in pred])-y
        stats[k] = dict(mae=float(abs(z).mean()),rmse=float(np.sqrt(np.mean(z*z))))
    return stats


def measure(pred):
    dates = [r['month'] for r in pred]
    checks = dict(all=pred,without_q1=[r for r in pred if int(r['month'][5:])>3],
                  below_extreme=[r for r in pred if abs(r['y'])<PLAN['extreme_pp']],
                  completed=[r for r in pred if r['release'][:10]>stamp(r['month'])],
                  exact_wording=[r for r in pred if not r['approx']],
                  no_expansion=[r for r in pred if not r['expanded']],
                  before_month=[r for r in pred if r['origin'][:7]<r['month']])
    cuts = {k:losses(v) for k,v in checks.items()}
    cuts['no_daily'] = losses(pred,'calendar','no_quotes')
    annual = [dict(r,pred=dict(r['pred'],annual=r['year_ago'])) for r in pred if r['year_date']]
    require(all(r['year_date']<=r['origin'] for r in annual),'Past calendar year')
    same = dict(months=[r['month'] for r in annual],errors=performance(annual) if annual else {})
    leave = [losses(pred[:i]+pred[i+1:])['gain'] for i in range(len(pred))]
    details = [{k:r[k] for k in ('month','cutoff','last_label','trained')} for r in pred]
    return dict(months=dates,errors=performance(pred),checks=cuts,annual=same,training=details,
                leave=[min(leave),max(leave)],min_omitting=dates[np.argmin(leave)])


def common(data,mysteel,targets,quotes):
    """Same forecast origins and target. Fit only the prior SMM baseline."""
    other = mapped(mysteel,'month')
    records = []
    for original in data:
        m = original['month']
        if m not in other:
            continue
        v = other[m]
        origin = max(original['origin'],v['issue'])
        require(origin<original['release'],'Target already revealed')
        cur = dict(original)
        cur.update(origin=origin,**quote_features(quotes,origin))
        latest = max((t for t in targets if t['release']<=origin and t['month']<m),key=lambda d:d['release'])
        require(latest['month']==cur['lag_month'] and latest['release']==cur['lag_date'],'Joint lag')
        past = training(data,origin)
        require(len(past)>=MINIMUM and max(z['month'] for z in past)<m,'Common clock')
        b = models('smm_lc',past,cur)['baseline']
        s,a = original['signal'],v['low']
        p = dict(baseline=b,smm=s,mysteel=a,blend_smm=(s+b)/2,blend_steel=(a+b)/2)
        records.append(dict(month=m,origin=origin,quote_end=cur['quote_end'],quote_start=cur['quote_start'],
                            first_smm=original['origin'],first_steel=v['issue'],release=original['release'],
                            n=len(past),last_label=max(z['release'] for z in past),y=original['y'],pred=p))
    strict = [r for r in records if r['release'][:10]>stamp(r['month'])]
    return dict(months=[r['month'] for r in records],errors=performance(records),
                n_strict=len(strict),strict=performance(strict)),records


def validity(perf):
    require(set(MODELS).issubset(perf) or 'blend_steel' in perf,'Model list')
    for x in perf.values():
        require(0<=x['mae']<=x['rmse']+1e-11 and np.isfinite(x['rmse']),'Loss')


def validate(v):
    check_hashes(v,FILES)
    cross.validate(read(cross.OUT))
    require(list(v['experiments'])==list(CASES) and v['lfp_missing']==['2024-08'],'Panels')
    expected = [29,17,17,17,28,16,21,22]
    for (case,r),n in zip(v['experiments'].items(),expected,strict=True):
        require(len(r['dates'])==n and r['dates']==sorted(set(r['dates'])),'Sample')
        require([x['month'] for x in r['audit']]==r['dates'],'Audit dates')
        for row in r['audit']:
            require(row['quote_end']<row['origin'][:10] and row['lag_date']<=row['origin']<row['release']
                    and row['lag_month']<row['month'] and row['quote_start']<row['quote_end'],'As of')
        first = r['expanding']['months']
        require(first==r['rolling']['months']==r['delayed']['months'] and
                first[-TAIL:]==r['locked']['months'] and set(first).issubset(r['dates']),'Test periods')
        eligible = [a['month'] for a in r['audit'] if sum(t['release'][:10]<a['origin'][:10]
                                                         for t in r['audit'])>=MINIMUM]
        require(eligible==first,'Complete forecast history')
        index = mapped(r['audit'],'month')
        for k in (*MODES,'delayed'):
            z = r[k]
            validity(z['errors'])
            require([a['month'] for a in z['training']]==z['months'],'Training calendar')
            for a in z['training']:
                when = index[z['months'][0] if k=='locked' else a['month']]['origin']
                labels = [t['release'] for t in r['audit'] if t['release'][:10]<when[:10]]
                require(a['cutoff']==when and a['last_label']==max(labels) and a['trained']==
                        (MINIMUM if k=='rolling' else len(labels)),'As-of training')
            annual = z['annual']
            require(set(annual['months']).issubset(z['months']) and
                    bool(annual['months'])==bool(annual['errors']),'Year-ago overlap')
            if annual['months']:
                validity(annual['errors'])
            g = z['checks']['all']
            require(g['n']==len(z['months']) and z['min_omitting'] in first,'Prediction count')
            close(g['reference'],z['errors']['baseline']['mae'],1e-11)
            close(g['with_signal'],z['errors']['augmented']['mae'],1e-11)
            require(z['leave'][0]-1e-10<=g['gain']<=z['leave'][1]+1e-10,'Omission')
            for a in z['checks'].values():
                require(0<=a['n']<=g['n'],'Subsample')
                if a['n']:
                    require(0<=a['wins']<=a['n'] and min(a['reference'],a['with_signal'])>=0,'Loss pair')
                    close(a['gain'],a['reference']-a['with_signal'],1e-11)
    common_panel = v['common']
    require(common_panel['months']==smm.ACTIVE[-11:] and common_panel['n_strict']==9,'Joint timing')
    validity(common_panel['errors'])
    validity(common_panel['strict'])
    return v


def build(base,lab):
    sig = fingerprints(FILES)
    sources,targets,quotes = origins(base,lab)
    audit,logs = [],[]
    result = {}
    for case in CASES:
        table = panel(case,sources,targets,quotes)
        delayed = panel(case,sources,targets,quotes,PLAN['quote_delay'])
        keys = ['month','origin','quote_start','quote_end','lag_date','lag_month','release']
        if case=='smm_lc':
            joint,paired = common(table,sources['steel'],targets['lc'],quotes)
        v = dict(dates=[r['month'] for r in table],audit=[{k:r[k] for k in keys} for r in table])
        for tag,records in [('main',table),('delayed',delayed)]:
            audit.extend(dict(case=case,clock=tag,**r) for r in records)
        for mode in (*MODES,'delayed'):
            p = forecast(case,delayed if mode=='delayed' else table,'expanding' if mode=='delayed' else mode)
            v[mode] = measure(p)
            for z in p:
                info = {k:t for k,t in z.items() if k!='pred'}
                logs.extend(dict(case=case,mode=mode,**info,model=k,prediction=t,error=t-z['y'])
                            for k,t in z['pred'].items())
        result[case] = v
    missing = [t for t in smm.DATES if t not in mapped(targets['lfp'],'month')]
    stamped = validate(dict(sha256_lf=sig,experiments=result,common=joint,lfp_missing=missing))
    return stamped,{'visibility.csv':audit,'predictions.csv':logs,'joint.csv':[
        dict(**{k:v for k,v in r.items() if k!='pred'},**r['pred']) for r in paired],
        'labels.csv':[dict(target=key,**item) for key,obs in targets.items() for item in obs]}


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','lab','out'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.base or args.lab or args.out:
        require(args.base and args.lab and args.out,'Complete inputs')
        result,tables = build(args.base,args.lab)
        rec = finish(private_directory(args.out),result,tables)
        if args.publish:
            write_json(OUT,rec)
    else:
        require(not args.publish,'Local records required')
        rec = validate(read(OUT))
    print([(k,v['expanding']['checks']['all']['n'],round(v['expanding']['checks']['all']['gain'],3))
           for k,v in rec['experiments'].items()])
