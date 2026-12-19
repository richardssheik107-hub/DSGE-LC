"""Cross domestic LC grades and dated volume measures before interpreting signs."""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import early_output_provenance as pv,grade_match_bounds as math
from . import price_clock as pc,price_window as pw
from .record import (HERE,VERIFY,require,close,read,digest,measurement,months,rows,
                     check_hashes,fingerprints,private_directory,finish)

SCOPE=HERE/'grade_match_scope.json'
PLAN=read(SCOPE)
OUT=VERIFY/'lc_evidence_grade_match_20261220.json'
FILES=list(dict.fromkeys([*pv.FILES,*pc.FILES,pc.OUT,*pw.FILES,pw.OUT,
         Path(math.__file__).resolve(),SCOPE,Path(__file__).resolve()]))
SECTORS=('battery','industrial')
PRICES=('mean','first','last','first5','last5')
TOL=PLAN['tolerance']


def quotes(book):
    from openpyxl import load_workbook
    require(digest(book)==pv.core.EXPECTED_HASHES['smm'],'Source workbook')
    f=load_workbook(book,data_only=False,read_only=True)
    data={}
    try:
        s=f[pv.core.PRICE_SHEET]
        it=s.iter_rows(min_row=3,max_col=4,values_only=True)
        names=next(it)[2:]
        require(all(key in col for key,col in zip(('99.5%电池级','99.2%工业零级'),names,strict=True))
                and all('国产' in name and '元/吨' in name for name in names),'Grade or quote unit')
        for _,t,b,i in it:
            day=pv.core.observation_date(t)
            if day and day.strftime('%Y-%m') in pv.MAIN:
                stamp=day.strftime('%Y-%m-%d')
                require(stamp not in data and all(pv.core.number(v) and v>0 for v in (b,i)),
                        'Quote date')
                data[stamp]=(float(b),float(i))
    finally:
        f.close()
    return data


def inputs(base,book):
    home=base/'第一阶段_产业依据与方程检验/研究复核'
    cal=home/'第一阶段交付_20261217'
    expected=read(pc.po.sp.sc.em.PRIOR)['local_sha256']
    releases=rows(cal/'产量版本.csv',expected['产量版本.csv'])
    history=rows(cal/'月度背景.csv',expected['月度背景.csv'])
    daily=measurement(home,'daily_local.csv','计算结果')
    require([row['month'] for row in history]==pv.MAIN and
            [row['month'] for row in releases]==pv.MAIN[34:],'Calendars')
    current=pv.original(book,base)
    output=np.array([current[key][[1,0,5]] for key in pv.MAIN])
    require(np.min(output)>0 and np.array_equal(output[:,-1],[float(z['book_t'])for z in history])
            and np.array_equal(output[34:,-1],[float(z['book_t'])for z in releases]),'Volumes')
    require([z['month']for z in releases if z['first_t']]==months(*PLAN['windows']['first_levels']),
            'Headline quantities')
    require([z['month']for z in releases if z['paired_report_t']]==months(*PLAN['windows']['routes']),
            'Matched volumes')
    spot=quotes(book)
    prior=pc.validate(read(pc.OUT))
    require(len(spot)==prior['nonempty'] and len(daily)==prior['n']
            and len({x['date']for x in daily})==len(daily),'Archive dates')
    for x in daily:
        day=x['date']
        require(bool(x['P'])==bool(x['industrial'])==(day in spot),'Two grades required')
        if day in spot:
            require(spot[day]==(float(x['P']),float(x['industrial'])),'Price values')
    source=pw.rates.cpi()
    groups=[]
    detail=[]
    for j,x in enumerate(history):
        k=x['month']
        y=np.stack([v for d,v in sorted(spot.items()) if d[:7]==k])
        n=len(y)
        require(n==int(x['quote_days']) and n>=5,'Common trading days')
        close(y[:,0].mean(),float(x['monthly_spot']),1.e-6)
        groups.append(y/source[k][0])
        B,I,T=output[j]
        detail.append(dict(month=k,n=n,deflator=source[k][0],price_B=y[:,0].mean(),price_I=y[:,1].mean(),
                    volume_B=B,volume_I=I,total=T,remainder=T-B-I))
    gaps=output[:,2]-output[:,0]-output[:,1]
    support=dict(slots=len(daily),matched=len(spot),months=len(groups),gaps=int(np.sum(gaps!=0)),
                 max_gap=float(max(abs(gaps))),first_levels=sum(bool(x['first_t'])for x in releases),
                 first_rates=sum(bool(x['first_mom_pct'])for x in releases),
                 wk_supplement=sum(bool(x['wk_t'])for x in releases),
                 early_or_same=sum(x['early_or_same_day']=='True' for x in releases),
                 later_dates=[min(x['later_report'] for x in releases),max(x['later_report']for x in releases)],
                 later_sources=len({x['later_key']for x in releases}))
    return groups,output,releases,support,detail


def decompose(log_prices,Y):
    p,i=np.diff(log_prices,axis=0).T
    b,h,t=np.diff(np.log(Y),axis=0).T
    common,spread=(p+i)/2,(p-i)/2
    change=np.diff(Y,axis=0)
    L=np.divide(change[:,2],t,out=Y[1:,2].copy(),where=t!=0)
    f,g=change[:,:2].T/L
    error=(change[:,2]-change[:,0]-change[:,1])/L
    require(min(L)>0 and max(abs(f+g+error-t))<1e-12,'Logarithmic mean')
    den=np.linalg.norm(math.center(p))*np.linalg.norm(math.center(t))
    parts=np.array([[math.terms(x,y)/den for y in [f,g,error]] for x in [common,spread]])
    total=math.terms(p,t)/den
    require(np.max(abs(parts.sum(axis=(0,1))-total))<1.e-11,'Joint add-up')
    relative=math.metrics(p-i,b-h)
    return dict(same=parts[:,:,0].tolist(),order=parts[:,:,1].tolist(),total=total.tolist(),
        relative=relative,sd_relative_price=float(np.std(p-i,ddof=1)),
        sd_relative_volume=float(np.std(b-h,ddof=1)))


def report_sets(z):
    """Use month actuals in dated route tables. Do not substitute any forecasts."""
    values=[float(z[k]) for k in ('book_t','case_t','later_t')]
    if z.get('wk_t'):
        stamp={'WK_2410':'2024-10','WK_2508':'2025-08'}[z['wk_key']]
        require(stamp>z['month'],'WK post-month print')
        values.append(float(z['wk_t']))
    if z['paired_report_t']:
        require(z['paired_report_date'][:7]>z['month'],'Route release date')
        values.append(float(z['paired_report_t']))
    reports=[entry.split(':')for entry in z['dated_tables'].split('|') if entry]
    selected=[float(amount) for key,stamp,amount in reports if stamp[:7]>z['month']]
    require(z['later_report'][:7]>z['month'] and float(z['later_t']) in selected,'Later source')
    values+=selected
    if z['first_t']:
        a,b=map(float,(z['first_t'],z['level_half_t']))
        values.extend([a-b,a+b])
    require(min(values)>0 and all(np.isfinite(values)),'Tonnage interval')
    return [min(values),max(values)]


def variants(dates,Y,versions):
    def col(field):
        return np.array([float(x[field]) for x in versions])
    def pair(y,h):
        return np.stack([y-h,y+h],axis=1)
    days=np.array([monthrange(int(t[:4]),int(t[5:]))[1] for t in dates])
    B,I,T=Y.T
    cases={k:np.diff(np.log(x)) for k,x in zip(('battery','industrial','national','day'),
            [B,I,T,T/days],strict=True)}
    boxes={'national':(np.log(pair(T,0)),False)}
    if versions:
        require(dates==[x['month']for x in versions],'Publication order')
        cases.update(first_rate=np.log1p(col('first_mom_pct')[1:]/100),
                     later=np.diff(np.log(col('later_t'))),case=np.diff(np.log(col('case_t'))))
        boxes.update(first_rate=(np.log1p(pair(col('first_mom_pct'),col('rate_half_pp'))[1:]/100),True),
                     releases=(np.log([report_sets(z)for z in versions]),False))
        if all(x['paired_report_t']for x in versions):
            cases['paired']=np.diff(np.log(col('paired_report_t')))
        if all(x['first_t']for x in versions):
            cases['first_levels']=np.diff(np.log(col('first_t')))
            boxes['first_levels']=(np.log(pair(col('first_t'),col('level_half_t'))),False)
    return cases,boxes


def compare(name,groups,Y,version):
    dates=months(*PLAN['windows'][name])
    ix=pv.MAIN.index(dates[0])
    sl=slice(ix,ix+len(dates))
    sample=groups[sl]
    flows=Y[sl]
    panel=version[ix-34:ix-34+len(dates)] if ix>=34 else []
    volumes,boxes=variants(dates,flows,panel)
    average=np.log(np.stack([g.mean(axis=0)for g in sample]))
    pbar=np.diff(average[:,0])
    split=decompose(average,flows)
    ranks=np.log(np.column_stack([cols for _,cols in pc.common(sample)]))
    timing=dict(mean=average,first=np.log([g[0]for g in sample]),last=np.log([g[-1]for g in sample]),
        first5=np.log([g[:5].mean(axis=0)for g in sample]),last5=np.log([g[-5:].mean(axis=0)for g in sample]))
    data=[]
    means={}
    for field,q in volumes.items():
        den=np.linalg.norm(math.center(pbar))*np.linalg.norm(math.center(q))
        for key,price in timing.items():
            for k,v in zip(SECTORS,np.diff(price,axis=0).T,strict=True):
                data.append(dict(window=name,volume=field,calendar=key,grade=k,**math.metrics(v,q)))
        stats={row['grade']:dict(corr=row['corr'],price_first=row['price_first'],
              quantity_first=row['quantity_first'])for row in data
              if row['volume']==field and row['calendar']=='mean'}
        mix=math.mixture(np.diff(average,axis=0),q)
        fixed=math.pooled(average,q,den)
        common=math.pooled(ranks,q,den)
        for k,j in enumerate(('same','order')):
            close(mix['min_'+j],fixed['log_min'][k])
            close(mix['max_'+j],fixed['log_max'][k])
        means[field]=dict(series=stats,log_mix=mix,monthly=fixed,calendar=common)
    close(split['total'][0],means['national']['series']['battery']['corr'])
    prices={'monthly':np.sort(average,axis=1),
            'all_dates':np.log([[g.min(),g.max()]for g in sample])}
    strict=[]
    proof=[]
    for tag,bounds in prices.items():
        for field,(quant,rate) in boxes.items():
            chosen='national' if field=='releases' else field
            den=np.linalg.norm(math.center(pbar))*np.linalg.norm(math.center(volumes[chosen]))
            paths=math.box(bounds,quant,rate)
            line=dict(window=name,prices=tag,quantities=field,normalization=chosen)
            for witness in paths:
                proof.append(dict(window=name,prices=tag,quantities=field,scale=den,
                    result=witness['value']/den,path_price=witness['prices'],path_q=witness['quantities'],
                    stat=witness['stat'],side=witness['side']))
                label=('same','order')[witness['stat']]+'_'+witness['side']
                line[label]=float(witness['value']/den)
            strict.append(line)
            if field=='national':
                ref=means[field]['monthly' if tag=='monthly' else 'calendar']
                for j,k in enumerate(('same','order')):
                    close(line[k+'_lower'],ref['vary_min'][j])
                    close(line[k+'_upper'],ref['vary_max'][j])
    return dict(n=len(dates)-1,split=split,metrics=means,stress=strict),data,proof


def run(base,book,out):
    signature=fingerprints(FILES)
    groups,outputs,archive,coverage,detail=inputs(base,book)
    windows={}
    all_fixed=[]
    all_paths=[]
    for name in PLAN['windows']:
        windows[name],f,g=compare(name,groups,outputs,archive)
        all_fixed.extend(f)
        all_paths.extend(g)
    record=dict(sha256_lf=signature,design=PLAN,book=pv.core.EXPECTED_HASHES['smm'],
        summary=dict(coverage=coverage,windows=windows))
    validate(record)
    return finish(private_directory(out),record,{'source.csv':detail,'fixed.csv':all_fixed,
                  'witnesses.csv':all_paths,'bounds.csv':[r for x in windows.values()for r in x['stress']]})


def validate(r):
    check_hashes(r,FILES)
    require(r['design']==PLAN and r['book']==pv.core.EXPECTED_HASHES['smm'],'Study design')
    z=r['summary']
    coverage=z['coverage']
    require([coverage[k] for k in ('months','slots','matched','gaps','max_gap','first_levels',
           'first_rates','wk_supplement','early_or_same')]==[69,1397,1396,4,1.,21,35,24,2],'Overlap')
    windows=z['windows']
    require(windows.keys()==PLAN['windows'].keys(),'Windows')
    for name,t in windows.items():
        require(t['n']==len(months(*PLAN['windows'][name]))-1,'Changes')
        split=t['split']
        series=t['metrics']['national']['series']['battery']
        for i,k in enumerate(('same','order')):
            close(float(np.sum(split[k])),split['total'][i],TOL)
        close(series['corr'],split['total'][0],TOL)
        close(series['price_first']-series['quantity_first'],split['total'][1],TOL)
        for v in t['metrics'].values():
            y=v['log_mix']
            for s in SECTORS:
                rho=v['series'][s]['corr']
                require(-1-TOL<=y['min_corr']<=rho+TOL and rho<=y['max_corr']+TOL<=1+2*TOL,'Mix')
            for key in ('monthly','calendar'):
                row=v[key]
                for j in range(2):
                    line=[row[k][j]for k in ('vary_min','arithmetic_lower','log_min',
                                            'log_max','arithmetic_upper','vary_max')]
                    require(np.min(np.diff(line))>=-TOL,'Nested timing ranges')
        require(len(t['stress'])==(2 if name=='early' else (8 if name in ('first_levels','front') else 6)),
                'Stress coverage')
        for k in t['stress']:
            ref=t['metrics'][k['normalization']]['monthly' if k['prices']=='monthly' else 'calendar']
            for j,l in enumerate(('same','order')):
                require(k[l+'_lower']<=ref['vary_min'][j]+TOL and
                        k[l+'_upper']>=ref['vary_max'][j]-TOL,'Variable quantity')
    prior=pw.validate(read(pw.OUT))['core']
    for label in ('early','late'):
        for k in ('national','day'):
            x=next(a for a in prior if a['period']==label and a['volume']==k)
            close(x['corr'],windows[label]['metrics'][k]['series']['battery']['corr'],TOL)
    for row in pc.validate(read(pc.OUT))['measures']:
        if row['weight']!='month':
            continue
        k={'national':'national','alternate':'case','first':'first_rate'}[row['mode']]
        close(row['corr'],windows['late']['metrics'][k]['series']['battery']['corr'],TOL)
    return z


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('base','book','out'):
        parser.add_argument('--'+k,type=Path)
    args=parser.parse_args()
    require(not any(vars(args).values()) or all(vars(args).values()),'Pass all three directories')
    report=run(**vars(args)) if args.base else read(OUT)
    s=validate(report)
    if args.base and OUT.exists():
        require(read(OUT)==report,'New results retained for review')
    print(s['coverage'],s['windows']['late']['metrics']['national']['log_mix'])
