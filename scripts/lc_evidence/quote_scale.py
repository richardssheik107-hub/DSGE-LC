"""Price growth left unaccounted for by the checked nonlinear LC paths.

Only the spot price growth is restricted. The other series can be correlated
with structural shocks. They are comparisons, not external instruments.
No structural parameter fitting or redistribution of contract-day values.
"""
import argparse
from pathlib import Path

import numpy as np

from . import line_aligned as la, market_band as band, rates, settle_test as st
from .record import (ROOT, VERIFY, check_hashes, close, digest, doc, fingerprints, finish,
                     mapped, measurement, months, private_directory, read, require, rows,
                     write_json)

OUT = VERIFY/'lc_evidence_quote_scale_20261222.json'
FILES = list(dict.fromkeys([*band.FILES,band.OUT,*st.FILES,st.REF,rates.NBS,rates.CHAIN,
                            Path(rates.__file__).resolve(),ROOT/'scripts/verify_core_workbooks.py',
                            Path(__file__).with_name('quote_scale_check.py').resolve(),Path(__file__).resolve()]))
MARKET = ['industrial','hydroxide','sc6','mica','usd_now','usd_previous','usd_quarter']
ACTIVITY = ['lfp_before','lfp','lfp_after','ncm','gwh','production','routes']
LAGGED = ['prev_sc6','prev_mica']
PLAN = dict(quote=['real','nominal'],calendar=['mean','last'],
            core=['2023-01','2025-04'],paired=['2023-11','2025-04'],
            windows={'core':MARKET+ACTIVITY,'paired':['industrial','sc6','mica','lfp','future']},
            controls=['intercept','ore','prior_ore'],grade=['battery','means','days'],
            activity={'routes':'SC, mica, brine as printed','production':'workbook total incl. recycling',
                      'lfp_before':'preceding month','lfp_after':'following month'},
            skip=['2024-01','2024-09','2024-10'],tolerance=1.e-9,
            note='Retrospective. Independent choices at each monthly spot growth in the union '
                 'hull of two frozen policies. No bound applied to other prices or quantities. '
                 'Common matched closing prices, same delivery contract over two adjacent months. '
                 'Each pair ends one month before delivery. Omitted growth keeps original endpoints. '
                 'Mean grade range is between the two selected quotes (last if last convention). '
                 'Seasonality, common disturbances and endogenous pricing not separately identified.')


def policy_band():
    prior = band.validate(read(band.OUT))
    limits = []
    for name in ('O114','R116'):
        model = prior['models'][name]
        require(not model['ledger']['failed'] and not model['ledger']['stopped'],'Archived failures')
        lo,hi = [],[]
        for r in model['quotes']:
            s = r['expanded']
            require(s['n']==64200,'Archived path count')
            lo.append(s['minimum'][0])
            hi.append(s['maximum'][0])
        require(len(set(lo))==len(set(hi))==1 and lo[0]<0<hi[0],'Price support')
        limits.append((lo[0],hi[0]))
    return [min(a for a,b in limits),max(b for a,b in limits)]


def check_book(book,dates):
    from openpyxl import load_workbook
    from scripts.verify_core_workbooks import observation_date
    require(digest(book)==read(st.BOOK)['sources']['smm']['sha256'],'Workbook digest')
    fields = {2:('P','99.5%电池级'),3:('industrial','99.2%工业零级'),4:('hydroxide','56.5%'),
              5:('sc6_usd','6%,CIF中国,美元/吨'),18:('mica_cny','Li2O:2.0%-2.5%')}
    workbook = load_workbook(book,read_only=True,data_only=False)
    checked = set()
    try:
        tab = workbook['SMM钴锂新能源价格']
        stream = tab.iter_rows(min_row=3,max_col=19,values_only=True)
        header = next(stream)
        require(all(text in header[i] for i,(key,text) in fields.items()),'Quote grade')
        for line in stream:
            d = observation_date(line[1])
            if d is None:
                continue
            key = d.isoformat()[:10]
            if key<min(dates) or key>max(dates) or line[2] is None:
                continue
            require(key in dates and key not in checked,'Daily dates')
            checked.add(key)
            for i,(field,_) in fields.items():
                val = float(dates[key][field])
                require(val>0,'Unpriced quote')
                close(val,float(line[i]),1.e-7)
    finally:
        workbook.close()
    require(set(dates)==checked,'Unmatched daily quotes')


def inputs(base,book):
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    daily = mapped(measurement(home,'daily_local.csv','计算结果'),'date')
    dates = {d:r for d,r in daily.items() if '2022-10'<=d[:7]<='2025-05' and r['P']}
    check_book(book,dates)
    filename = '月度背景.csv'
    panel = mapped(rows(home/'第一阶段交付_20261217'/filename,read(st.PHASE)['local_sha256'][filename]),'month')
    cpi = rates.cpi()
    keys = months('2022-10','2025-05')
    groups = {k:[d for d in sorted(dates) if d[:7]==k] for k in keys}
    for k,days in groups.items():
        require(days and len(days)==int(panel[k]['quote_days']),'Coverage')
        close(float(panel[k]['monthly_spot']),np.mean([float(dates[d]['P']) for d in days]),1.e-6)
        for d in days:
            r = dates[d]
            require(r['month']==k and float(r['cny_per_usd'])>0,'Currency')
            close(float(r['sc6_cny']),float(r['sc6_usd'])*float(r['cny_per_usd']),1.e-7)
    folder = home/'补采_期货'
    meta = read(doc('gfex_extra'))
    require(digest(st.FUT,True)==meta['sha256_lf'][st.FUT.name],'Series register')
    bars = st.ca.keymap(rows(folder/'数据表/market.csv',meta['local_sha256']['market.csv']),
                         'contract','trade_date')
    st.original_bars(folder,bars)
    paths = {}
    flagged = []
    seen = set()
    sessions = {d for c,d in bars}
    match = months(*PLAN['paired'])
    for j,m in enumerate(match[1:],1):
        next_month = keys[keys.index(m)+1]
        code = 'LC'+next_month[2:4]+next_month[5:7]
        windows = []
        for k in [match[j-1],m]:
            require(groups[k]==sorted(d for d in sessions if d[:7]==k),'Contract calendar')
            seq = []
            for d in groups[k]:
                item = bars[code,d]
                close_price = float(item['close_price'])
                require((code,d) not in seen and float(item['volume'])>0 and
                        0<float(item['low_price'])<=close_price<=float(item['high_price'])
                        and item['expiry_rule_proxy'][:7]==next_month,'Quote quality')
                seen.add((code,d))
                if item['settlement_flag']!='in_range':
                    flagged.append(m)
                seq.append(close_price)
            windows.append(np.array(seq))
        paths[m] = (code,windows)
    require(len(bars)==6119 and len(seen)==683 and flagged==PLAN['skip'],'Settlement diagnostics')
    archive = la.inputs(base,base/'排产时点_20261220/产能口径/正式核验')
    routes = archive[0]
    price = np.diff(np.log([float(panel[r['month']]['monthly_spot'])/float(cpi[r['month']][0]) for r in routes]))
    require(np.allclose(price,archive[4],rtol=0.,atol=1.e-10),'Reference price growth')
    require([r['month'] for r in routes]==months(*PLAN['core']),'Three-route months')
    for r in routes:
        p = panel[r['month']]
        close(float(r['all_book_t']),float(p['book_t']))
        p['three'] = sum(float(r[la.o.cap.ROUTES[k][0]]) for k in ['sc','mica','salt'])
    return dates,panel,cpi,groups,paths


def market(source,window,quote,rule):
    dates,panel,cpi,groups,paths = source
    keys = months(*PLAN[window])
    all_dates = list(groups)
    def daily(k,v):
        return np.array([float(dates[d][v]) for d in groups[k]])
    def mean(a):
        return float(np.mean(a)) if rule=='mean' else float(a[-1])
    def deflator(k):
        return float(cpi[k][0]) if quote=='real' else 1.
    def level(k):
        pos = all_dates.index(k)
        prev = all_dates[pos-1]
        quarter = pos-pos%3
        require(all_dates[0]=='2022-10' and quarter>=3,'Prior quarter window')
        usd = np.hstack([daily(z,'sc6_usd') for z in all_dates[quarter-3:quarter]])
        rate = daily(k,'cny_per_usd').mean()
        prices = dict(battery=mean(daily(k,'P')),industrial=mean(daily(k,'industrial')),
                      hydroxide=mean(daily(k,'hydroxide')),sc6=mean(daily(k,'sc6_cny')),
                      mica=mean(daily(k,'mica_cny')),usd_now=rate*daily(k,'sc6_usd').mean(),
                      usd_previous=rate*daily(prev,'sc6_usd').mean(),usd_quarter=rate*usd.mean())
        all_prices = np.r_[daily(k,'P'),daily(k,'industrial')]
        prices.update(low=float(all_prices.min()),high=float(all_prices.max()))
        levels = {tag:float(v)/deflator(k) for tag,v in prices.items()}
        levels.update(lfp_before=float(panel[prev]['lfp_t']),lfp=float(panel[k]['lfp_t']),
                      lfp_after=float(panel[all_dates[pos+1]]['lfp_t']),
                      ncm=float(panel[k]['ncm_t']),gwh=float(panel[k]['installed_gwh']),
                      production=float(panel[k]['book_t']),routes=panel[k]['three'])
        require(min(levels.values())>0 and np.isfinite(list(levels.values())).all(),'Market levels')
        return levels
    z = [level(k) for k in keys]
    x = {tag:np.log([row[tag] for row in z]) for tag in z[0]}
    b,i = x['battery'],x['industrial']
    levels = [(b,b),(np.minimum(b,i),np.maximum(b,i)),(x['low'],x['high'])]
    y = {tag:np.diff(x[tag]) for tag in PLAN['windows'][window] if tag!='future'}
    previous = [all_dates[all_dates.index(keys[0])-1],*keys[:-1]]
    for lag,name in zip(LAGGED,['sc6_cny','mica_cny'],strict=True):
        y[lag] = np.diff(np.log([mean(daily(k,name))/deflator(k) for k in previous]))
        require(np.allclose(y[lag][1:],y[lag[5:]][:-1],rtol=0.,atol=1.e-12),'Prior month')
    if window=='paired':
        def pair(k,t):
            _,(first,last) = paths[t]
            return np.log(mean(last)/deflator(t))-np.log(mean(first)/deflator(k))
        y['future'] = np.array([pair(a,t) for a,t in zip(keys,keys[1:])])
    return keys,levels,y


def projection(y,controls,mask):
    """Residualize on included changes only. Zero rows preserve original month distances."""
    a = np.asarray(y)
    require(a.ndim==1 and np.isfinite(a).all() and a.shape==mask.shape and mask.dtype==bool
            and mask.sum()>len(controls)+1,'Growth window')
    C = np.column_stack([np.ones(len(a)),*controls])[mask]
    require(np.isfinite(C).all() and np.linalg.matrix_rank(C)==C.shape[1],'Controls')
    beta = np.linalg.lstsq(C,a[mask],rcond=None)[0]
    v = np.zeros_like(a,dtype=float)
    v[mask] = a[mask]-C@beta
    require(np.linalg.norm(v)>1.e-11 and np.abs(C.T@v[mask]).max()<1.e-10,'No residual variation')
    return v


def intervals(v,levels,limits):
    """Bounds on co-movement with an observation gap and required band expansion.

    Work with sums, not averages. No variance or covariance denominator is needed.
    The optimizer over log levels uses one value per month shared by both changes.
    """
    require(len(v)>1 and abs(sum(v))<1.e-9 and np.isfinite(v).all() and
            np.isfinite(limits).all() and limits[0]<limits[1],'Residual or support')
    # D'v for the first-difference matrix D
    a = np.r_[-v[0],v[:-1]-v[1:],v[-1]]
    capacity = (limits[1]-limits[0])*np.sum(abs(v))/2.
    require(capacity>0,'Constant comparator')
    out = []
    old = None
    for low,high in levels:
        require(low.shape==high.shape==a.shape and np.isfinite([low,high]).all() and
                np.all(low<=high),'Price levels')
        if old is not None:
            require(np.all(low<=old[0]) and np.all(high>=old[1]),'Non-nested price sets')
        l = np.where(a<0,high,low)
        h = np.where(a<0,low,high)
        left,right = float(a@l),float(a@h)
        close(left,float(np.diff(l)@v),1.e-11)
        close(right,float(np.diff(h)@v),1.e-11)
        distance = max(0.,left,-right)
        out.append(dict(scale=float(distance/capacity),left=left,right=right))
        old = (low,high)
    return out,float(capacity)


def comparison(levels,series,key,limits,controls,keep=None):
    x = np.diff(levels[0][0])
    y = series[key]
    require(np.array_equal(levels[0][0],levels[0][1]) and y.shape==x.shape,'Matched changes')
    if keep is None:
        keep = np.ones(len(x),dtype=bool)
    require(keep.shape==x.shape and keep.dtype==bool,'Omitted growth mask')
    n = int(keep.sum())
    rows = []
    for j in [-1,*np.flatnonzero(keep)]:
        mask = keep & (np.arange(len(x))!=j)
        v = projection(y,controls,mask)
        bands,cap = intervals(v,levels,limits)
        r = projection(x,controls,mask)
        den = float(np.linalg.norm(r)*np.linalg.norm(v))
        close(float(r@v),bands[0]['left'],1.e-11)
        rows.append(dict(corr=float(r@v)/den,cap=cap,rss=float(r@r),
                         norm=float(np.linalg.norm(v)),bands=bands))
    m = rows[0]
    level = m['bands'][0]['scale']
    # RMS of centered bounded model growth <= half range. Orthogonal
    # projection on the complement of any extra controls is nonexpansive.
    err_norm = np.sqrt(m['rss'])+np.sqrt(n)*(limits[1]-limits[0])/2.
    lower = max(0.,abs(m['bands'][0]['left'])-m['cap'])/(m['norm']*err_norm)
    x,y = x[keep],y[keep]
    observed = dict(n=n,corr=m['corr'],same=int(np.sum(x*y>0)),
                    observed_sd=float(np.std(x,ddof=1)),other_sd=float(np.std(y,ddof=1)),
                    simultaneous=int(np.sum(((x>limits[1])&(y>limits[1]))|
                                             ((x<limits[0])&(y<limits[0])))),
                    share=max(0.,1.-1./level) if level>0 else 0.,alignment=float(lower),
                    scale=[z['scale'] for z in m['bands']],
                    drop=[min(t['bands'][i]['scale'] for t in rows[1:])
                          for i in range(len(levels))],
                    signs=[int(sum(t['bands'][i]['scale']>1. and t['corr']*m['corr']>0 for t in rows[1:]))
                           for i in range(len(levels))])
    return observed,rows


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['limits']==policy_band() and
            v['counts']==dict(raw_quotes=641,contracts=17,contract_days=683,
                              flagged_contract_days=3,market_rows=6119),'Protocol')
    require(list(v['results'])==list(PLAN['windows']),'Markets')
    for window,group in v['results'].items():
        expected = len(months(*PLAN[window]))-1
        require(list(group)==PLAN['quote'],'Price units')
        for rates_group in group.values():
            require(list(rates_group)==PLAN['calendar'],'Quote clock')
            for members in rates_group.values():
                require(list(members)==PLAN['controls'],'Adjustment')
                for lens,data in members.items():
                    labels = [k for k in PLAN['windows'][window] if lens=='intercept' or k not in MARKET]
                    require(list(data)==labels,'Comparator labels')
                    for key,r in data.items():
                        check(r,expected)
                        if key=='future':
                            check(r['unflagged'],expected-len(PLAN['skip']))
    return v


def check(row,n):
    require(np.isfinite([value for key,value in row.items() if key not in ('unflagged','scale','drop','signs')]).all(),'Summary finite')
    require(row['n']==n and 0<=row['simultaneous']<=row['same']<=n and
            0<=row['alignment']<=abs(row['corr'])+1.e-10<=1.+2.e-10 and
            min(row['observed_sd'],row['other_sd'])>0,'Summary')
    require(len(row['scale'])==len(row['drop'])==len(row['signs'])==len(PLAN['grade']),'Nesting')
    for k in ('scale','drop','signs'):
        a,b,c = row[k]
        require(np.isfinite([a,b,c]).all() and min(a,b,c)>=0 and c<=b+1.e-8 and b<=a+1.e-8,'Bounds')
    require(max(row['signs'])<=n and all(type(x) is int for x in row['signs']),'Sensitivity counts')
    ref = row['scale'][0]
    close(row['share'],max(0.,1.-1./ref) if ref>0 else 0.)
    for value,count in zip(row['drop'],row['signs'],strict=True):
        require(count<n or value>1.,'Omission pass count')


def run(base,book,out):
    private_directory(out)
    source = inputs(base,book)
    limits = policy_band()
    result = dict(sha256_lf=fingerprints(FILES),plan=PLAN,limits=limits,
                  counts=dict(raw_quotes=len(source[0]),contracts=len(source[4]),
                              contract_days=sum(len(a)+len(b) for _,(a,b) in source[4].values()),
                              flagged_contract_days=len(PLAN['skip']),market_rows=6119),results={})
    cases,private = [],[]
    for window in PLAN['windows']:
        group = result['results'][window] = {}
        for quote in PLAN['quote']:
            group[quote] = {}
            for rule in PLAN['calendar']:
                views = group[quote][rule] = {}
                dates,levels,series = market(source,window,quote,rule)
                for i,dt in enumerate(dates):
                    cases.append(dict(window=window,quote=quote,rule=rule,month=dt,
                                      contract=source[4][dt][0] if window=='paired' and i else '',
                                      **{k+'_'+side:levels[j][h][i] for j,k in enumerate(PLAN['grade'])
                                         for h,side in enumerate(['low','high'])},
                                      **{k:series[k][i-1] if i and k in series else ''
                                         for k in [*MARKET,*ACTIVITY,*LAGGED,'future']}))
                for lens in PLAN['controls']:
                    controls = [] if lens=='intercept' else [series['sc6'],series['mica']]
                    view = views[lens] = {}
                    if lens=='prior_ore':
                        controls = [series[tag] for tag in LAGGED]
                    for field in PLAN['windows'][window]:
                        if controls and field in MARKET:
                            continue
                        summary,scores = comparison(levels,series,field,limits,controls)
                        groups = [('all',scores,dates[1:])]
                        if field=='future':
                            mask = np.array([k not in PLAN['skip'] for k in dates[1:]])
                            y = series[field]
                            # Preserve actual months around each gap. Difference first, mask second.
                            vv = projection(y,controls,mask)
                            values,cap = intervals(vv,levels,limits)
                            clean,more = comparison(levels,series,field,limits,controls,mask)
                            close(clean['scale'][0],values[0]['scale'])
                            summary['unflagged'] = clean
                            groups.append(('unflagged',more,[k for k in dates[1:] if k not in PLAN['skip']]))
                        view[field] = summary
                        for sample,grid,dates_kept in groups:
                            for omitted,row in zip(['all',*dates_kept],grid,strict=True):
                                data = {k+'_'+tag:z[tag] for k,z in zip(PLAN['grade'],row['bands'],strict=True)
                                        for tag in ['scale','left','right']}
                                private.append(dict(window=window,quote=quote,rule=rule,controls=lens,
                                                    comparator=field,sample=sample,omitted=omitted,
                                                    corr=row['corr'],cap=row['cap'],**data))
    return finish(out,validate(result),{'inputs.csv':cases,'moments.csv':private})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','book','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    final = run(args.base,args.book,args.out)
    if args.publish:
        write_json(OUT,final)
