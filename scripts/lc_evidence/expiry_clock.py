"""Common observation dates for realized spot growth, nearby premium and next spot."""
import argparse
from pathlib import Path

import numpy as np

from . import rates, settle_test as st
from .record import (VERIFY, check_hashes, close, doc, fingerprints, finish, mapped, measurement,
                     months, private_directory, read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_expiry_clock_20261222.json'
FILES = list(dict.fromkeys([*st.FILES,st.REF,rates.NBS,rates.CHAIN,
                            Path(rates.__file__).resolve(),Path(__file__).resolve()]))
PLAN = dict(sample={'chain':20,'extended':21},
            clock=['tenth','minus','plus','early','trailing','monthly_spot','monthly'],
            units=['real','nominal','realized_cpi'],change=['simple','log'],price=['close','settle'],
            pairs={'now':['growth','premium'],'next':['premium','forward'],'serial':['growth','forward']},
            issue_months=['2023-12','2025-08'],threshold=1.e-10,
            note='Retrospective. Chain omits first quote lacking lag among 22 verified dates. '
                 'Extended uses an additional preceding spot. Real uses current-month CPI for F and S. '
                 'Realized_cpi divides F by delivery CPI ex post. Shifted issue dates keep expiry fixed '
                 'except early (all dates one session earlier) and trailing (five sessions ending at each date). '
                 'Monthly calendars are after-the-fact comparison only, never expiry observations. '
                 'Monthly and trailing use all close days and only valid settlement days for mean F. '
                 'Monthly_spot holds F on day ten. No official settlement or release-time claim.')


def source(base,book):
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    quotes,counts = st.load(home,book)
    main = [z for z in quotes if z['quote']=='10th']
    require([z['month'] for z in main]==st.MONTHS and len(main)==21,'Delivery sequence')
    folder = home/'补采_期货'
    registered = read(doc('gfex_extra'))['local_sha256']['market.csv']
    bars = st.ca.keymap(rows(folder/'数据表/market.csv',registered),'contract','trade_date')
    days = sorted({d for k,d in bars})
    daily = mapped(measurement(home,'daily_local.csv','计算结果'),'date')
    spot = {d:float(daily[d]['P']) for d in days}
    months_used = months('2023-11','2025-09')
    cpi = rates.cpi()
    sessions = {m:[d for d in days if d[:7]==m] for m in months_used}
    require(min(len(a) for a in sessions.values())>=11,'Calendar coverage')
    chain = [main[0]['day'],*[z['end'] for z in main]]
    require(len(set(chain))==22 and chain==[sessions[m][9] for m in months_used[1:]],'Chain dates')
    invalid = []
    for j,z in enumerate(main):
        d,end = chain[j:j+2]
        require(z['day']==d and z['end']==end,'Adjacent quote and expiry')
        close(z['spot'],spot[d])
        close(z['expiry'],spot[end])
        if j:
            close(z['spot'],main[j-1]['expiry'])
        for day in sessions[d[:7]]:
            r = bars[z['contract'],day]
            require(r['expiry_rule_proxy']==end and day<end and float(r['volume'])>0 and
                    0<float(r['low_price'])<=float(r['close_price'])<=float(r['high_price']),'Close')
            if r['settlement_flag']!='in_range':
                invalid.append([z['contract'],day,r['settlement_flag']])
            else:
                require(float(r['low_price'])<=float(r['settlement_raw'])<=float(r['high_price']),'Settlement')
                close(float(r['settlement_raw']),float(r['settlement_price']))
    require(invalid==[['LC2410','2024-09-25','zero_missing'],['LC2509','2025-08-11','outside_range']],
            'Changed flags')
    counts.update(dates=len(chain),links=len(main)-1,
                  daily_quotes=sum(len(sessions[d[:7]]) for d in chain[:-1]),invalid=len(invalid))
    return main,spot,bars,sessions,cpi,counts


def windows(sessions,month,clock):
    daily = sessions[month]
    if clock in ('monthly','monthly_spot'):
        return daily
    if clock=='trailing':
        return daily[5:10]
    i = {'tenth':9,'minus':8,'plus':10,'early':8}[clock]
    return [daily[i]]


def levels(src,clock):
    main,spot,bars,sessions,cpi,_ = src
    out = []
    grid = list(sessions)
    for j,z in enumerate(main):
        before,now,after = grid[j:j+3]
        A,B = [windows(sessions,m,clock) for m in (before,now)]
        C = windows(sessions,after,'tenth' if clock in ('minus','plus') else clock)
        Q = [z['day']] if clock=='monthly_spot' else B
        require(A[-1]<B[0]<=B[-1]<C[0] and max(Q)<z['end'],'Timing order')
        if clock not in ('monthly','monthly_spot'):
            require(C[-1]<=z['end'],'Expired contract')
        def bar(d):
            return bars[z['contract'],d]
        def average(members):
            return float(np.mean([spot[d] for d in members]))
        valid = [d for d in Q if bar(d)['settlement_flag']=='in_range']
        require(valid and (valid==Q or clock in ('monthly','trailing')),'Incomplete settlement')
        r = dict(clock=clock,month=now,contract=z['contract'],end=z['end'],previous_dates='|'.join(A),
                 current_dates='|'.join(B),target_dates='|'.join(C),close_dates='|'.join(Q),settle_dates='|'.join(valid),
                 previous=average(A),current=average(B),target=average(C),
                 close=float(np.mean([float(bar(d)['close_price']) for d in Q])),
                 settle=float(np.mean([float(bar(d)['settlement_raw']) for d in valid])),
                 cpi_before=cpi[before][0],cpi_now=cpi[now][0],cpi_after=cpi[after][0])
        if clock=='tenth':
            for a,b in [('current','spot'),('target','expiry'),('close','close'),('settle','settle')]:
                close(r[a],z[b])
        if j:
            close(out[-1]['current'],r['previous'])
            if clock not in ('minus','plus'):
                close(out[-1]['target'],r['current'])
        out.append(r)
    return out


def panel(data,unit,kind,price):
    def col(name):
        return np.array([row[name] for row in data],dtype=float)
    prev,current,nxt,f = [col(k) for k in ['previous','current','target',price]]
    if unit!='nominal':
        prev /= col('cpi_before')
        current /= col('cpi_now')
        nxt /= col('cpi_after')
        f /= col('cpi_after' if unit=='realized_cpi' else 'cpi_now')
    require(np.isfinite([prev,current,nxt,f]).all() and np.min([prev,current,nxt,f])>0,'Price levels')
    def change(r):
        return np.log(r) if kind=='log' else r-1.
    return dict(growth=change(current/prev),premium=change(f/current),forward=change(nxt/current))


def stats(x,y):
    require(x.shape==y.shape and x.ndim==1 and len(x)>=4 and np.isfinite([x,y]).all(),'Pair')
    def metrics(mask):
        a,b = x[mask],y[mask]
        u,v = a-a.mean(),b-b.mean()
        sx,sy = np.linalg.norm(u),np.linalg.norm(v)
        require(min(sx,sy)>1.e-12,'Constant series')
        rho = float((u@v)/(sx*sy))
        scale = np.sqrt(len(a)-1.)
        return dict(n=len(a),corr=rho,ratio=float(sy/sx),sd_x=float(sx/scale),sd_y=float(sy/scale))
    full = metrics(np.ones(len(x),dtype=bool))
    omitted = [metrics(np.arange(len(x))!=j) for j in range(len(x))]
    full.update(omit_min=min(z['corr'] for z in omitted),omit_max=max(z['corr'] for z in omitted),
                ratio_min=min(z['ratio'] for z in omitted),ratio_max=max(z['ratio'] for z in omitted),
                negative=sum(z['corr']<0 for z in omitted))
    return full,omitted

def check(row,n):
    require(row['n']==n and np.isfinite(list(row.values())).all(),'Finite stats')
    require(0<=row['negative']<=n and min(row['sd_x'],row['sd_y'],row['ratio_min'])>0
            and row['ratio_min']<=row['ratio_max'],'Dispersion')
    require(-1.-1.e-12<=row['corr']<=1.+1.e-12 and
            -1.-1.e-12<=row['omit_min']<=row['omit_max']<=1.+1.e-12,'Correlation')
    require((row['negative']==n)==(row['omit_max']<0.) and
            (row['negative']==0)==(row['omit_min']>=0.),'Signed omissions')
    close(row['ratio'],row['sd_y']/row['sd_x'],PLAN['threshold'])



def decomposition(reference,current):
    """Four covariance terms normalized by the comparison dispersion."""
    b = reference['premium']
    y = reference['forward']
    m,n = current['premium'],current['forward']
    den = np.std(m,ddof=1)*np.std(n,ddof=1)
    require(den>0,'No monthly dispersion')
    def normalized(a,d):
        return float(np.cov(a,d)[0,1]/den)
    parts = dict(anchor=normalized(b,y),target=normalized(b,n-y),
                 basis=normalized(m-b,y),interaction=normalized(m-b,n-y))
    close(sum(parts.values()),normalized(m,n))
    return parts


def validate(v):
    check_hashes(v,FILES)
    counts = v['counts']
    require(v['plan']==PLAN and counts['links']==20 and counts['dates']==22
            and counts['expiry_dates']==21 and counts['invalid']==2 and counts['daily_quotes']==424
            and counts['spot_sessions']==535 and counts['contract_bars']==6119
            and not counts['official_history'],'Design')
    root = v['results']
    require(list(root)==list(PLAN['sample']),'Samples')
    for s,n in PLAN['sample'].items():
        require(list(root[s])==PLAN['clock'],'Dates')
        for grid in root[s].values():
            require(list(grid)==PLAN['units'],'Deflators')
            for name,methods in grid.items():
                require(list(methods)==PLAN['change'],'Growth units')
                for kind,quotes in methods.items():
                    require(list(quotes)==PLAN['price'],'Quotes')
                    for price,r in quotes.items():
                        require(list(r)==list(PLAN['pairs']),'Moments')
                        for row in r.values():
                            check(row,n)
                        require(r['serial']==quotes['close']['serial'],'Spot growth depends on F')
                        close(r['now']['sd_x'],r['serial']['sd_x'])
                        close(r['now']['sd_y'],r['next']['sd_x'])
                        close(r['next']['sd_y'],r['serial']['sd_y'])
                        if name=='real':
                            close(r['now']['sd_y'],grid['nominal'][kind][price]['now']['sd_y'])
                        if name=='realized_cpi':
                            require(r['serial']==grid['real'][kind][price]['serial'],'Spot normalization')
        parts = v['decomposition'][s]
        require(list(parts)==['monthly','monthly_spot'],'Calendar terms')
        for clock,quotes in parts.items():
            require(list(quotes)==PLAN['price'],'Calendar quotes')
            for price,z in quotes.items():
                require(list(z)==['anchor','target','basis','interaction'],'Calendar identity')
                denom = root[s][clock]['real']['log'][price]['next']
                ref = root[s]['tenth']['real']['log'][price]['next']
                close(z['anchor']*denom['sd_x']*denom['sd_y'],ref['corr']*ref['sd_x']*ref['sd_y'],1.e-12)
                close(sum(z.values()),denom['corr'],1.e-12)
    return v


def compute(src):
    levels_all,omissions = [],[]
    clocks = {}
    for key in PLAN['clock']:
        clocks[key] = levels(src,key)
        levels_all.extend(clocks[key])
    result = dict(sha256_lf=fingerprints(FILES),plan=PLAN,counts=src[-1],results={},decomposition={})
    for sample,n in PLAN['sample'].items():
        group = result['results'][sample] = {}
        pieces = result['decomposition'][sample] = {}
        for key in ['monthly','monthly_spot']:
            pieces[key] = {}
            for price in PLAN['price']:
                ref = panel(clocks['tenth'][-n:],'real','log',price)
                cur = panel(clocks[key][-n:],'real','log',price)
                pieces[key][price] = decomposition(ref,cur)
        for key,table in clocks.items():
            values = group[key] = {}
            data = table[-n:]
            require([r['month'] for r in data]==months(*PLAN['issue_months'])[-n:],'Issue months')
            for u in PLAN['units']:
                methods = values[u] = {}
                for kind in PLAN['change']:
                    quotes = methods[kind] = {}
                    for price in PLAN['price']:
                        labels = quotes[price] = {}
                        changes = panel(data,u,kind,price)
                        for tag,(x,y) in PLAN['pairs'].items():
                            labels[tag],drop = stats(changes[x],changes[y])
                            for row,obs in zip(data,drop,strict=True):
                                omissions.append(dict(sample=sample,clock=key,units=u,change=kind,price=price,
                                                      pair=tag,omitted=row['month'],**obs))
    return validate(result),{'levels.csv':levels_all,'omissions.csv':omissions}


def run(base,book,out):
    private_directory(out)
    result,tables = compute(source(base,book))
    return finish(out,result,tables)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('base','book','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    audit = run(args.base,args.book,args.out)
    if args.publish:
        write_json(OUT,audit)
