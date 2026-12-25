"""Use the identical trading clock across delivery months. No stitching or interpolation."""
from pathlib import Path
from math import isfinite

from . import emp_steel_timing_source as src, emp216_clock as wind
from .record import ROOT,VERIFY,check_hashes,read,require,rows,mapped,months

REG = ROOT/'references/lc_evidence_live_curve_20261225.json'
OUT = VERIFY/REG.name
PLAN = read(REG)
FILES = list(dict.fromkeys([REG,*src.FILES,*wind.FILES,wind.OUT,Path(__file__).resolve()]))
MONTH = months(PLAN['primary']['from'],'2026-11')
RANKS = PLAN['checks']['ranks']
LEGS = PLAN['checks']['legs']
SPOT = PLAN['checks']['spot']


def name(t,h):
    return 'LC'+src.shift(t,h)[2:].replace('-','')


def quote(data,day,code):
    item = data[code].get(day)
    if item is None:
        return dict(code=code,close='',settle='',vol='',interest='',in_range='')
    o,h,l,c,v,p,s = (float(item[k]) for k in 'ohlcvps')
    # Some final delivery-month bars have zero outstanding interest. Retain the bar
    # and mark the subset rather than silently treating this as an active contract.
    require(all(isfinite(t) and t.is_integer() for t in (o,h,l,c,v,p,s))
            and v>=0 and p>=0 and s>0 and 0<l<=min(o,c)<=max(o,c)<=h,'Daily LC prices')
    if p*v>0:
        require(src.ev.lo.quote(item)==(c,s,l<=s<=h),'Quote crosscheck')
    return dict(code=code,close=int(c),settle=int(s),vol=int(v),interest=int(p),in_range=int(l<=s<=h))


def load(run):
    check_hashes(read(wind.OUT),wind.FILES)
    dates,_,bars,count = src.market(run)
    old = rows(run/'市场A/clocks.csv',read(wind.PRIMARY)['local_sha256']['clocks.csv'])
    wr = mapped(rows(run/'216时点C/same_date.csv',read(wind.OUT)['local_sha256']['same_date.csv']),'day')
    master = {(r['month'],int(r['rank'])):r for r in old}
    require(len(master)==len(old)==348,'Market day identity')
    result = []
    for i,t in enumerate(MONTH):
        days = [d for d in dates if d[:7]==t]
        require(len(days)>=10,'Observed month')
        for rank in RANKS:
            day = days[rank-1]
            data = dict(month=t,rank=rank,day=day)
            for h in range(5):
                code = name(t,h)
                values = quote(bars,day,code) if h in (1,2) or i<26 else dict(
                    code='',close='',settle='',vol='',interest='',in_range='')
                data.update({k+str(h):v for k,v in values.items()})
            data.update(dict.fromkeys(('spot','wind','q','mysteel','cpi'),''))
            if i<26:
                current = master[t,rank]
                require(current['day']==day and current['contract']==data['code1'] and
                        all(float(current[k])==data[k+'1'] for k in LEGS),'Match original quote')
                item = wr[day]
                require(float(item['smm'])==float(current['spot']),'Same spot on the trading day')
                data.update({k:float(current[k]) for k in ('spot','q','mysteel','cpi')})
                data['wind'] = float(item['wind'])
                require(min(data[k] for k in ('spot','q','mysteel','cpi','wind'))>0,'Positive panel')
                require(all(data['close'+str(j)] for j in (3,4)),'Complete outer contracts')
            require(data['close1'] and data['close2'],'Two observed maturities')
            result.append(data)
    require(len(result)==310,'Target coverage')
    return result,count
