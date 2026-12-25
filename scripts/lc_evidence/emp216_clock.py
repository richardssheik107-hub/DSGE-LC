"""Section 340. Independent same-session checks for two private 216 workbooks."""
import argparse
from datetime import datetime
from math import isfinite
from pathlib import Path
import re
from statistics import mean, median

from . import late_overlap as lo, emp_validation as ext
from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish, mapped,
                     months, private_directory, read, require, rows, write_json)

REG = ROOT/'references/lc_evidence_emp216_clock_20261225.json'
OUT = VERIFY/REG.name
PRIMARY = VERIFY/'lc_evidence_emp_market_20261225.json'
CLEAN = VERIFY/'lc_evidence_emp216_20261225.json'
PLAN = read(REG)
PIN = '53a1b06c7472105687becda2da2468b43d3e60ac5f29d8e247bd1df46d51e58a'
FILES = [REG, PRIMARY, CLEAN, ext.OUT, ext.REG, lo.REG, lo.FUTURES,
         Path(lo.__file__).resolve(), Path(ext.__file__).resolve(), Path(__file__).resolve()]
TABLES = ['same_date.csv', 'lc_calendar.csv', 'agreements.csv']
EPS = PLAN['threshold_cny_t']
LEVELS = PLAN['measures'][:2]


def protocol():
    require(digest(REG,True)==PIN and EPS==1.e-6, 'Comparison protocol')


def read216(src, run):
    from openpyxl import load_workbook
    from openpyxl.utils import column_index_from_string
    sources = {digest(p):p for p in src.glob('*.xlsx') if not p.name.startswith('~$')}
    sheets = []
    for spec in PLAN['files']:
        wb = load_workbook(sources[spec['sha256']], read_only=True, data_only=True)
        try:
            require(len(wb.sheetnames)==1 and wb.active.max_column==spec['width'], 'Source shape')
            table = list(wb.active.values)
        finally:
            wb.close()
        require(len(table)==5311, 'Worksheet size')
        fields = [column_index_from_string(k)-1 for k in spec['columns']]
        for j,i in enumerate(fields):
            require([r[i] for r in table[:4]]==[PLAN['names'][j],'日','元/吨' if not j else '万元/吨',
                    PLAN['labels'][j]], 'Battery grade, source and units')
        sheets.append(table[:5309])
    a,b = sheets
    require(all(u==v[:11]+v[12:] for u,v in zip(a,b,strict=True)), 'Common rows of both exports')
    selected, values = {}, {}
    for n,r in enumerate(b[4:],5):
        require(isinstance(r[0],datetime), 'Dated records only')
        d = r[0].date().isoformat()
        require(d not in values,'Unique workbook date')
        row = {}
        for field,col,i,scale in zip(PLAN['measures'],PLAN['files'][1]['columns'],fields,
                                      PLAN['cny_t_multiplier'],strict=True):
            v = r[i]
            row[field] = None
            if v is not None:
                require(isinstance(v,(int,float)) and isfinite(v) and v>0,'Observed price')
                row[field] = v*scale
                selected[d,col] = (n,v,v*scale)
        mid,l,h = [row[k] for k in PLAN['measures'][1:]]
        require((mid is None and l is None and h is None) or
                (None not in (mid,l,h) and l<=mid<=h), 'Antaike band')
        values[d] = row
    require(list(values)==sorted(values), 'Date ordering')
    # Read the primary long table only after independently parsing both workbooks.
    seen = set()
    for r in rows(run/'216A/daily.csv', read(CLEAN)['local_sha256']['daily.csv']):
        if r['column'] not in PLAN['files'][1]['columns']:
            continue
        key = (r['day'],r['column'])
        n,raw,scaled = selected[key]
        require(key not in seen and n==int(r['excel_row']) and r['unit']=='元/吨','Independent crosswalk')
        close(float(r['raw']),raw)
        close(float(r['value']),scaled)
        seen.add(key)
    require(seen==set(selected),'No missing or imputed quotes')
    return values,len(seen)


def benchmark(book):
    from openpyxl import load_workbook
    spec = lo.PLAN['spot']
    require(digest(book)==spec['sha256'],'Signed Dongwu file')
    prices = {}
    wb = load_workbook(book, read_only=True, data_only=True)
    try:
        it = wb[spec['sheet']].iter_rows(min_row=3,max_col=6,values_only=True)
        require(next(it)[5]==spec['header'],'SMM battery-grade field')
        for d,*_,v in it:
            if isinstance(d,datetime) and v is not None:
                day = d.date().isoformat()
                require(day not in prices and isfinite(v) and v>0, 'Unique SMM quote')
                prices[day] = v*spec['scale']
    finally:
        wb.close()
    return prices


def inputs(base,run):
    def signed(folder,cert,name):
        return rows(run/folder/name,read(cert)['local_sha256'][name])
    recorded = signed('市场A',PRIMARY,'clocks.csv')
    main = signed('市场A',PRIMARY,'monthly.csv')
    require(main==[r for r in recorded if r['rank']=='10'] and
            [r['month'] for r in main]==months('2024-05','2026-06'), 'Original signed monthly rows')
    late = signed('后段核对C',ext.OUT,'calendar.csv')
    aux = signed('后段核对C',ext.OUT,'hc_check.csv')
    old = mapped(read(lo.FUTURES)['files'],'name')
    raw, old_days = {},set()
    for code in ext.OLD:
        name = 'sina_'+code.lower()+'.txt'
        path = base/'第一阶段_产业依据与方程检验/研究复核/补采_期货'/name
        require(digest(path)==old[name]['sha256'],'Primary LC raw file')
        raw[code] = ext.bars(path,code,old[name]['url'])
        old_days.update(raw[code])
    all_days = set(old_days)
    for code in [*ext.ADDED,'LC2701']:
        spec = read(ext.REG)['sources']['sina'+code[2:]]
        path = run/'后段核对来源A'/spec['file']
        require(digest(path)==spec['sha256'],'Extended LC raw file')
        raw[code] = ext.bars(path,code,spec['url'])
        if code!='LC2701':
            all_days.update(raw[code])
    require(old_days=={d for d in all_days if d<=max(old_days)},'Unchanged calendar prefix')
    return raw,sorted(all_days),mapped(recorded,'day'),mapped(late,'month'),mapped(aux,'month')


def sign(diff):
    return 1 if diff>EPS else -1 if diff < -EPS else 0


def compare(sample, field, futures=False):
    pairs = [r for r in sample if r['smm'] is not None and r[field] is not None]
    pct = [100*abs(r[field]-r['smm'])/r['smm'] for r in pairs]
    out = dict(n=len(sample),smm=sum(r['smm'] is not None for r in sample),
               available=sum(r[field] is not None for r in sample),paired=len(pairs),
               equal=sum(sign(r[field]-r['smm'])==0 for r in pairs),
               median_abs_pct=round(median(pct),6) if pct else None,
               mean_abs_pct=round(mean(pct),6) if pct else None,
               max_abs_pct=round(max(pct),6) if pct else None)
    for quote in ('close','settle'):
        products = ([sign(r[quote]-r['smm'])*sign(r[quote]-r[field]) for r in pairs]
                    if futures else [])
        out[quote+'_reversed'] = products.count(-1) if futures else None
        out[quote+'_ties'] = products.count(0) if futures else None
    return out


def records(base,run,prices,values):
    raw,days,chosen,late,hc = inputs(base,run)
    empty = dict.fromkeys(PLAN['measures'])
    daily = [dict(day=d,smm=prices.get(d),**values.get(d,empty))
             for d in sorted(set(prices)|set(values)) if min(prices)<=d<=max(values)]
    index = mapped(daily,'day')
    seen,calendar = set(),[]
    for t,next_t in zip(months('2023-07','2026-11'),months('2023-08','2026-12'),strict=True):
        contract = 'LC'+next_t[2:].replace('-','')
        for rank,d in enumerate((k for k in days if k[:7]==t),1):
            close_price,settle,in_range,invalid = None,None,None,False
            if contract in raw and d in raw[contract]:
                bar = raw[contract][d]
                if float(bar['s']) <= 0:
                    # Preserve the day and signed raw bar. Never use it as a futures comparison.
                    require(d not in chosen and d<=max(prices) and rank!=10,
                            'Nonpositive settlement on a selected day')
                    invalid = True
                else:
                    close_price,settle,in_range = lo.quote(bar)
            r = chosen.get(d)
            if r is not None:
                require(int(r['rank'])==rank and r['contract']==contract and d[:7]==r['month']
                        and close_price==float(r['close']) and settle==float(r['settle']) and
                        str(in_range)==r['settle_in_range'], 'Rebuild #321 signed session')
                close(float(r['spot']),prices[d])
                seen.add(d)
            alt = None
            if rank==10 and t in late:
                other = late[t]
                require(other['day']==d==hc[t]['day'] and other['contract']==contract and
                        close_price==float(other['close']) and settle==float(other['settle']),
                        'Rebuild #330 signed session')
                if t>='2026-07' and hc[t]['usable']=='True':
                    alt = float(hc[t]['level'])
                    front = lo.quote(raw[hc[t]['front']][d])[0]
                    require(front==float(hc[t]['front_close']) and
                            alt-front==float(hc[t]['quoted_basis']), 'Later note confirmation')
            calendar.append(dict(month=t,rank=rank,contract=contract,close=close_price,settle=settle,
                settlement_in_range=in_range,invalid_bar=invalid,original=r is not None,late_alternative=alt,
                **index.get(d,dict(day=d,smm=None,**empty))))
    require(seen==set(chosen),'Every registered rank')
    return daily,calendar


def build(base,book,src,run,out):
    protocol()
    private_directory(out)
    values,n = read216(src,run)
    smm = benchmark(book)
    daily,calendar = records(base,run,smm,values)
    signed = [r for r in calendar if r['original']]
    original_sessions = [r for r in calendar if r['day']<=max(smm)]
    peak = [r for r in signed if r['rank']==10]
    groups = [('daily',[r for r in daily if r['smm'] is not None],False),
              ('lc',original_sessions,False),
              ('lc_321_window',[r for r in original_sessions if r['month']>='2024-05'],False),
              ('registered',signed,True),('tenth',peak,True)]
    groups.extend((f'rank_{j}',[r for r in signed if r['rank']==j],True) for j in range(1,15))
    agreements = [dict(group=k,field=field,**compare(sample,field,quoted))
                  for k,sample,quoted in groups for field in LEVELS]
    profiles = {}
    for key in PLAN['measures']:
        covered = [d for d,v in values.items() if v[key] is not None]
        profiles[key] = dict(n=len(covered),first=min(covered),last=max(covered))
    after = [r for r in calendar if max(smm)<r['day'] and r['wind'] is not None]
    extra = [r for r in calendar if r['month']>='2026-07' and r['rank']==10]
    bands = [r for r in signed if r['antaike_average'] is not None]
    v = dict(sha256_lf=fingerprints(FILES),registered=PIN,verified_long_cells=n,
             coverage=profiles,source_range=[min(smm),max(smm)],
             smm_missing=[r['day'] for r in original_sessions if r['smm'] is None],
             price_checks=agreements,settlement_flags=sum(not r['settlement_in_range'] for r in signed),
             nonpositive_settlement_outside_selection=sum(r['invalid_bar'] for r in calendar),
             within_antaike=sum(r['antaike_min']-EPS<=r['smm']<=r['antaike_max']+EPS for r in bands),
             additional=dict(days=len(after),next_contract=sum(r['close'] is not None for r in after),
                     june=[r['rank'] for r in after if r['month']=='2026-06'],
                     july=[r['rank'] for r in after if r['month']=='2026-07'],
                     late_tenth_days=[r['day'] for r in extra],
                     late_signed_alternatives=sum(r['late_alternative'] is not None for r in extra),
                     late_tenth_pairs=sum(r['late_alternative'] is not None and r[k] is not None
                                          for r in extra for k in LEVELS)),
             replaced_primary=False,fit=False)
    return finish(out,v,dict(zip(TABLES,(daily,calendar,agreements),strict=True)))


def validate(v):
    protocol()
    check_hashes(v,FILES)
    require(v['registered']==PIN and v['verified_long_cells']==6139 and
            v['source_range']==['2019-12-27','2026-06-12'] and v['smm_missing']==['2024-09-30']
            and v['settlement_flags']==v['nonpositive_settlement_outside_selection']==1
            and not v['replaced_primary'] and not v['fit'], 'Coverage')
    require(v['coverage']['wind']==dict(n=2230,first='2017-04-05',last='2026-07-06') and
            all(v['coverage'][k]==dict(n=1303,first='2017-01-12',last='2026-04-13')
                for k in PLAN['measures'][1:]), 'Candidate windows')
    panel = {(r['group'],r['field']):r for r in v['price_checks']}
    require(len(panel)==len(v['price_checks'])==38 and v['within_antaike']==84,
            'Rank/source and band check counts')
    for name,expected in [('daily',(1591,1562,0,555,53)),('lc',(700,699,0,215,9)),
                          ('lc_321_window',(512,511,0,142,8)),
                          ('registered',(348,348,0,99,6)),('tenth',(26,26,0,9,2))]:
        a,b = [panel[name,k] for k in LEVELS]
        require((a['n'],a['paired'],a['equal'],b['paired'],b['equal'])==expected, 'Quote overlap '+name)
    for k in LEVELS:
        require({**panel['tenth',k],'group':'rank_10'}==panel['rank_10',k], 'Tenth session')
        for field in ('n','paired','equal','close_reversed','settle_reversed','close_ties','settle_ties'):
            require(sum(panel['rank_'+str(j),k][field] for j in range(1,15)) ==
                    panel['registered',k][field], 'Registered totals')
    a = v['additional']
    require(a['days']==a['next_contract']==15 and a['june']==list(range(11,22))
            and a['july']==[1,2,3,4] and a['late_tenth_days']==read(ext.OUT)['rank_days']
            and a['late_signed_alternatives']==5 and a['late_tenth_pairs']==0, 'No extension')
    require(set(v['local_sha256'])==set(TABLES) and
            all(re.fullmatch('[a-f0-9]{64}',h) for h in v['local_sha256'].values()),'Private data hashes')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','book','src','run','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    result = validate(build(args.base,args.book,args.src,args.run,args.out))
    if args.publish:
        write_json(OUT,result)
    print('Verified cells:',result['verified_long_cells'],'new tenth-rank matches:',
          result['additional']['late_tenth_pairs'])
