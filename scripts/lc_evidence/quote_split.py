"""Adjacent LC revaluation at a fixed delivery month versus the rolling spot spread."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np

from . import late_overlap as lo
from .record import (ROOT, VERIFY,check_hashes,close,digest,fingerprints,finish,
                     mapped,months,private_directory,read,require,rows,write_json)

REG = ROOT/'references/lc_evidence_quote_split_20261225.json'
PLAN = read(REG)
OUT = VERIFY/REG.name
FILES = list(dict.fromkeys([*lo.FILES,lo.OUT,REG,Path(__file__).resolve()]))
KEYS = ['old_basis','roll','same_return','minus_spot']
M = months(*PLAN['anchors'])


def inputs(base,book):
    from openpyxl import load_workbook
    spec = lo.PLAN['spot']
    require(digest(book)==spec['sha256'],'Signed spot workbook')
    wb = load_workbook(book,read_only=True,data_only=True)
    spot = {}
    try:
        records = wb[spec['sheet']].iter_rows(min_row=3,max_col=6,values_only=True)
        require(next(records)[5]==spec['header'],'Grade')
        for d,*_,v in records:
            if isinstance(d,datetime) and v is not None:
                day = d.date().isoformat()
                if M[0]<=day[:7] and day<=PLAN['last_spot']:
                    require(day not in spot and float(v)>0,'Positive unique spot date')
                    spot[day] = float(v)*spec['scale']
    finally:
        wb.close()
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    reg = mapped(read(lo.FUTURES)['files'],'name')
    _,days,_ = lo.sources(home)
    chain = mapped(rows(lo.CHAIN),'month')
    raw = mapped([r for r in rows(lo.NBS) if r['series']=='CPI' and r['measure']=='mom'],'month')
    value,cpi = 1.,{}
    for t in months('2020-01',M[-1]):
        if t!='2020-01':
            value *= 1+float(raw[t]['rate_pct'])/100
        close(float(chain[t]['cpi_chain_2020_01']),value,2.e-10)
        cpi[t] = value
    calendar = {m:[d for d in days if d[:7]==m] for m in M}
    data,contracts = {},{}
    for t in M:
        code = 'LC'+str(np.datetime64(t,'M')+1)[2:].replace('-','')
        contracts[t] = code
        name = 'sina_'+code.lower()+'.txt'
        path = home/'补采_期货'/name
        require(digest(path)==reg[name]['sha256'],'Sina contract source')
        packet = re.search(r'=\((\[.*\])\);',path.read_text(encoding='utf8'),re.S)
        for row in json.loads(packet.group(1)):
            if M[0]<=row['d'][:7]<=M[-1] and row['d']<=PLAN['last_spot']:
                require((code,row['d']) not in data,'Duplicate date')
                data[code,row['d']] = row
    return calendar,spot,cpi,contracts,data


def series(info,rank,quote,real):
    calendar,spot,cpi,contracts,data = info
    out = []
    for old,new in zip(M,M[1:]):
        absent = [f'No trading day {rank} in {m}' for m in (old,new) if len(calendar[m])<rank]
        if absent:
            out.append(dict(month=new,missing=absent))
            continue
        day,prev = calendar[new][rank-1],calendar[old][rank-1]
        contract = contracts[new]
        bars = [(contracts[old],prev),(contract,prev),(contract,day)]
        missing = [f'{k} on {d}' for k,d in bars if (k,d) not in data]
        missing += ['spot on '+d for d in (prev,day) if d not in spot]
        if missing:
            out.append(dict(month=new,missing=missing))
            continue
        values = [lo.quote(data[pair])[int(quote=='settlement')] for pair in bars]
        p0,p1 = spot[prev],spot[day]
        f0,bridge,f1 = values
        inflation = float(np.log(cpi[new]/cpi[old])) if real else 0.
        growth = float(np.log(p1/p0)-inflation)
        basis = np.log(f1/p1)
        out.append(dict(month=new,prev=prev,day=day,contract=contract,rank=rank,quote=quote,
                        real=real,spot=growth,basis=basis,old_basis=np.log(f0/p0),
                        roll=np.log(bridge/f0),same_return=np.log(f1/bridge)-inflation,minus_spot=-growth,
                        prev_spot=p0,current_spot=p1,prev_near=f0,prev_same=bridge,current=f1,
                        inflation=inflation))
        close(sum(out[-1][k] for k in KEYS),basis,1.e-13)
    return out


def indicators(group):
    cols = ['spot','basis',*KEYS]
    if len(group)<3:
        return None
    x = np.array([[r[k] for k in cols] for r in group])
    u = x-x.mean(0)
    sd = np.linalg.norm(u,axis=0)
    require(min(sd[:2])>1.e-10,'Degenerate short window')
    b = u[:,0]@u/(sd[0]**2)
    close(float(b[2:].sum()),float(b[1]),1.e-12)
    close(float(b[-1]),-1.,1.e-12)
    return dict(n=len(x),correlation=float(b[1]*sd[0]/sd[1]),beta=float(b[1]),
                sd_ratio=float(sd[4]/sd[0]),**dict(zip(KEYS,b[2:].tolist(),strict=True)))


def describe(series,start,stop):
    raw = [r for r in series if start<=r['month']<=stop]
    sample = [r for r in raw if 'missing' not in r]
    dropped = [r for r in raw if 'missing' in r]
    summary = dict(available=len(sample),omissions=dropped,full=indicators(sample))
    for label in ('change','month'):
        dates = months(str(np.datetime64(start,'M')-int(label=='month')),stop)
        results = []
        for d in dates:
            sub = [r for r in sample if d!=r['month'] and
                   (label=='change' or str(np.datetime64(d,'M')+1)!=r['month'])]
            if len(sub)<len(sample):
                value = indicators(sub)
                if value:
                    results.append(value)
        summary[label] = dict(n=len(results),ranges={k:[min(a[k] for a in results),max(a[k] for a in results)]
                                                for k in ('correlation','beta',*KEYS)} if results else {})
    return summary


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['cases'])==12,'Pricing design')
    for entry,(rank,quote,real) in zip(v['cases'],[(r,q,f) for r in PLAN['dates'] for q in PLAN['futures']
                                                for f in (True,False)],strict=True):
        require((entry['rank'],entry['quote'],entry['real'])==(rank,quote,real),'Clock')
        for w,(a,b) in PLAN['windows'].items():
            rec = entry[w]
            require(len(months(a,b))==rec['available']+len(rec['omissions']),'Coverage')
            s = rec['full']
            if rec['available']<3:
                require(s is None,'Tiny windows')
                continue
            require(s['n']==rec['available'] and abs(s['correlation'])<=1.00000001,'Prices')
            close(sum(s[k] for k in KEYS),s['beta'],1.e-12)
    return v


def run(args):
    private_directory(args.out)
    lo.validate(read(lo.OUT))
    info = inputs(args.base,args.book)
    cases,tape = [],[]
    for rank in PLAN['dates']:
        for quote in PLAN['futures']:
            for real in (True,False):
                values = series(info,rank,quote,real)
                tape.extend(v for v in values if 'missing' not in v)
                cases.append(dict(rank=rank,quote=quote,real=real,
                                  **{w:describe(values,*dates) for w,dates in PLAN['windows'].items()}))
    v = finish(args.out,dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=cases),{'links.csv':tape})
    validate(v)
    for group in cases:
        if group['real']:
            print(group['rank'],group['quote'],[(w,group[w]['available'],
                  round(group[w]['full']['correlation'],3) if group[w]['full'] else None)
                  for w in PLAN['windows']])
    if args.publish:
        write_json(OUT,v)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ['base','book','out']:
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    run(p.parse_args())
