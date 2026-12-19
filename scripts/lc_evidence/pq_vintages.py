"""Audit distinct public stock ledgers. Never splice them into the baseline series."""
import argparse
from pathlib import Path
import re

import numpy as np

from . import pq_routes as t, rates
from .record import ROOT,VERIFY,months,rows,digest,read,require,check_hashes,finish,private_directory,fingerprints

REG=ROOT/'references/lc_evidence_pq_vintages_20261219.json'
OUT=VERIFY/'lc_evidence_pq_vintages_20261219.json'
FILES=[*t.FILES,t.OUT,REG,Path(rates.__file__),rates.NBS,rates.CHAIN,Path(__file__).resolve()]


def ledgers(text):
    keep=[]
    for line in text.splitlines():
        a=line.split()
        if len(a)!=14 or not re.match(r'^20\d\d年\d+月$',a[0]):
            continue
        date='%04d-%02d'%tuple(map(int,re.findall('[0-9]+',a[0])))
        keep.append(dict(month=date,production=float(a[1]),total=float(a[5]),mill=float(a[7]),down=float(a[9])))
    return keep


def wide(text,keys,dates):
    ordered={}
    for name,match in keys.items():
        values=text.split(match+' 吨 ',1)[1].split()[:len(dates)]
        ordered[name]=list(map(float,values))
    return [dict(month=m,**{k:v[i] for k,v in ordered.items()}) for i,m in enumerate(dates)]


def parse(folder):
    from bs4 import BeautifulSoup
    import pypdfium2 as pdf
    pages={}
    for r in read(REG)['originals']:
        name=r['key']
        f=folder/(name+('.pdf' if r['pages'] else '.html'))
        require(f.stat().st_size==r['size'] and digest(f)==r['sha256'],'Source file '+name)
        if not r['pages']:
            pages[name]=BeautifulSoup(f.read_bytes(),'html.parser').get_text(' ',strip=True)
        else:
            doc=pdf.PdfDocument(f)
            for number in r['pages']:
                pages[name+str(number)]=doc[number-1].get_textpage().get_text_range()
            doc.close()
    a,b=[ledgers(pages[k]) for k in ['sp237','jul236']]
    require([r['month'] for r in a]==months('2021-05','2023-06') and
            [r['month'] for r in b]==months('2021-05','2023-07'),'Two-column monthly histories')
    common=dict(total='总库存',mill='冶炼厂库存',down='正极库存',other='其他')
    c=wide(pages['dec236'],dict(**common,battery='电池厂'),months('2023-01','2023-10'))
    d=wide(pages['s255'],common,months('2024-08','2025-07'))
    for key,markers in [('sp2316',['生产恢复']),('jul2315',['9696']),('mar247',['42,792','季节性检修']),
            ('apr246',['52893']),('s2512',['85240']),('aug25',['增长19%','下降24%'])]:
        require(all(mark in re.sub(r'\s+','',pages[key]) for mark in markers),'Narrative locator '+key)
    return dict(july=a,september=b,december=c,late=d)


def compute(base,folder):
    v=parse(folder)
    a,b,c,d=v.values()
    revisions=[j['month'] for i,j in zip(a,b[:-1],strict=True) if i!=j]
    cn=t.setup.po.sp.sc.em
    data=rows(base/'第一阶段_产业依据与方程检验/研究复核/第一阶段交付_20261217/月度背景.csv',
              cn.validate(read(cn.OUT))['private_panels']['月度背景.csv'])
    prior={r['month']:r for r in data}
    cpi=rates.cpi()
    def veclog(seq,key):
        return np.diff(np.log([float(x[key]) for x in seq]))
    gap=[]
    out=[]
    tab={}
    for name,seq in v.items():
        factor=10000 if name in ['july','september'] else 1
        x=np.array([r['total'] for r in seq])*factor
        upstream=np.array([r['mill'] for r in seq])*factor
        down=np.array([r['down'] for r in seq])*factor
        discrepancy=np.array([sum(q for k,q in r.items() if k not in ('month','total','production'))-
                              r['total'] for r in seq])*factor
        dates=[r['month'] for r in seq]
        same=[prior[h] for h in dates]
        z=veclog(same,'monthly_spot')-np.diff(np.log([cpi[h][0] for h in dates]))
        q=veclog(same,'book_t')
        overlaps=[]
        for j,y in enumerate(same):
            if y['stock_t']:
                diff=x[j]-float(y['stock_t'])
                overlaps.append(diff)
                gap.append(dict(ledger=name,month=dates[j],difference_t=diff,survey=y['survey']))
        y=np.diff(upstream)
        w=np.diff(down)
        out.append(dict(key=name,start=dates[0],end=dates[-1],n=len(seq),months_without_primary=sum(
            not r['stock_t'] for r in same),overlap=len(overlaps),
            max_gap_t=float(max(map(abs,overlaps))) if overlaps else None,
            closure_t=round(float(max(abs(discrepancy))),4),
            opposite_changes=int(sum(y*w<0)),n_changes=len(z),price_mill=float(t.corr(z,y)),
            price_down=float(t.corr(z,w)),price_total=float(t.corr(z,np.diff(x))),
            price_quantity=float(t.corr(z,q))))
        tab[name+'.csv']=seq
    compare=[]
    for i,j in zip(b[-7:],c[:7],strict=True):
        require(i['month']==j['month'],'Cross vintage match')
        compare.append(dict(month=i['month'],mill=i['mill']*10000-j['mill'],
            downstream=i['down']*10000-j['down'],total=i['total']*10000-j['total'],
            excluded=j['battery']+j['other'],pair=i['total']*10000-j['mill']-j['down']))
    selected=t.setup.po.sp.sc.panel(base)
    da={r['month']:r for r in selected}
    def growth(k):
        return 100*(float(da['2025-08'][k])/float(da['2025-07'][k])-1)
    tests=dict(march=int(da['2024-03']['book_t'])==42792,april=int(da['2024-04']['book_t'])==52893,
               august=int(da['2025-08']['book_t'])==85240,july=int(da['2023-07']['recycle_t'])==9696,
               sc=round(growth('sc_t'))==19,mica=round(growth('mica_t'))==-24)
    # Check fields against later columns at printed precision, retaining disagreements.
    proximity={k:round(max(abs(r[k]) for r in compare),5) for k in ['mill','downstream','total','pair']}
    return dict(revisions=revisions,series=out,matched=tests,overlap=proximity,protected=True,
                number=len(read(REG)['originals'])),dict(**tab,**{'cross.csv':compare,'survey.csv':gap})


def validate(v):
    check_hashes(v,FILES)
    z=v['summary']
    require([d['n'] for d in z['series']]==[26,27,10,12] and z['number']==7 and
            z['protected'] and all(z['matched'].values()),'Vintages')
    return z


def run(base,source,out):
    sig=fingerprints(FILES)
    z,tables=compute(base,source)
    v=dict(summary=z,sha256_lf=sig)
    validate(v)
    return finish(private_directory(out),v,tables)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('base','source','out'):
        cli.add_argument('--'+k,type=Path)
    a=cli.parse_args()
    require(bool(a.base)==bool(a.source)==bool(a.out),'All three paths')
    print(validate(run(a.base,a.source,a.out) if a.base else read(OUT))['overlap'])
