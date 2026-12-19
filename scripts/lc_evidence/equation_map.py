"""Trace partial monthly observations to equations without manufacturing latent time series."""
import argparse
from collections import Counter
from datetime import datetime
from math import log,isfinite
from pathlib import Path
import re

from .record import (ROOT,VERIFY,digest,read,require,months,private_directory,
                     close,rows,mapped,fingerprints,finish,check_hashes)

MAP=ROOT/'references/lc_evidence_equation_map_20261219.json'
EQS=ROOT/'docs/06_equation_chain.md'
PRIOR=VERIFY/'lc_evidence_phase1_20261217.json'
OUT=VERIFY/'lc_evidence_equation_map_20261219.json'
FILES=[MAP,EQS,PRIOR,Path(__file__).resolve()]
BACK=('monthly_spot','quote_days','book_t','sc6_usd','fx_fred','lfp_t','ncm_t','installed_gwh',
      'imports_t','exports_t','net_t','stock_t','receipts_lots')
JOINT=('book_t','case_t','first_t','first_mom_pct','later_t','paired_t','sc_t','sc_pct',
       'mica_t','mica_pct','salt_t','salt_pct','recycle_t','monthly_spot','spot','close',
       'settle','days_to_expiry','cpi','fx_daily_mean','ore','acid','ash','naoh','power',
       'cost','real_cost','dlog_cost','stock_t','lfp_t','installed_gwh','net_t')
DATES={'stock_t':'survey','receipts_lots':'receipt_date','first_t':'published_at',
       'first_mom_pct':'published_at','sc_t':'report_date','sc_pct':'report_date','mica_t':'report_date',
       'mica_pct':'report_date','salt_t':'report_date','salt_pct':'report_date','recycle_t':'report_date',
       'paired_t':'report_date','spot':'quote_date','close':'quote_date','settle':'quote_date',
       'days_to_expiry':'quote_date','cpi':'cpi_date','acid':'acid_date','naoh':'alkali_date'}


def definitions():
    eqs=read(MAP)['records']
    names=dict(re.findall(r'^### (E\d+)｜(.+)$',EQS.read_text(encoding='utf8'),re.M))
    ids=[f'E{i:02d}' for i in range(1,41)]
    require(list(names)==ids==[r['id'] for r in eqs] and
            all(r['use'] and r['gap'] and set(r['fields'])<=set(JOINT+('contract',)) for r in eqs),
            'Equation registry')
    return [dict(**x,title=names[x['id']]) for x in eqs]


def usable(t,columns):
    return all(t[k]!='' for k in columns)


def audit_joint(joint,back,pairs,clocks,targets):
    support=[]
    for month,r in joint.items():
        for k in ['book_t','stock_t','survey','net_t','lfp_t','installed_gwh']:
            require(r[k]==back[month][k],'Source disagreement '+k)
        close(float(r['monthly_spot']),float(back[month]['monthly_spot']),1.e-6)
        items=('ore','acid','ash','naoh','power')
        require(bool(r['cost'])==bool(r['real_cost'])==usable(r,items),'Partial cost')
        if r['cost']:
            close(sum(float(r[k]) for k in items),float(r['cost']))
            close(float(r['cost'])/float(r['cpi']),float(r['real_cost']))
        previous=support[-1] if support else None
        has_diff=bool(r['real_cost'] and previous and previous['real_cost'])
        require(has_diff==bool(r['dlog_cost']),'A first difference bridged a gap')
        if has_diff:
            close(log(float(r['real_cost'])/float(previous['real_cost'])),float(r['dlog_cost']))
        ok=month in pairs
        require(ok==bool(r['contract'])==bool(r['quote_date'])==bool(r['settle'])==bool(r['spot']),
                'Contract observation')
        release=r['published_at']
        available=route_prior=cost_prior=False
        fx=''
        if ok:
            p=pairs[month]
            c=clocks[month]
            require(p['date']==c['day']==r['quote_date'] and
                    p['contract']==c['contract']==r['contract'] and
                    p['status']=='matched' and release[:10]>p['date'] and
                    c['target_unreleased']=='True','Information clock')
            for k in ['spot','settle','close']:
                close(float(p[k]),float(r[k]))
            for k in ['first_t','published_at','first_mom_pct']:
                require(r[k]==targets[month][k],'Release outcome')
            available=bool(r['first_t'])
            route_prior=bool(r['report_date'] and r['report_date']<p['date'])
            cost_prior=r['cost_vintage_verified']=='True' and bool(r['real_cost']) and r['cost_floor']<p['date']
            fx=float(r['settle'])-float(r['spot'])
        support.append(dict(month=month,contract=r['contract'],quote_date=r['quote_date'],
                 expiry_days=r['days_to_expiry'],price_basis=fx,has_quote=ok,
                 release=release,first_t=r['first_t'],first_mom_pct=r['first_mom_pct'],
                 revision_t=float(r['later_t'])-float(r['first_t']) if r['first_t'] else '',
                 report=r['report'],report_date=r['report_date'],survey=r['survey'],
                 cpi_release=r['cpi_date'],last_known_cost_source=r['cost_floor'],
                 real_cost=r['real_cost'],cost_change=r['dlog_cost'],missing='|'.join(k for k in items if not r[k]),
                 quote_and_cost=bool(ok and r['real_cost']),quote_and_change=ok and has_diff,
                 quote_and_first_level=available,quote_first_and_cost=available and bool(r['real_cost']),
                 quote_first_and_change=available and has_diff,
                 retrospective_route=ok and bool(r['sc_t']),route_source_before_quote=route_prior,
                 certified_cost_before_quote=cost_prior,first_url=targets[month]['source_url'] if ok else ''))
    return support


def register(base):
    src=base/'第一阶段_产业依据与方程检验/研究复核/第一阶段交付_20261217'
    prior=read(PRIOR)
    def table(name):
        return rows(src/(name+'.csv'),prior['local_sha256'][name+'.csv'])
    fields={(r['工作表'],r['字段']):r for r in table('字段字典')}
    back=mapped(table('月度背景'),'month')
    j=mapped(table('联合观察'),'month')
    pairs=mapped([x for x in table('合约配对') if x['method']=='10th'],'month')
    c=mapped([x for x in table('信息截止') if x['method']=='10th' and x['scenario']=='quote'],'month')
    targets=mapped(table('首报目标'),'month')
    require(list(j)==months('2022-11','2025-09') and list(back)==months('2020-01','2025-09')
            and list(pairs)==list(targets)==list(c)==months('2023-12','2025-08'),'Calendar coverage')
    support=audit_joint(j,back,pairs,c,targets)
    sign=[]
    cells=[]
    for name,block,columns in [('月度背景',back,BACK),('联合观察',j,JOINT)]:
        for k in columns:
            spec=fields[name,k]
            seen=[]
            for t,r in block.items():
                value=r[k]
                stamp=DATES.get(k,'')
                when=r[stamp] if stamp else ''
                if value:
                    require(isfinite(float(value)),'Finite data')
                    seen.append(t)
                if when:
                    datetime.fromisoformat(when)
                if k in ['spot','settle','close','days_to_expiry','receipts_lots','stock_t']:
                    usage='调查日或报价日'
                elif k in ('first_t','first_mom_pct','cpi'):
                    usage='首报或公布时间'
                elif stamp:
                    usage='具体版本或部分来源日'
                else:
                    usage='未指定可见时点'
                detail='|'.join(x for x in [r.get('contract','') if stamp=='quote_date' else '',
                      r.get('report','') if stamp=='report_date' else '',
                      r.get('trade_source','') if k in ['net_t','imports_t','exports_t'] else ''] if x)
                cells.append(dict(panel=name,month=t,field=k,label=spec['中文含义'],
                    observation=value,unit=spec['单位或类型'],status='有记录' if value else '缺项',
                    source=spec['来源'],source_key=detail,date=when,date_kind=usage,
                    panel_sha256=prior['local_sha256'][name+'.csv']))
            require(len(seen)==int(spec['非空行']),'Dictionary coverage')
            sign.append(dict(panel=name,field=k,label=spec['中文含义'],unit=spec['单位或类型'],
                n=len(seen),total=len(block),first=seen[0],last=seen[-1],
                missing='|'.join(t for t in block if t not in seen)))
    equations,calendar=[],[]
    for entry in definitions():
        cols=entry['fields']
        n=0
        for t,r in j.items():
            gaps=[k for k in cols if r[k]=='']
            status='无直接月指标' if not cols else ('线索不全' if gaps else '线索齐备')
            n+=status=='线索齐备'
            calendar.append(dict(id=entry['id'],month=t,variable=entry['variable'],observation=status,
                    observed='|'.join(k for k in cols if k not in gaps),missing='|'.join(gaps),
                    remaining=entry['gap']))
        equations.append({**entry,'fields':'|'.join(cols),'n':n if cols else None})
    combined={k:sum(x[k] for x in support) for k in support[0] if isinstance(support[0][k],bool)}
    metrics=dict(equations=equations,counts=sign,intersections=combined,available_by_kind=dict(
                 Counter(r['kind'] for r in equations)),periods=len(calendar),cell_count=len(cells),
                 nonempty=sum(r['observation']!='' for r in cells),full_equations_observed=False,
                 imputation=False,private_panels={k:v for k,v in prior['local_sha256'].items() if k in {
                     '月度背景.csv','联合观察.csv','合约配对.csv','字段字典.csv','信息截止.csv','首报目标.csv'}})
    return metrics,{'equations.csv':equations,'months.csv':calendar,'support.csv':support,
                    'observations.csv':cells,'coverage.csv':sign}


def validate(rec):
    check_hashes(rec,FILES)
    a=rec['summary']
    require(len(a['equations'])==40 and a['periods']==1400 and len(a['counts'])==len(BACK)+len(JOINT)
            and a['cell_count']==len(BACK)*69+len(JOINT)*35 and not a['imputation']
            and not a['full_equations_observed'] and a['nonempty']==sum(x['n'] for x in a['counts']),
            'Scope totals')
    for x,y in zip(a['equations'],definitions()):
        require(x=={**y,'fields':'|'.join(y['fields']),'n':x['n']} and
                (x['n'] is None)==(not y['fields']),'Incorrect equation assignment')
    mask=a['intersections']
    require(mask['has_quote']==21 and mask['quote_and_change']<=mask['quote_and_cost']
            and mask['quote_first_and_change']<=mask['quote_and_first_level']
            and mask['quote_first_and_cost']<=mask['quote_and_cost'],'Observation masks')
    return a


def run(base,out):
    dst=private_directory(out)
    sig=fingerprints(FILES)
    m,t=register(base)
    receipt=dict(sha256_lf=sig,summary=m)
    validate(receipt)
    return finish(dst,receipt,t)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['base','out']:
        p.add_argument('--'+k,type=Path)
    x=p.parse_args()
    require(bool(x.base)==bool(x.out),'Use both directories')
    print(validate(run(x.base,x.out) if x.base else read(OUT))['intersections'])
