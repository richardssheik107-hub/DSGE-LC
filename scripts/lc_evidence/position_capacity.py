"""How much one-sided open interest would these physical-sector policies require?

Old positions in state t+1 are the contracts *chosen* at t. Match their underlying
tonnage to production at t. No observed path is fed to a policy as a state.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from . import position_sources as src, policy_calendar as pc, within_quote_inputs as wi
from .record import (VERIFY, check_hashes, close, digest, doc, fingerprints, finish, mapped, months,
                     private_directory, read, require, rows, write_json)

PANEL = wi.bridge.tp.tc.costs.em.OUT
JOINT,TOLL,ORE = [VERIFY/f'lc_evidence_{k}_20261223.json' for k in ('plant_queue','toll_choice','feed_boundary')]
OUT = VERIFY/'lc_evidence_position_capacity_20261223.json'
FILES = list(dict.fromkeys([*pc.FILES, *pc.OUT.values(),PANEL,doc('gfex_extra'),JOINT,TOLL,ORE,
    Path(wi.bridge.tp.tc.costs.__file__).resolve(),Path(src.__file__).resolve(),Path(__file__).resolve()]))
PLAN = dict(months=months('2024-06','2025-08'),changes=pc.PLAN['dates'],series=months('2023-07','2025-09'),
            groups=['matched','second'],sizes=[32,8],models=dict(m=7,p=7,q=18,r=18,t=16,j=2,c=4),
            unit_t_per_lot=1,contracts=11,first_day=1,last_day=10,sector='spodumene, mica and salt lake',
            scenarios=['next','next_high','any_one','strip','calendar_mean','total'],
            convention='Only contracts m+1 through m+11, after closing the expiring contract. '
                       'Match t output with exposure carried in t+1. All observations after pilot review. '
                       'Capacity is a necessary scale check under each mapping, not a new estimation gate.')


def stamp(month,i):
    year,t = map(int,month.split('-'))
    yr,m = divmod(year*12+t-1+i,12)
    return f'LC{yr%100:02}{m+1:02}'


def board(rows0,month):
    positions = {r['contract']:float(r['open_interest']) for r in rows0}
    want = [stamp(month,j) for j in range(1,12)]
    require(len(rows0)==len(positions) and set(positions).difference(want) <= {stamp(month,0)}
            and set(want)<=positions.keys(),'Missing or repeated nonexpiring contract')
    oi = np.asarray([positions[k] for k in want])
    require(np.all((oi>=0)&(oi==np.floor(oi))) and oi[0]>0.,'Lot counts')
    return oi*PLAN['unit_t_per_lot']


def cfa(folder):
    """Keep January and the following February's prior-month field separately."""
    import openpyxl
    index, vintages = {},{}
    for name in ['investor.pdf', *[k+s for k in src.URLS for s in ('.html','.xlsx')]]:
        meta = read(folder/(name+'.json'))
        url = src.SIDE if name=='investor.pdf' else src.ROOT+src.URLS[name[:6]][int(name.endswith('.xlsx'))]
        require(meta['url']==url and meta['sha256']==digest(folder/name),'CFA or side reference')
        index[name] = dict(url=url,sha256=meta['sha256'])
    for key in src.URLS:
        book = openpyxl.load_workbook(folder/(key+'.xlsx'),read_only=True,data_only=True)
        try:
            for month in PLAN['series']:
                if month[:4]!=key[:4] or month.replace('-','')>key:
                    continue
                sheet = book[str(int(month[5:]))+'月']
                series = list(sheet.values)
                header = [re.sub('[（()）\\s]','',str(z)) for z in series[2]]
                require([header[i] for i in [1,2,22,24]]==
                        ['品种名称','本月成交量手','本月月末持仓量手','上月月末持仓量手'],'Units and fields')
                [row] = [r for r in series if r[1]=='碳酸锂期货']
                fields = tuple(row[i] for i in [2,22,24])
                require(all(float(x)==int(x) and x>=0 for x in fields),'Hand quantities')
                vintages.setdefault(month,{})[key] = tuple(map(int,fields))
        finally:
            book.close()
    require(set(vintages)==set(PLAN['series']),'CFA sample')
    return vintages,index


def market(base,folder):
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    ref = read(doc('gfex_extra'))
    lines = rows(home/'补采_期货/数据表/market.csv',ref['local_sha256']['market.csv'])
    by_day = {}
    for r in lines:
        by_day.setdefault(r['trade_date'],[]).append(r)
    require(len(lines)==6119 and len(by_day)==535,'Market sample')
    v,refs = cfa(folder)
    checks = []
    for j,month in enumerate(PLAN['series']):
        dates = sorted(k for k in by_day if k[:7]==month)
        total = sum(float(r['volume']) for t in dates for r in by_day[t])
        oi = sum(float(r['open_interest']) for r in by_day[dates[-1]])
        vol,end,prior = v[month][month[:4]+'12']
        following = v[PLAN['series'][j+1]] if j+1<len(PLAN['series']) else None
        comp = following[max(following)][2] if following else None
        checks.append(dict(month=month,end=dates[-1],oi=oi,volume=total,cfa=end,cfa_volume=vol,
                      prior=prior,next_prior=comp,diff=oi-end,vol_diff=total-vol,
                      vintage_count=len(v[month]),vintage_conflict=len(set(v[month].values()))>1,
                      all_vintages=json.dumps(v[month])))
    qa = dict(covered=len(checks),oi_match=sum(not w['diff'] for w in checks),
              volume_match=sum(not w['vol_diff'] for w in checks),
              mismatch=[w['month'] for w in checks if w['diff']],
              volume_mismatch=[w['month'] for w in checks if w['vol_diff']],
              subsequent=sum(w['oi']==w['next_prior'] for w in checks[:-1]),
              conflicting=[w['month'] for w in checks if w['vintage_conflict']],
              conflict_detail=[{k:w[k] for k in ('month','oi','cfa','next_prior')} for w in checks if w['diff']],
              sources=refs,contract_page=src.UNIT)
    panel = mapped(wi.bridge.tp.tc.costs.panel(base),'month')
    detail = []
    for month in PLAN['months']:
        dates = sorted(k for k in by_day if k[:7]==month)[:10]
        r = panel[month]
        require(len(dates)==10 and dates[-1]==r['quote_date'] and r['contract']==stamp(month,1),'Quote timing')
        ton = sum(float(r[k+'_t']) for k in ['sc','mica','salt'])
        close(ton+float(r['recycle_t']),float(r['paired_t']),1.e-9)
        data = np.stack([board(by_day[t],month) for t in dates])
        detail.append(dict(month=month,day=dates[-1],contract=stamp(month,1),ton=ton,
            nearby=data[-1,0],open=data[-1].sum(),next_high=data[:,0].max()/ton,
            next=data[-1,0]/ton,any_one=data[-1].max()/ton,strip=data[-1].sum()/ton,
            total=data[-1,0]/float(r['paired_t']),expiring=int(len(by_day[dates[-1]])==12)))
    need = {k:np.asarray([r[k] for r in detail]) for k in PLAN['scenarios'] if k!='calendar_mean'}
    for row in detail:
        row['calendar_mean'] = row['nearby']/np.mean([v['ton'] for v in detail])
    need['calendar_mean'] = np.asarray([v['calendar_mean'] for v in detail])
    return qa,need,checks,detail

def depth(h):
    """Minimum one-sided open interest given the three groups' net positions."""
    x = np.asarray(h,dtype=float)
    require(x.shape[-1]==2 and np.isfinite(x).all(),'Producer and downstream positions')
    y = np.concatenate((x,-x.sum(-1,keepdims=True)),axis=-1)
    qty = np.maximum(y,0.).sum(-1)
    close(float(abs(qty-np.max(abs(y),axis=-1)).max()),0.,1.e-13)
    return qty


def limits(exposure,cap):
    """Maximum common sector share. Give each history the same empirical ceilings."""
    require(exposure.ndim==2 and exposure.shape[1:]==cap.shape and min(cap)>0. and
            (exposure>0.).all() and np.isfinite(exposure).all(),'Notional comparison')
    aligned = (cap/exposure).min(axis=1)
    # With arbitrary matching the ascending pairing maximizes the minimum ratio.
    relaxed = (np.sort(cap)/np.sort(exposure,axis=1)).min(axis=1)
    require(np.all(relaxed>=aligned-1.e-13),'Relaxation')
    return aligned,relaxed


def span(x):
    return [float(f(x)) for f in (np.min,np.median,np.max)]


def assess(h,q,cap,signs):
    require(q.shape==h.shape[:2] and np.min(q)>0. and len(q)==len(signs),'Scaling')
    need = depth(h)/q
    out = dict(n=len(q),need=span(need),producer=span(h[:,:,0]/q),
               downstream=span(h[:,:,1]/q),short=int(np.sum(h[:,:,0]<0.)),
               all_signs=int(signs.sum()),scenarios={})
    log = {}
    for k,c in cap.items():
        x,r = limits(need,c)
        out['scenarios'][k] = dict(aligned=int((x>=1).sum()),relaxed=int((r>=1).sum()),
              joint=int(np.sum((x>=1)&signs)),relaxed_joint=int(np.sum((r>=1)&signs)),
              share=span(x),share_relaxed=span(r),failed_months=span((need>c).sum(1)))
        log[k],log[k+'_sorted'] = x,r
    return out,log


def signs_only(a,lo,hi):
    # No division by the volatility of the route mix, constant in some toll cells.
    def centered(x):
        return x-x.mean(1,keepdims=True)
    p,q,s = [centered(np.diff(a[:,lo-1:hi,j],axis=1)) for j in (0,1,2)]
    b = centered(a[:,lo:hi,4]-a[:,lo:hi,0])
    future = centered(np.diff(a[:,lo:hi+1,0],axis=1))
    pairs = dict(pq=(p,q),ps=(p,s),now=(b,p),future=(b,future))
    def cor(axis):
        v = {k:(x*y).sum(axis)/np.sqrt((x*x).sum(axis)*(y*y).sum(axis)) for k,(x,y) in pairs.items()}
        v['gap'] = v['now']-v['future']
        require(np.isfinite(list(v.values())).all(),'Constant economic series')
        return v
    per = cor(1)
    return dict(cor=cor(None),count=int(pc.four(per).sum())),per


def read_policy(root,group,name,ref,cap):
    loc = {**pc.FOLDER,'j':['联合样机','联合冻结'],'c':['委外对照','委外冻结']}
    folder = root/loc[group][1]/name
    origin = pc.sc.mr.ma.original(name) if group=='m' else name
    require(ref['archive']==digest(folder/'audit.json'),'Archive')
    b = read(folder/'audit.json')
    require(b['name']==name and b['local_sha256']==ref['local'] and b['policy']==ref['policy'] and
            b['accepted']==ref['accepted'] and b['policy']==digest(root/loc[group][0]/origin/'order6.npz'),
            'Signed order-six archive')
    require(b['accepted'],'Keep failures separate')
    path = folder/'rows.csv'
    require(digest(path)==ref['local']['rows.csv'],'Frozen rows')
    # t+1 carries precisely today's positions and the futures price at which they were opened.
    sample = {k:np.full((n,69,len(pc.KEYS)+3),np.nan) for k,n in zip(PLAN['groups'],PLAN['sizes'],strict=True)}
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            tag = r['tag']
            if tag=='impact':
                continue
            i,t = int(r['path']),int(r['t'])
            x = json.loads(r['state'])
            require(r['valid']=='True' and np.isnan(sample[tag][i,t]).all(),'Selected or duplicated row')
            sample[tag][i,t] = [*[float(r[k]) for k in pc.KEYS],*x[14:17]]
    out = dict(policy=b['policy'],batches={})
    logs = []
    for tag,a in sample.items():
        require(np.isfinite(a).all() and a[:,:,:-3].min()>0.,'Complete positive data')
        close(float(abs(a[:,1:,-1]-a[:,:-1,4]).max()),0.,1.e-13)
        detail = out['batches'][tag] = {}
        zz = ref['batches'][tag]
        for label,(lo,hi) in PLAN['changes'].items():
            own = zz.get('results',zz)['periods'][label]
            parent = own.get('sixth',own.get('nonlinear',own))
            total,leg = signs_only(np.log(a[:,:,:-3]),lo,hi)
            for j in total['cor']:
                close(total['cor'][j],parent['cor'][j],1.e-11)
            require(parent['count']==total['count'],'Signs')
            q,h = a[:,lo:hi,1],a[:,lo+1:hi+1,-3:-1]
            sign = pc.four(leg)
            detail[label],log = assess(h,q,{k:v[:hi-lo] for k,v in cap.items()},sign)
            detail[label]['pooled_signs'] = bool(pc.four(total['cor']))
            logs.extend(dict(group=group,name=name,tag=tag,window=label,path=i,
                             signs=bool(hit),**{k:v[i] for k,v in log.items()}) for i,hit in enumerate(sign))
    return out,logs


def catalog():
    for key,path in pc.OUT.items():
        data = read(path)
        check_hashes(data,pc.FILES)
        require(list(data['cases'])==pc.PLAN['cases'][key],'Policy register')
        yield key,data['cases']
    yield 'j',{k:v['joint'] for k,v in read(JOINT)['solved'].items()}
    yield 'c',read(TOLL)['cases']


def summarize(all_cases,tag,window):
    block = {k:v['batches'][tag][window] for k,v in all_cases.items()}
    summary = dict(pooled=[k for k,v in block.items() if v['pooled_signs']],
                   histories=sum(v['n'] for v in block.values()),sign_count=sum(v['all_signs'] for v in block.values()))
    for scenario in PLAN['scenarios']:
        z = {k:v['scenarios'][scenario] for k,v in block.items()}
        summary[scenario] = {k:sum(v[k] for v in z.values()) for k in ('aligned','relaxed','joint','relaxed_joint')}
        summary[scenario]['any'] = [k for k,v in z.items() if v['aligned']]
        summary[scenario]['full'] = [k for k,v in z.items() if v['aligned']==block[k]['n']]
    return summary


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['cases'])==sum(PLAN['models'].values()),'Count')
    for group,count in PLAN['models'].items():
        require(sum(k.startswith(group+'/') for k in v['cases'])==count,'Group')
    require(len({a['policy'] for a in v['cases'].values()})==len(v['cases'])-2,'Two registered m aliases')
    for tag,n in zip(PLAN['groups'],PLAN['sizes'],strict=True):
        for label in PLAN['changes']:
            for item in v['cases'].values():
                b = item['batches'][tag][label]
                require(b['n']==n and b['need'][0]>0. and 0<=b['all_signs']<=n,'Size')
                for k,s in b['scenarios'].items():
                    require(0<=s['joint']<=s['aligned']<=s['relaxed']<=n and
                            s['joint']<=s['relaxed_joint']<=min(s['relaxed'],b['all_signs']),'Joint upper bound')
                u = b['scenarios']
                require(u['total']['aligned']<=u['next']['aligned']<=u['any_one']['aligned']<=
                        u['strip']['aligned'] and u['next']['aligned']<=u['next_high']['aligned'],'Nesting')
            require(summarize(v['cases'],tag,label)==v['summary'][tag][label],'Summary')
    return v


def run(base,root,out):
    private_directory(out)
    qa,cap,checks,detail = market(base,root/'持仓口径')
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,qa=qa,ceilings={k:span(a) for k,a in cap.items()},
             cases={},ore_anchors={})
    logs = []
    for group,refs in catalog():
        for key,reference in refs.items():
            item,data = read_policy(root,group,key,reference,cap)
            v['cases'][group+'/'+key] = item
            logs.extend(data)
        print(group,len(refs),flush=True)
    for key,d in read(ORE)['models'].items():
        close(sum(d['hedge']),0.,1.e-12)
        scale = float(depth(d['hedge'][:2])/d['q0'])
        v['ore_anchors'][key] = dict(minimum=scale,available={k:int(sum(c>=scale)) for k,c in cap.items()})
    v['summary'] = {tag:{k:summarize(v['cases'],tag,k) for k in PLAN['changes']} for tag in PLAN['groups']}
    return finish(out,validate(v),{'histories.csv':logs,'months.csv':detail,'exchange.csv':checks})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('base','root','out'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    result = run(a.base,a.root,a.out)
    if a.publish:
        write_json(OUT,result)
