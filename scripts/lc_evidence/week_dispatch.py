"""LC 234. Separate last-week factory accumulation, weekly flow proxies and monthly forecast errors."""
import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import plan_error as pe, weekly_link_inputs as wk
from .record import (VERIFY, check_hashes, close, fingerprints, finish, intake, mapped,
                     measurement, private_directory, read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_week_dispatch_20261224.json'
FILES = list(dict.fromkeys([*pe.FILES, pe.OUT, *wk.FILES, Path(__file__).resolve()]))
CASES = dict(smm=pe.FULL,steel=pe.STEEL)
PLAN = dict(cases=CASES,joint=pe.SHARED,inputs='SMM segmented inventories and weekly output. No dispatch series.',
            timing='Only stock labels in the previous month strictly before the first production forecast.',
            survey='Target-month early forecast and realized growth are outcomes, never pre-month inputs.',
            matched='The last three dates are common consecutive weekly labels exactly 7 days apart.',
            proxy='Q minus change in smelter stocks under aligned coverage and dates. Accounting only.',
            sensitivity='Keep full, matched, common nine and omit one preformed pair. No gap filling.',
            order=['forecast','actual','miss','corr_miss','other_tonnes','down_tonnes','rest_tonnes',
                   'total_miss','down_miss','rest_miss','outside_miss','corr_inventory_total','tonnage_miss'],
            controls=['weekly_output','prior_accumulation','outside_growth','together'],
            split=['previous_stock_change','weekly_output_change','negative_implied_dispatch_change'])


def intervals(t,stock,output,forecast):
    """Prior two stock tags always. Strict flow comparisons additionally need two complete weeks."""
    prior=pe.lag(t)
    period=[z for z in sorted(stock) if z.isoformat()[:7]==prior]
    require(len(period)>=3,'Too few tags')
    h,a,b=period[-3:]
    require(b.isoformat()<forecast[:10] and b.isoformat()[:7]<t,'Post-forecast stock label')
    def value(d,k):
        return stock[d][k]
    def delta(k):
        return value(b,k)-value(a,k)
    S,D,O='smelter_t','downstream_t','other_t'
    s,d,o=map(delta,(S,D,O))
    base=value(a,S)
    inside=value(a,D)+value(a,O)
    gap=delta('stock_t')-(s+d+o)
    require(abs(gap)<=2,'Stock column mismatch')
    valid=all(x in output for x in (h,a,b)) and b-a==a-h==timedelta(days=7)
    if valid:
        # Check the output block has no intermediate label not in the stock block.
        require([x for x in sorted(output) if h<=x<=b]==[h,a,b],'Extra production label')
        y0,y1=output[a]['total_t'],output[b]['total_t']
        old=base-value(h,S)
        e0,e1=y0-old,y1-s
        require(min(e0,e1)>0,'Nonpositive implied dispatch')
        close(s,old+(y1-y0)-(e1-e0),1.e-10)
    return dict(month=t,start=a.isoformat(),end=b.isoformat(),prior=h.isoformat(),
                tag_gap=(b-a).days,strict=valid,discrepancy=gap,
                smelter=s/base,down=d/value(a,D),rest=o/value(a,O),outside=(d+o)/inside,
                total=(s+d+o)/(base+inside),s=s,d=d,o=o,
                q=y1/y0-1 if valid else None,old=old/value(h,S) if valid else None,
                net_proxy=e1/e0-1 if valid else None,
                carry=old/base if valid else None,production=(y1-y0)/base if valid else None,
                dispatch=(e0-e1)/base if valid else None)


def inputs(base,book,prior):
    ref=pe.validate(read(pe.OUT))
    require(ref==read(prior/'audit.json'),'Use the published section 229 archive')
    source=rows(prior/'pairs.csv',ref['local_sha256']['pairs.csv'])
    calendar=mapped(rows(prior/'calendar.csv',ref['local_sha256']['calendar.csv']),'month')
    home=base/'第一阶段_产业依据与方程检验/研究复核'
    output=wk.seasonal(intake(home,'weekly_production.csv'),wk.QKEYS)
    stock=wk.seasonal(intake(home,'lc_inventory.csv'),wk.SKEYS)
    daily=mapped(measurement(home,'daily_local.csv','计算结果'),'date')
    wk.original(book,output,stock,{date.fromisoformat(k):float(v['P']) for k,v in daily.items() if v['P']})
    steel=mapped(pe.pv.co.archived(base/'生产决策_20261220/Mysteel'),'month')
    items=[]
    for key,dates in CASES.items():
        selected=mapped([r for r in source if r['case']==key+'_tail'],'month')
        require(list(selected)==dates,'Complete forecasts')
        for t in dates:
            if key=='smm':
                stamp,real=calendar[t]['first'],calendar[t]['actual']
            else:
                stamp,real=steel[t]['plan_reported'],steel[t]['reported']
            require(stamp<real and real[:7]>=t,'Wrong forecast horizon')
            d=intervals(t,stock,output,stamp)
            close(d['smelter'],float(selected[t]['prior']),1.e-12)
            if key=='smm':
                require(d['end']==calendar[t]['prior_tag'] and d['start']==calendar[t]['earlier_tag'],
                        'Different inventory endpoint')
            items.append(dict(source=key,issue=stamp,release=real,forecast=float(selected[t]['f']),
                              actual=float(selected[t]['q']),**d))
    return items


def corr(a,b):
    x,y=pe.centered(a),pe.centered(b)
    scale=np.linalg.norm(x)*np.linalg.norm(y)
    require(scale>1.e-12,'Flat series')
    return float(x@y/scale)


def compare(panel,strict):
    def col(k):
        return np.array([r[k] for r in panel],float)
    x,f,y,s,d,o=map(col,('smelter','forecast','actual','s','d','o'))
    u=y-f
    score=lambda a:pe.score(x,y,a)
    cross=lambda a:float(pe.centered(a)@pe.centered(u)/
                         (np.linalg.norm(pe.centered(x))*np.linalg.norm(pe.centered(y))))
    stats=[score(f),score(y),score(u),corr(x,u),corr(s,d+o),corr(s,d),corr(s,o),
           *(corr(col(k),u) for k in ('total','down','rest','outside')),corr(x,col('total')),corr(s,u)]
    close(stats[1]-stats[0],stats[2],1.e-12)
    close(stats[1],corr(x,y),1.e-12)
    res=dict(zip(PLAN['order'],stats,strict=True))
    if strict:
        q,prev,outside,proxy=map(col,('q','old','outside','net_proxy'))
        res.update(q_stock=corr(q,x),q_plan=corr(q,f),q_actual=corr(q,y),q_miss=corr(q,u),
                   proxy_miss=corr(proxy,u))
        parts=[col(k) for k in ('carry','production','dispatch')]
        np.testing.assert_allclose(sum(parts),x,rtol=0,atol=1.e-12)
        weights=[cross(p) for p in parts]
        close(sum(weights),stats[2],1.e-12)
        res.update(zip(PLAN['split'],weights,strict=True))
        for name,controls in zip(PLAN['controls'],([q],[prev],[outside],[q,prev,outside]),strict=True):
            matrix=np.column_stack([np.ones(len(x)),*controls])
            require(np.linalg.cond(matrix)<1.e6,'Degenerate controls')
            h,_=np.linalg.qr(matrix)
            def remainder(v):
                return v-h@(h.T@v)
            res['partial_'+name]=corr(remainder(x),remainder(u))
    return res


def summarize(panel,strict):
    d=compare(panel,strict)
    cuts=[compare(panel[:i]+panel[i+1:],strict) for i in range(len(panel))]
    return dict(n=len(panel),opposite=sum(r['s']*(r['d']+r['o'])<0 for r in panel),
                nonzero_gap=sum(r['discrepancy']!=0 for r in panel),metrics=d,
                leave={k:[float(min(o[k] for o in cuts)),float(max(o[k] for o in cuts))] for k in d})


def report(items):
    ref=read(pe.OUT)
    stats={}
    for key,dates in CASES.items():
        group=[r for r in items if r['source']==key]
        strict=[r for r in group if r['strict']]
        joint=[r for r in strict if r['month'] in PLAN['joint']]
        obj=dict(excluded=[r['month'] for r in group if not r['strict']],
                 before_month=sum(r['issue'][:7]<r['month'] for r in group),
                 all=summarize(group,False),matched=summarize(strict,True),joint=summarize(joint,True))
        for scope,suffix in [('all','_tail'),('joint','_tail9')]:
            close(obj[scope]['metrics']['miss'],ref['results'][key+suffix]['lag'],1.e-11)
        stats[key]=obj
    return stats


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['results'])==list(CASES) and not v['estimation'],'Research scope')
    for k,raw in v['results'].items():
        for name,size in [('all',len(CASES[k])),('matched',14 if k=='smm' else 13),('joint',9)]:
            group=raw[name]
            metrics=group['metrics']
            require(0<=group['opposite']<=group['n']==size and all(np.isfinite(list(metrics.values())))
                    and set(group['leave'])==set(metrics),'Paired survey checks')
            close(metrics['actual']-metrics['forecast'],metrics['miss'],1.e-12)
            if name!='all':
                close(sum(metrics[p] for p in PLAN['split']),metrics['miss'],1.e-12)
    return v


def run(base,book,prior,out):
    private_directory(out)
    items=inputs(base,book,prior)
    obj=dict(plan=PLAN,results=report(items),sha256_lf=fingerprints(FILES),estimation=False)
    return finish(out,validate(obj),{'weeks.csv':items})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for field in ('base','book','prior','out'):
        parser.add_argument('--'+field,required=True,type=Path)
    parser.add_argument('--publish',action='store_true')
    a=parser.parse_args()
    result=run(a.base,a.book,a.prior,a.out)
    if a.publish:
        write_json(OUT,result)
    for k,r in result['results'].items():
        print(k,r['matched']['n'],r['matched']['metrics']['miss'])
