"""LC 228. Separate an original-due balance from physical, shipped and accepted goods."""
import argparse
import math
import re
import subprocess
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import inventory_title as it
from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, private_directory,
                     read, require, write_json)

KEY='lc_evidence_contract_balance_20261224.json'
SRC=ROOT/'references'/KEY
OUT=VERIFY/KEY
FILES=list(dict.fromkeys([*it.FILES,it.OUT,SRC,Path(__file__).resolve()]))
PLAN=dict(months=['2025-10','2025-11','2025-12'], company='山西东拓',product='电池级碳酸锂',
          unit='t', sequence=['Nov B1','Nov others','Dec B1 old','Dec others old',
                              'Dec B1 new','Dec others new','Dec B1 outside','Dec others outside'],
          local='Dates belong to the sales documents. No gate tickets, no confirmed revisions.',
          scenario='Month of signed supply treated as due month. No November pre-delivery. '
                   'December outside orders allowed only in separate sensitivity.',
          boundaries='Daily capacities are a scenario ceiling. Monthly receipts bound credited '
                     'delivery, not on-site stocks or a legal arrears balance.')


def source_data():
    older=read(it.OUT)
    check_hashes(older,it.FILES)
    ref=read(SRC)
    for k in ('sxd','djextra','djn'):
        require(ref['sources'][k]['sha256']==it.SRC[k]['sha256'],'Earlier filing changed')
    require(older['firm']==PLAN['company'] and older['month_order']==PLAN['months'],'Scope')
    return ref,older['data']


def archive(folder,ref,d):
    """Read PDF layout with Poppler, retain private byte hashes, verify both sets of tables."""
    matched={}
    for key,item in ref['sources'].items():
        f=folder/item['file']
        require(digest(f)==item['sha256'] and f.stat().st_size==item['bytes'],'Filing '+key)
        raw=subprocess.check_output(['pdftotext','-layout','-enc','UTF-8',str(f),'-'])
        pages=raw.decode('utf8').rstrip().split('\f')
        require(len(pages)==item['pdf_pages'],'PDF pages '+key)
        def at(tag):
            numbers=item['pages'][tag]
            if type(numbers) is int:
                numbers=[numbers]
            return '\n'.join(pages[i-1] for i in numbers)
        def keytext(tag):
            return re.sub(r'\s+','',at(tag))
        if key in ('sxd','djextra'):
            c=ref['cutoff']
            dates=re.findall(r'(?<![0-9-])(1[012]-[0-3]\d)\s+(1[012]-[0-3]\d)(?!\d)',at('sales_dates'))
            require('发货单验收单' in keytext('sales_dates') and
                    re.findall(r'客户B(\d)',keytext('sales_dates'))==list('1234567') and
                    [list(p) for p in dates]==sum(ref['pairs'].values(),[]),'Sales calendar '+key)
            require('正式投产' in keytext('output_cutoff') and
                    '2025年10月16日至2025年11月19日期间，山西东拓合计自产电池级碳酸锂'
                    +str(c['own'])+'吨' in keytext('output_cutoff'),'Cutoff '+key)
            require('先进先出法' in keytext('fifo') and '2025-12-110.54.14' in keytext('fifo')
                    and '2025-12-111095.00' in keytext('fifo'),'Year-end attributed sales')
            require('实际产能为13.77吨/天' in keytext('daily_capacity') and
                    '实际产能为18吨/天' in keytext('daily_capacity'),'Capacity')
            for j,m in enumerate(d['months']):
                tag=f'{10+j}月{m["capacity"]:,.2f}{m["produced"]:,.2f}'
                rest=''.join(f'{m[k]:,.2f}' for k in ('orders','accepted','own_accepted'))
                toll=f'{m["toll"]:,.2f}' if m['toll'] else '-'
                require(tag+toll+f'{c["days"][j]:.2f}' in keytext('operating_days')
                        and re.search(re.escape(tag)+r'\d+\.\d+%'+re.escape(rest+toll),keytext('monthly')),
                        'Monthly production and acceptance')
            require('11月交付800吨，2025年12月交付400吨' in keytext('due')
                    and '11月运抵原材料390吨' in keytext('raw')
                    and '11月交付360吨，12月交付144.9吨' in keytext('tolled')
                    and '810.00710.00690.00690.00' in keytext('quarter'),'Separate calendar '+key)
        elif key=='djn':
            require(all(k in keytext('inventory') for k in
                        ('销售量吨1,274.90','生产量吨1,314.90','库存量吨40.00')),'Annual totals')
        elif key=='dj3q':
            require('存货120,970,992.31' in keytext('group_inventory') and
                    '合同负债1,718,613.15' in keytext('group_contract_liabilities') and
                    '吨' not in ''.join(pages),'Monetary Q3 totals only')
        matched[key]=item['sha256']
    return matched


def calendar(pairs):
    require(list(pairs)==['B'+str(i) for i in range(1,8)] and
            [len(v) for v in pairs.values()]==[12,5,2,1,1,1,1],'Seven customers')
    rows=[]
    for name,bills in pairs.items():
        for dispatch,receipt in bills:
            a,b=(date.fromisoformat('2025-'+v) for v in (dispatch,receipt))
            require(a<=b and a.month==b.month and a.month in (10,11,12),'No observed cross-month pair')
            rows.append((name,a,b))
    result=[]
    for month in range(10,13):
        sub=[r for r in rows if r[1].month==month]
        result.append(dict(month=month,n=len(sub),customers=sorted({z[0] for z in sub}),
                           last_dispatch=max(z[1] for z in sub).isoformat(),
                           last_receipt=max(z[2] for z in sub).isoformat()))
    return result


def cutoff(ref,d,cal):
    o,n,_=d['months']
    z=ref['cutoff']
    for m,days,rate in zip(d['months'],z['days'],z['daily'],strict=True):
        close(days*rate,m['capacity'])
    require(z['start']=='2025-10-16' and z['end']=='2025-11-19' and
            z['daily']==[13.77,13.77,18] and z['own']==280.5 and z['fifo_dec']==[.5,10.],
            'Published vintage')
    close(sum(z['fifo_dec']),d['non_b1_dec_floor'])
    close(z['own'],o['own_accepted']+d['b1_own_nov_floor']+d['b2_nov_floor']+sum(z['fifo_dec']))
    date0=date.fromisoformat(z['end'])
    require(cal[1]['last_dispatch']==z['end'],'November cut')
    days=(date.fromisoformat(cal[1]['last_receipt'])-date0).days
    cap=z['daily'][1]
    total=o['accepted']+n['accepted']
    own=o['own_accepted']+n['own_accepted']
    possible=n['delivered_input']*d['recovery']
    before=own-z['own']
    after=before-cap*days
    pooled=total-z['own']-days*cap-possible
    full=total-z['own']-days*cap-n['delivered_input']
    max_days=math.ceil(before/cap)
    # The earlier cut-off may exclude trial output. As a deliberately
    # permissive alternative, let that quantity be in the October total.
    minimum=before
    maximum=min(o['produced'],date0.day*cap-z['own']+o['produced'])
    require(days==1 and before>0 and after>0 and pooled>0 and full>0 and minimum<=maximum,
            'Contradiction at stated dates')
    return dict(owned_accepted=own,total_accepted=total,own_to_cut=z['own'],extra_days=days,
                own_gap_at_last_bill=before,own_gap_at_last_accept=after,
                earliest_with_daily_cap=(date0+timedelta(days=max_days)).isoformat(),
                input_credit=possible,pooled_at_contract_yield=pooled,pooled_at_full_yield=full,
                rounding_floor=dict(bill=before-.01-.05,receipt=after-.01-.05-days*.005,
                                    pooled=pooled-.01-.05-days*.005-.5*d['recovery']),
                possible_uncovered_october_in_month_total=[minimum,maximum],
                within_month_new_production=o['produced']+n['produced']-z['own'])


def balances(d):
    gap=stock=0.
    rows=[]
    for m in d['months']:
        close(m['accepted'],m['own_accepted']+m['toll'])
        gap+=m['orders']-m['accepted']
        stock+=m['produced']-m['own_accepted']
        rows.append(dict(plan_minus_accepted=gap,own_minus_accepted=stock,
                         plan_minus_available=gap-stock))
    close(stock,d['annual'][-1])
    q,plan,sales=d['q1_production_orders_acceptance']
    return dict(months=rows,q1_plan_gap_if_additive=gap+plan-sales,
                q1_stock_if_no_other_flows=stock+q-sales)


def transport(d,priority=False,extra=0.):
    """Minimum and maximum gross November fulfillment within the December total.

    Do not identify annual commitments with the period flows. Use B1 and the
    remaining customers as two pools. Fully separate volume bounds from timing.
    """
    require(extra>=0 and (not priority or extra==0.),'Separate sensitivities')
    _,n,t=d['months']
    b1,b2=d['b1_schedule']
    a,b,c,h,e,f,g,k=np.eye(8)
    groups=np.array([a+c, b+h, e, f, g+k])
    ceilings=np.array([b1,n['orders']-b1,b2,t['orders']-b2,extra])
    ge=np.array([a,b,c+e+g,h+f+k])
    lower=np.array([n['toll']+d['b1_own_nov_floor'],d['b2_nov_floor'],
                    t['toll'],d['non_b1_dec_floor']])
    A=np.vstack([groups,-ge])
    B=np.r_[ceilings,-lower]
    eq=np.array([a+b,c+h+e+f+g+k])
    rhs=np.array([n['accepted'],t['accepted']])
    if priority:
        # Under the closed pool B1 already takes at least 804.9 t. Old-first
        # implies its entire November line has been filled by December 31.
        require(sum(rhs)-(n['orders']+t['orders']-b1-b2)>b1,'Old-first case split')
        eq=np.vstack([eq,a+c])
        rhs=np.r_[rhs,b1]
    out={}
    for label,obj in [('nov_credited_dec',c+h),('nov_b1_credited_dec',c),
                      ('b1_nov',a),('b1_dec',c+e+g),('b1_cumulative',a+c+e+g)]:
        witnesses=[]
        for sign in (1.,-1.):
            fit=linprog(sign*obj,A,B,eq,rhs,bounds=(0.,None),method='highs')
            require(fit.success and np.min(fit.x)>-1.e-8 and np.max(A@fit.x-B)<1.e-8
                    and np.max(abs(eq@fit.x-rhs))<1.e-8,'Delivery allocation')
            witnesses.append(dict(value=round(float(obj@fit.x),7),alloc=fit.x.round(7).tolist()))
        out[label]=witnesses
    return dict(priority=priority,extra=extra,bounds=out)


def compute(ref,d):
    cal=calendar(ref['pairs'])
    extra=round(d['months'][2]['accepted']-d['months'][2]['orders'],7)
    return dict(ledger=balances(d),calendar=cal,daily=cutoff(ref,d,cal),
                closed=transport(d),b1_first=transport(d,True),
                added_orders=transport(d,extra=extra),outside_threshold=extra)


def validate(v):
    check_hashes(v,FILES)
    ref,d=source_data()
    require(v['plan']==PLAN and not v['amendment_observed'] and not v['gate_times_observed']
            and not v['model_change'] and v['checked']=={k:z['sha256'] for k,z in ref['sources'].items()},
            'Archive scope')
    actual=v['result']
    expected=compute(ref,d)
    for key in ('ledger','calendar','daily','outside_threshold'):
        require(actual[key]==expected[key],'Dates or volumes changed')
    # Non-unique LP optima may differ between HiGHS builds. Check feasibility
    # and extremal value, without imposing the archived choice of a vertex.
    for key in ('closed','b1_first','added_orders'):
        val=actual[key]
        exp=expected[key]
        require(val['extra']==exp['extra'] and val['priority']==exp['priority']
                and set(val['bounds'])==set(exp['bounds']),'Allocation design')
        for label,extrema in val['bounds'].items():
            for w,solution in zip(extrema,exp['bounds'][label],strict=True):
                a,b,c,h,e,f,g,k=w['alloc']
                require(min(w['alloc'])>=0 and abs(a+b-660.)<1.e-7
                        and abs(c+h+e+f+g+k-584.9)<1.e-7 and a>=390. and b>=210.
                        and a+c<=800.+1.e-7 and b+h<=270.+1.e-7 and e<=400. and f<=170.
                        and g+k<=val['extra']+1.e-7 and c+e+g>=144.9-1.e-7
                        and h+f+k>=10.5-1.e-7 and (not val['priority'] or abs(a+c-800.)<1.e-7),
                        'Feasible allocation')
                amount=dict(nov_credited_dec=c+h,nov_b1_credited_dec=c,b1_nov=a,
                            b1_dec=c+e+g,b1_cumulative=a+c+e+g)[label]
                close(amount,w['value'])
                close(w['value'],solution['value'])
    return v


def run(folder,out):
    private_directory(out)
    ref,d=source_data()
    checked=archive(folder,ref,d)
    report=dict(plan=PLAN,sha256_lf=fingerprints(FILES),checked=checked,result=compute(ref,d),
                amendment_observed=False,gate_times_observed=False,model_change=False)
    write_json(out/'audit.json',validate(report))
    print('Checked',len(checked),'PDFs.')
    print(report['result']['daily'])
    for case in ('closed','b1_first','added_orders'):
        print(case,{k:[x['value'] for x in endpoints]
                    for k,endpoints in report['result'][case]['bounds'].items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sources',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    run(args.sources,args.out)
