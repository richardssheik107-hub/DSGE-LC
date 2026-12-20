"""Audit receipts, warehouse issues, production transfers and order coverage separately."""
import argparse
from pathlib import Path
import re

import numpy as np
from scipy.optimize import linprog

from .record import (HERE, ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

CAT = ROOT/'references/lc_evidence_order_cycle_20261220.json'
SCOPE = HERE/'order_cycle_scope.json'
FILES = [CAT, SCOPE, Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_order_cycle_20261220.json'
PLAN = read(SCOPE)
PERIODS = ('2020', '2021', '2022', '2023H1', '2023H2')
# Intervals in the underlying disjoint calendar. Annual and half-year entries share observations.
CELLS = {'2020': (0,1), '2021': (1,2), '2022': (2,3), '2023H1': (3,4), '2023': (3,5)}
CATALOG = read(CAT)['sources']


def fetch(out):
    """Only registered SSE and SZSE attachments; never update a signature on download."""
    import requests
    folder = private_directory(out)
    for entry in CATALOG.values():
        url = entry['url']
        require(url.startswith(('https://static.sse.com.cn/stock/disclosure/announcement/',
                                'https://reportdocs.static.szse.cn/UpFiles/rasinfodisc1/')), 'Official source')
        dest = folder/entry['file']
        r = requests.get(url, timeout=60, allow_redirects=False)
        require(r.status_code==200 and r.content.startswith(b'%PDF-'), 'Access failed '+dest.name)
        with dest.open('xb') as f:
            f.write(r.content)
        require(digest(dest)==entry['sha256'], 'Different source version '+dest.name)


def originals(folder):
    import pypdfium2 as pdf
    pages = {}
    for key,entry in CATALOG.items():
        path = folder/entry['file']
        require(path.stat().st_size==entry['bytes'] and digest(path)==entry['sha256'], 'Archive '+key)
        with pdf.PdfDocument(path) as doc:
            require(len(doc)==entry['PDF_pages'], 'PDF length')
            for part in entry['used_pages']:
                ends = [int(t) for t in part.split('–')]
                for i in range(ends[0],ends[-1]+1):
                    page = doc[i-1]
                    txt = page.get_textpage()
                    pages[key,i] = re.sub(r'[\s,，]', '', txt.get_text_bounded()).replace(
                        '（','(').replace('）',')')
                    txt.close()
                    page.close()
    return pages


def check_pages(pages,plan):
    """Cross-read the material ledger in both the company and accountant versions."""
    def contains(key,num,*need):
        val = pages[key,num]
        for term in need:
            require(term in val, f'Check {key} page {num} for {term}')
    def fmt(v):
        return f'{v:.2f}'
    def series(values):
        return ''.join(map(fmt,values))
    h,y = 'RK_20240202','RK_20240629'
    a,b = 'RK_firm_H','RK_firm_Y'
    contains(h,4,'天健函〔2024〕90号')
    contains(y,4,'天健函〔2024〕678号','追加核查')
    contains(y,59,'固体含量已经进行折算')
    contains(y,138,'采购金额为不含税金额')
    contains(y,139,'在产品转入','其他用途')
    contains(h,143,'11月和12月的销量有所减少公司减少碳酸锂库存储备故采购量小于领用量')
    contains(y,140,'直接外购草酸锂')
    contains(y,340,'根据生产需求及库存情况确定采购数量','发出商品为销售出库尚未签收','按BOM表进行生产领料')
    contains(y,332,'月末一次加权平均法')
    contains(a,572,'月末一次加权平均法')
    contains(b,540,'月末一次加权平均法')
    contains('RK_20241028',1,'上证科审〔2024〕351号','申请撤回')
    contains('RK_20241028',2,'本所决定终止','二〇二四年十月二十八日')
    fields = plan['ledger']
    liq = plan['liquid']
    for key,book,prices,materials,order in (
            (h,358,255,[142,143],'2023H1'), (a,565,452,[335,336],'2023H1'),
            (y,328,233,[139],'2023'), (b,535,430,[330],'2023')):
        sample = [order,'2022','2021']+(['2020'] if order=='2023H1' else [])
        contains(key,book,'期初采购入库领用出库期末','碳酸锂')
        src = ''.join(pages[key,p] for p in materials)
        for k in sample:
            v = fields[k]
            contains(key,book,series(v[:8]))
            require(series([v[2],v[4]]) in src, 'Flow cross-check '+key+' '+k)
            for item,c in zip(('LiFSI(液体)','LiFSI(固体)','LiODFB'),plan['consumption_t'][k],strict=True):
                if c is not None:
                    detail = item+fmt(c)
                    if item=='LiFSI(液体)':
                        detail += fmt(liq[k][0])
                    require(detail in src,'Finished-product table '+key+' '+k+' '+item)
        contains(key,prices,'碳酸锂的采购价格'+series(fields[k][8] for k in sample),
                 '碳酸锂的结转价格'+series(fields[k][9] for k in sample))
    for key,stock,prod,docs,backlog,cov,dupe,k in [
            (h,362,409,a,231,364,573,'2023H1'), (y,331,390,b,229,333,540,'2023')]:
        o,goods,covered,rate,util = plan['orders'][k]
        ratio = '、'.join(fmt(liq[i][3])+'%' for i in ('2021','2022'))+('、' if k=='2023H1' else '和')+fmt(liq[k][3])+'%'
        contains(docs,backlog,'在手订单共计'+f'{o:g}'+'吨',fmt(util)+'%',ratio)
        for src,n in [(key,cov),(docs,dupe)]:
            contains(src,n,'发出商品的数量为'+fmt(goods)+'吨',
                     '订单覆盖的存货数量为'+fmt(covered)+'吨','订单覆盖率为'+fmt(rate)+'%')
        contains(key,stock,'下单至材料送货验收入库一般在一周左右','LiFSI(液体)'+fmt(liq[k][2]),
                 fmt(liq['2022'][2])+'1569.73'+fmt(liq['2021'][2])+'126.17')
        for period in [k,'2022','2021']:
            contains(docs,prod,fmt(liq[period][0]),fmt(liq[period][1]))
    contains(a,231,'LiFSI(液体)的在手订单共计'+str(plan['liquid_backlog_2023H1_t'])+'吨')
    contains(b,336,'2022年1月和2月公司向供应商采购碳酸锂的价格低于同期市场价格',
             '相关采购合同于2021年第四季度签订采购价格基于当时的市场价格确定')
    r = plan['reissue']
    new = 'RK_SZSE'
    def col(i,fmt):
        return ''.join(fmt(r[k][i]) for k in ('2025','2024','2023'))
    method = '产能利用率=Σ(使用的反应釜体积*使用天数)/(反应釜总体积*理论可运行天数)'
    contains('RK_SSE',139,method,'产能利用率81.29%81.07%63.12%')
    contains(b,120,'反应釜总体积(升)'+str(r['2023'][0])+'543200389200')
    contains(b,121,'按照固体含量已经进行折算','2703.661651.911071.80','2583.961879.541114.43')
    contains(new,1,'在创业板上市招股说明书(申报稿)')
    contains(new,158,method,'反应釜总体积(升)'+col(0,str),'产能利用率'+col(1,lambda x:fmt(x)+'%'),
             '增加生产人员工作班次','产能利用率处于爬坡阶段')
    contains(new,159,'新型锂盐产量'+col(2,fmt)+'销量'+col(3,fmt))
    contains(new,161,'采购金额为不含税金额',
             '碳酸锂'+fmt(r['2025'][4])+'20.52%'+fmt(r['2024'][4])+'25.44%'+fmt(r['2023'][4])+'30.79%',
             '碳酸锂'+fmt(r['2025'][5])+'-7.65%'+fmt(r['2024'][5])+'-61.19%'+fmt(r['2023'][5]))
    contains(new,162,'电'+fmt(r['2025'][6])+'0.63'+fmt(r['2024'][6])+'0.66'+fmt(r['2023'][6])+'0.68',
             '蒸汽'+fmt(r['2025'][7])+'266.45'+fmt(r['2024'][7])+'260.34'+fmt(r['2023'][7])+'252.80')
    contains(new,322,'光华科技山东如鲲碳酸锂1240.002023.06.05履行完毕',
             '光华科技发行人碳酸锂1188.002023.07.13履行完毕')
    return dict(pdf=len(CATALOG),checked_pages=len(pages),source_rows=7,matched_company_rows=7)


def ledger_rows(plan):
    rows = {}
    for period,v in plan['ledger'].items():
        require(len(v)==10 and min(v)>0,'Quantities and values')
        rows[period] = np.asarray(v[:8],float)
    h,f = rows['2023H1'],rows['2023']
    require(np.array_equal(f[:2],h[:2]),'Annual and half-year openings')
    rows['2023H2'] = np.r_[h[6:8],f[2:6]-h[2:6],f[6:8]]
    require(np.min(rows['2023H2'])>0,'Incremental flows')
    for old,new in zip(PERIODS,PERIODS[1:]):
        require(np.array_equal(rows[old][6:8],rows[new][:2]),'Inventory continuity')
    return rows


def cost_bridge(v):
    """Unit of account is ten thousand RMB. Do not silently balance rounded totals."""
    b,bv,a,av,u,uv,e,ev = map(float,v)
    delta_t,delta_wan = b+a-u-e,bv+av-uv-ev
    p = av/a
    left = (bv-b*p)/u
    right = -(ev-e*p)/u
    error = (delta_t*p-delta_wan)/u
    close(uv/u-p,left+right+error,1e-11)
    return dict(open_t=b,received_t=a,issued_t=u,end_t=e,change_t=e-b,
                quantity_discrepancy=delta_t,value_discrepancy=delta_wan,
                unit_received=p,unit_issued=uv/u,gap=uv/u-p,opening_part=left,
                closing_part=right,rounding=error)


def ledger_bounds(plan):
    """Joint quantity and value balances. Solve nonoverlapping flows once with shared endpoints."""
    # S0..S5, A0..A4, U0..U4. Repeat the same coordinates for monetary values.
    eye = np.eye(32)
    stock,receipt,issue = eye[:6],eye[6:11],eye[11:16]
    def value(row):
        return np.roll(row,16)
    eq,le,rhs = [],[],[]
    def limit(row,x):
        le.append(row)
        rhs.append(x)
    for t in range(5):
        balance = stock[t]+receipt[t]-issue[t]-stock[t+1]
        eq.extend([balance,value(balance)])
    eps = plan['half_width']
    for k,(lo,hi) in CELLS.items():
        z = plan['ledger'][k]
        out = [stock[lo],receipt[lo:hi].sum(axis=0),issue[lo:hi].sum(axis=0),stock[hi]]
        for row,x in zip([v for q in out for v in (q,value(q))],z[:8],strict=True):
            limit(row,x+eps)
            limit(-row,-x+eps)
        for q,p in zip(out[1:3],z[8:],strict=True):
            limit(value(q)-(p+eps)*q,0)
            limit((p-eps)*q-value(q),0)
    le,rhs,eq = map(np.asarray,[le,rhs,eq])
    def extreme(row):
        fit = linprog(row,A_ub=le,b_ub=rhs,A_eq=eq,b_eq=np.zeros(len(eq)),bounds=(0,None),method='highs')
        require(fit.success,'Rounded ledger inconsistent')
        require(np.min(fit.x)>=-1e-8 and np.max(abs(eq@fit.x))<1e-7 and
                np.max(le@fit.x-rhs)<1e-7,'Verify LP witness')
        return float(fit.fun)
    def bound(row):
        return [extreme(row),-extreme(-row)]
    bounds = []
    for i,k in enumerate(PERIODS):
        lo,hi = bound(issue[i]-receipt[i])
        # A deficit must be drawn from beginning inventory, a surplus retained at period end.
        raw_min = max(0.,lo)
        retain_min = max(0.,-hi)
        # Even if every receipt from period i was issued first within i, and all the
        # final stock at cutoff j was left from i, a positive excess must cross the boundary.
        cutoff = 4
        later = max(0.,extreme(receipt[i]-issue[i]-stock[cutoff])) if i<cutoff-1 else None
        bounds.append(dict(period=k,issue_minus_receipt_low=lo,issue_minus_receipt_high=hi,
                           min_received_here_issued_later_by_2023H1=later,
                           minimum_old_in_issues_t=raw_min,minimum_new_in_closing_t=retain_min,
                           fraction_old_lower=raw_min/-extreme(-issue[i])))
    return bounds


def completion(plan):
    """Direct issue vs completed-product LC; do not include purchased lithium oxalate."""
    v = plan['consumption_t']
    eps = plan['half_width']
    out = []
    for k in ('2021','2022','2023H1','2023H2','2023'):
        half = k=='2023H2'
        use = np.array(v['2023'])-np.array(v['2023H1']) if half else np.asarray(v[k])
        require(len(use)==3 and np.min(use)>0,'Product inputs')
        q = ledger_rows(plan)[k]
        w = (2 if half else 1)*eps
        # No credits for omitted products. Worst-case use the high endpoint for every input.
        partial = float(use.sum())
        out.append(dict(period=k,LC_in_selected_completions=partial,
                        completion_minus_issue=partial-float(q[4]),
                        minimum_inherited_converted_LC=max(0.,partial-float(q[4])-4*w),
                        minimum_prior_LC=max(0.,partial-float(q[2])-4*w)))
    # Adjacent periods exchange work in progress. Only the opening at the first date
    # can meet a net deficit on the entire consecutive interval.
    span = ('2022','2023H1')
    total = sum(sum(v[k]) for k in span)
    issued = sum(plan['ledger'][k][4] for k in span)
    received = sum(plan['ledger'][k][2] for k in span)
    out.append(dict(period='2022_to_2023H1',LC_in_selected_completions=total,
                    completion_minus_issue=total-issued,
                    minimum_inherited_converted_LC=max(0.,total-issued-8*eps),
                    minimum_prior_LC=max(0.,total-received-8*eps)))
    return out


def downstream(plan):
    liq = plan['liquid']
    rows = []
    for k,(q,s,e,yield_pct) in liq.items():
        require(abs(100*s/q-yield_pct)<.006,'Liquid output/sales')
    for k,old in [('2022','2021'),('2023H1','2022'),('2023H2','2023H1'),('2023','2022')]:
        q,s,e,_ = liq['2023' if k=='2023H2' else k]
        if k=='2023H2':
            q -= liq['2023H1'][0]
            s -= liq['2023H1'][1]
        b = liq[old][2]
        rows.append(dict(period=k,output=q,sales=s,begin_wh=b,end_wh=e,
                         output_less_sales=q-s,unexplained=b+q-s-e))
    coverage = []
    for k in ('2023H1','2023'):
        orders,stock,covered,pct,util = plan['orders'][k]
        require(0<covered<=stock and abs(100*covered/stock-pct)<.01,'Coverage')
        coverage.append(dict(period=k,backlog_all_new_materials=orders,stock_and_dispatched=stock,
                             covered=covered,uncovered=stock-covered,stated_pct=pct,utilization_pct=util))
    return rows,coverage


def contract_windows(plan):
    """Only reporting-month bounds. No volume, invoice or delivery date imputation."""
    x = plan['contract_months']
    year,quarter = map(int,x['signing_quarter'].split('Q'))
    first = year*12+3*(quarter-1)+1
    windows = []
    for p in x['purchase_months']:
        y,m = map(int,p.split('-'))
        gap = y*12+m-first
        require(1<=m<=12 and gap>=3,'Earlier pricing quarter')
        windows.append(dict(purchase_month=p,signing_quarter=x['signing_quarter'],
                            min_calendar_gap=gap-2,max_calendar_gap=gap))
    return windows


def reissue(plan):
    """Check compatibility of two annual disclosures. Never convert sales orders to raw tonnage."""
    previous = plan['ledger']['2023']
    old_util = plan['orders']['2023'][4]
    rows = []
    for period,vals in plan['reissue'].items():
        row = dict(zip(plan['reissue_fields'],vals,strict=True))
        require(min(vals)>0 and row['util_pct']<=100,'New filing')
        rows.append(dict(period=period,**row))
    new = plan['reissue']['2023']
    e = plan['half_width']
    # Holding 2023 receipts fixed at the earlier disclosure (with rounding), how much could
    # they cost at the later filing's annual mean? Compare against actual annual expense.
    max_wan = (previous[2]+e)*(new[5]+e)
    return rows,dict(util_pct_point_diff=new[1]-old_util,purchases_wan_diff=new[4]-previous[3],
                     max_cost_wan_at_old_t=max_wan,unresolved_wan_low=new[4]-e-max_wan)


def metrics(plan):
    ledger = ledger_rows(plan)
    flow = [dict(period=k,**cost_bridge(ledger[k])) for k in (*PERIODS,'2023')]
    bound = ledger_bounds(plan)
    production = completion(plan)
    goods,orders = downstream(plan)
    u,v = ledger['2021'],ledger['2022']
    test = dict(receipt_change=float(v[2]/u[2]-1),issue_change=float(v[4]/u[4]-1),
                excess_change=float((v[2]-u[2])-(v[4]-u[4])),
                uncovered_diff=orders[1]['uncovered']-orders[0]['uncovered'],
                covered_diff=orders[1]['covered']-orders[0]['covered'])
    new,cross = reissue(plan)
    return dict(raw=flow,lower=bound,completed=production,liquid=goods,orders=orders,comparison=test,
                timing=contract_windows(plan),reissue=new,overlap=cross)


def equal(actual,expected):
    if isinstance(expected,dict):
        require(set(actual)==set(expected),'Fields')
        for k,v in expected.items():
            equal(actual[k],v)
    elif isinstance(expected,list):
        require(len(actual)==len(expected),'Rows')
        for a,b in zip(actual,expected,strict=True):
            equal(a,b)
    elif expected is None or isinstance(expected,str):
        require(actual==expected,'Labels')
    else:
        close(actual,expected,1e-7)


def validate(record):
    check_hashes(record,FILES)
    n = sum(int(p.split('–')[-1])-int(p.split('–')[0])+1
            for z in CATALOG.values() for p in z['used_pages'])
    require(record['archive']==dict(pdf=7,checked_pages=n,source_rows=7,matched_company_rows=7),'Original check')
    equal(record['results'],metrics(PLAN))
    return record['results']


def run(folder,out):
    sig = fingerprints(FILES)
    evidence = check_pages(originals(folder),PLAN)
    results = metrics(PLAN)
    v = dict(sha256_lf=sig,archive=evidence,results=results)
    validate(v)
    tables = {k+'.csv':t for k,t in results.items() if isinstance(t,list)}
    tables['source_ledger.csv'] = [dict(period=k,**dict(zip(PLAN['ledger_fields'],v,strict=True)))
                                    for k,v in PLAN['ledger'].items()]
    return finish(private_directory(out),v,tables)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ('raw','out','fetch'):
        cli.add_argument('--'+opt,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.fetch:
        require(not args.raw and not args.out and not args.publish,'Fresh retrieval only')
        fetch(args.fetch)
        print(check_pages(originals(args.fetch),PLAN))
    else:
        require(bool(args.raw)==bool(args.out) and (not args.publish or args.raw),'Local verification required')
        report = run(args.raw,args.out) if args.raw else read(OUT)
        if args.publish:
            write_json(OUT,report)
        print(validate(report)['comparison'])
