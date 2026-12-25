"""Section 334: repeat issuer accounting with pdfplumber, decimal and interval checks."""
import argparse
from decimal import Decimal as D
from itertools import product
from pathlib import Path
import re
import unittest

from scripts.lc_evidence import emp_rawstock as m
from scripts.lc_evidence.record import (VERIFY, check_hashes, digest, fingerprints, mapped,
                                        read, require, rows, write_json)


CERT = VERIFY/'lc_evidence_emp_rawstock_audit_20261225.json'
DEPS = [m.OUT,Path(__file__).resolve(),*m.FILES]
HALF = D('0.005')
T = D(10000)


def number(token):
    return D(token.replace(',','')) if token not in ('','-') else None


def line(text, name, offset=0, skip=1):
    j = next(j for j,v in enumerate(text) if v.startswith(name))
    return [number(v) for v in text[j+offset].split()[skip:]]


def extract(base, run):
    import pdfplumber
    reg = read(m.REG)
    result = {}
    for k in (*m.LOC,'jl23','jl25'):
        spec = (reg['existing'] if k in m.LOC else reg['downloaded'])[k]
        path = base/m.LOC[k] if k in m.LOC else run/'矿料来源A'/spec['file']
        require(digest(path)==spec['sha256'],'PDF digest')
        with pdfplumber.open(path,pages=spec['pages']) as pdf:
            result[k] = {p.page_number:p.extract_text().splitlines() for p in pdf.pages}
        require(set(result[k])==set(spec['pages']), 'Filing pages')
    return result


def sign(value,tolerance):
    if value>tolerance:
        return 1
    if value<-tolerance:
        return -1
    return 0


def rh(pages, tables):
    reports = {}
    for k,n,years in [('rh1',274,['2020','2019','2018','2017']),
                      ('rh3',284,['2021H1','2020','2019','2018'])]:
        z = pages[k]
        physical = [[number(k) for k in row.split()[1:5]] for row in z[n]
                    if row.startswith('锂精矿 ') and len(row.split())==6]
        require(len(physical)==4,'Four concentrate rows')
        lc,oh = [line(z[p],'锂精矿投入量 ',skip=2) for p in [n+1,n+2]]
        supply = z[n+4]
        own,customer = [None]*4,[None]*4
        if k=='rh3':
            own = line(supply,'期末自有锂精矿结存',offset=1,skip=0)
            customer = line(supply,'期末受托加工结存量',offset=1,skip=0)
            require(line(z[440],'锂精矿投入量 ',skip=2)==lc and
                    line(z[441],'锂精矿投入量 ',skip=2)==oh,'Second product table')
            total = line(z[500],'当年度生产使用锂精矿（吨）',offset=1,skip=0)
        else:
            total = line(z[478],'当年度生产使用锂精矿（吨）')
        schedule = [line(supply,tag) for tag in
                    ('锂精矿采购量（吨）','采购次数 ','平均采购量（吨）/次','预计未来3个月','锂精矿安全库存（吨）')]
        for j,t in enumerate(years):
            start,buy,issues,end = physical[j]
            purchase,count,average,plan,safety = [r[j] for r in schedule]
            reports[k,t] = dict(opening_t=start,purchase_inclusive_t=buy,issues_inclusive_t=issues,
                closing_t=end,lc_input_t=lc[j],oh_input_t=oh[j] if j<len(oh) else None,
                direct_use_t=total[j],owned_t=own[j],customer_t=customer[j],reference_t=safety,
                expected_salts_t=plan,purchases_n=count,avg_t=average,purchase_table_t=purchase)
            require(plan*8==safety, 'Issuer planning rule')
    for row in tables['rh_vintages.csv']:
        actual = reports[row['report'],row['period']]
        require(all(number(row[k])==v for k,v in actual.items()), 'Independent fields')
    chosen = mapped(tables['rh_selected.csv'],'period')
    with_both, only_lc, changes, own_switch, cross = 0,0,0,0,0
    prior = None
    for t,row in chosen.items():
        r = reports['rh1' if t=='2017' else 'rh3',t]
        require(all(number(row[k])==v for k,v in r.items()), 'Period choice')
        d = r['closing_t']-r['opening_t']
        u = r['purchase_inclusive_t']-r['issues_inclusive_t']
        require(abs(d-u)<=4*HALF, 'Inventory roll-forward')
        state = sign(d,2*HALF)
        one = r['purchase_inclusive_t']-r['lc_input_t']
        both = one-(r['oh_input_t'] or D(0))
        require(r['issues_inclusive_t']-r['lc_input_t']-(r['oh_input_t'] or D(0))>3*HALF,
                'Ledger vs product inputs')
        with_both += sign(both,3*HALF)*state<0
        only_lc += sign(one,2*HALF)*state<0
        if r['owned_t'] is not None:
            own_switch += sign(r['owned_t']-r['reference_t'],2*HALF)*sign(
                r['closing_t']-r['reference_t'],2*HALF)<0
            if prior and prior['owned_t'] is not None:
                changes += 1
                cross += sign(r['owned_t']-prior['owned_t'],2*HALF)*state<0
        if prior:
            require(prior['closing_t']==r['opening_t'],'Inventory handoff')
        prior = r
    check = reports['rh3','2018']
    require(check['customer_t']+check['owned_t']==check['closing_t'],'Split quantity')
    # Intervals vary every displayed field independently; they contain feasible ratios.
    q = check['reference_t']
    limits = {}
    for key in ('owned_t','closing_t'):
        endpoints = [100*(check[key]+a)/(q+b) for a,b in product((-HALF,HALF),repeat=2)]
        limits[key.split('_')[0]+'_pct'] = [round(float(min(endpoints)),4),round(float(max(endpoints)),4)]
    return dict(vintage_periods=len(reports),unique_periods=len(chosen),owned_changes=changes,
                total_vs_owned_direction_reversals=cross,reference_reversals=own_switch,
                both_products_direction_reversals=with_both,carbonate_only_direction_reversals=only_lc,
                same_plan_sensitivity=limits)


def proof(own,other,buy,sold,use):
    """Enumerate the printed-unit corners. Separately let each absent term be nonnegative."""
    # other = delegated concentrator output; sold = concentrate sales to other users.
    terms = [(own,50),(other,50),(buy,HALF),(sold,HALF),(use,50)]
    ranges = [(n-d,n+d) if n is not None else (D(0),) for n,d in terms]
    endpoints,drop = [],[]
    for a,b,c,d,e in product(*ranges):
        endpoints.append(a+b+c-d-e)
        drop.append(a+c-d-e)
    main = 1 if min(endpoints)>0 else -1 if max(endpoints)<0 else 0
    omitted = 1 if min(drop)>0 else -1 if max(drop)<0 else 0
    unknown = main
    if (other is None and main<0) or (sold is None and main>0):
        unknown = 0
    without = 0 if sold is None and omitted>0 else omitted
    return min(endpoints),max(endpoints),main,omitted,unknown,without


def jl(pages, table):
    result = {}
    check = mapped(table,'period')
    for k,source,purchases,sales,years in [
            ('jl23',186,200,186,['2022H1','2021','2020','2019']),
            ('jl25',213,227,214,['2024','2023','2022'])]:
        z = pages[k]
        quantities = [line(z[source],'锂云母精矿'+key+' ') for key in
                      ('自主产量','委外加工产量','外购量','销售量','当期生产投入量')]
        sold = line(z[sales],'锂云母 销量（吨）',skip=2) if k=='jl23' else line(z[sales],'销量（吨）')
        price = line(z[purchases],'锂云母精矿 ')[::2]
        sc = line(z[purchases],'锂辉石精矿 ')[::2] if k=='jl25' else [None]*4
        for j,t in enumerate(years):
            a,b,c,d,e = [row[j]*T if row[j] is not None else None for row in quantities]
            r = check[t]
            fields = ['mica_self_t','mica_outsourced_t','coarse_purchase_t','coarse_sale_t',
                      'mica_input_t','mica_bought_t','mica_sold_t','external_sc_t']
            require([number(r[f]) for f in fields]==[a,b,c,d,e,price[j],sold[j],sc[j]],'Jiuling report')
            low,high,main,no_toll,free,free_no = proof(a,b,price[j],sold[j],e)
            require((number(r['net_lo']),number(r['net_hi']))==(low,high),'Independent endpoints')
            if 'H1' not in t:
                result[t] = (main,no_toll,free,free_no)
    return dict(annual=len(result),omit_flips=sum(a*b<0 for a,b,_,_ in result.values()),
                omit_flips_unknown_dashes=sum(c*d<0 for _,_,c,d in result.values()),
                positive_unknown_dashes=sum(c==1 for _,_,c,_ in result.values()),
                negative_unknown_dashes=sum(c==-1 for _,_,c,_ in result.values()),
                uncertain_unknown_dashes=sum(c==0 for _,_,c,_ in result.values()))


def account(pages,tables):
    checks = {}
    for r in tables['rh_values.csv']:
        k,n,t = r['report'],int(r['source_page']),r['period']
        z = pages[k]
        point = line(z[n],'原材料 锂精矿 ',skip=2)
        v,u = number(r['reported_t']),number(r['price_cny_t'])
        require([v,u] in (point[:2],point[2:]), 'Inventory lines')
        sheet = z[117 if k=='rong23' else 121]
        years = ['2022','2021','2020'] if k=='rong23' else ['2022H1','2021','2020','2019']
        for tag,col in [('原材料 ','raw_10k'),('在途物资 ','transit_10k')]:
            line_items = next(v for v in sheet if v.startswith(tag)).split()[1::2]
            require(number(line_items[years.index(t)])==number(r[col]), 'Accounting category')
        raw = number(r['raw_10k'])
        boxes = [1-(raw+i)*T/((v+j)*(u+k)) for i,j,k in product([-HALF,HALF],repeat=3)]
        checks[t] = min(boxes)>0
        require(checks[t]==(r['above_raw']=='True'),'Insufficient book category')
    for r in tables['rh_suppliers.csv']:
        z = pages['rong23'][int(r['page'])]
        year = r['year']
        item = next(v for v in z if v.startswith(year+'年度 ')).split()[1:3]
        require([number(v) for v in item]==[number(r['agreed_t']),number(r['reported_t'])],
                'Agreement versus explicitly disclosed source quantity')
    return len(checks),sum(checks.values())


def survey(run,table):
    from lxml import html
    reg = read(m.REG)['downloaded']
    for r in table:
        key = r['source']
        file = run/'矿料来源A'/reg[key]['file']
        require(digest(file)==reg[key]['sha256'],'Monthly page integrity')
        tree = html.fromstring(file.read_text(encoding='utf8'))
        text = ''.join(''.join(k.itertext()) for k in tree.xpath('//*[@id="article-content"]/p'))
        require(r['published'] in tree.text_content(),'Displayed date')
        if r['scope']=='no_direct_paragraph':
            require(not text and not r['average_t'] and not r['aggregate_t'],'Missing page')
        else:
            quantity = number(re.search(r'锂矿库存为([\d.]+)万吨',text)[1])*T
            field = 'average_t' if '平均锂矿' in text else 'aggregate_t'
            require(number(r[field])==quantity,'Average vs gross')
    return len(table)


def local(base,run,out):
    v = m.validate(read(m.OUT))
    require(v==read(out/'audit.json'),'Run certificate')
    tables = {k:rows(out/k,h) for k,h in v['local_sha256'].items()}
    z = extract(base,run)
    a,b = account(z,tables)
    return dict(sha256_lf=fingerprints(DEPS),issuer_pdf_pages=sum(map(len,z.values())),
                financial_dates=a,outside_raw_alone=b,monthly_pages=survey(run,tables['external_sample.csv']),
                processor=rh(z,tables),mica=jl(z,tables['jl_flows.csv']))


def validate(v):
    check_hashes(v,DEPS)
    require(v['financial_dates']==5 and v['outside_raw_alone']==4 and v['monthly_pages']==6,
            'Separate financial and survey observations')
    a = v['processor']
    require(a['vintage_periods']==8 and a['unique_periods']==5 and a['owned_changes']==3 and
            a['reference_reversals']==a['total_vs_owned_direction_reversals']==1 and
            a['both_products_direction_reversals']==1 and a['carbonate_only_direction_reversals']==2,
            'Accounting scope changes')
    b = v['mica']
    require(b['annual']==6 and b['omit_flips']==2 and b['omit_flips_unknown_dashes']==1 and
            b['positive_unknown_dashes']==4 and b['uncertain_unknown_dashes']==2 and
            b['negative_unknown_dashes']==0,'Ambiguous dashes')
    return v


class RawStock(unittest.TestCase):
    def test_signed(self):
        m.validate(read(m.OUT))
        validate(read(CERT))

    def test_accounting_tolerance(self):
        cases = [('2.01',True),('2.02',True),('2.03',False)]
        for end,flag in cases:
            self.assertEqual(m.ledger(D(3),D(5),D(6),D(end))[1],flag)
        self.assertEqual(m.status(D(100),None),'unknown')
        self.assertEqual(m.status(D(100),D('100.01')),'touching')

    def test_missing_sale(self):
        x = proof(D(1000),D(500),D(500),None,D(1750))
        self.assertEqual(x[2:],(1,-1,0,-1))
        y = proof(D(1000),None,D(500),D(500),D(1750))
        self.assertEqual(y[2:],(-1,-1,0,-1))

    def test_core_net_vs_corners(self):
        fields = (D(1000),D(500),D(500),D(5),D(1750))
        r = m.net(*fields)
        self.assertEqual(proof(*fields)[:2],(r['net_lo'],r['net_hi']))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--local',nargs=3,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    result = validate(local(*args.local))
    if args.publish:
        write_json(CERT,result)
    elif CERT.exists():
        require(result==read(CERT),'Independent result changed')
    print({k:v for k,v in result.items() if k!='sha256_lf'})
