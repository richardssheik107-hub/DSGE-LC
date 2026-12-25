"""Section 334. Read original processor ledgers and keep purchases distinct from arrivals."""
import argparse
from decimal import Decimal as D
from pathlib import Path
import re
import subprocess

from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped,
                     private_directory, read, require, rows, write_json)


REG = ROOT/'references/lc_evidence_emp_rawstock_20261225.json'
PLAN = REG.with_name('lc_evidence_emp_rawstock_plan_20261225.json')
INITIAL = '9bcdfef19bc1a3d64675cf3e2d2d7f665d901246e151fb6b7597d159ba4ec254'
OUT = VERIFY/REG.name
PRE = REG.with_name('lc_evidence_sc_rawstock_20261225.json')
FILES = list(dict.fromkeys([REG, PLAN, PRE, VERIFY/PRE.name, Path(__file__).resolve(),
                            *[ROOT/r['catalogue'] for r in read(REG)['existing'].values()]]))
TABLES = ['rh_vintages.csv','rh_selected.csv','rh_values.csv','rh_suppliers.csv',
          'jl_flows.csv','external_sample.csv']
LOC = dict(rh1='传导检验_20261220/生产线检验/原件/rh1.pdf',
           rh3='传导检验_20261220/生产线检验/原件/rh3.pdf',
           ronghui='机制复核_20261220/存货权利/原件/ronghui.pdf',
           rong23='机制复核_20261220/存货权利/原件/rong23.pdf',
           rh23='供需与库存_20261222/矿盐计价/原件/rh23.pdf')
RH = ['2017','2018','2019','2020','2021H1']
JL = ['2019','2020','2021','2022H1','2022','2023','2024']
U = D('0.005')
M = D('10000')


def registry():
    require(digest(PLAN, True) == INITIAL, 'Initial scope')
    reg = read(REG)
    for k, r in reg['existing'].items():
        ref = read(ROOT/r['catalogue'])['sources'][k]
        require(ref['sha256'] == r['sha256'] and ref['url'] == r['url'], 'Previous issuer link')
    require(set(reg['existing']) == set(LOC) and all(r['status'] == 200 and r['valid']
            if k != 'jd23' else r['status'] == 493 and not r['valid']
            for k,r in reg['downloaded'].items()), 'Private archives')
    return reg


def archives(base, run):
    reg = registry()
    files = {k:base/v for k,v in LOC.items()}
    for k,path in files.items():
        require(digest(path) == reg['existing'][k]['sha256'], 'Issuer '+k)
    src = run/'矿料来源A'
    for k, item in reg['downloaded'].items():
        receipt = src/(k+'.json')
        require(digest(receipt) == item['receipt_sha256'] and
                all(item[field] == value for field,value in read(receipt).items()), 'Receipt '+k)
        if item['valid']:
            path = src/item['file']
            require(digest(path) == item['sha256'] and path.stat().st_size == item['size'], 'File '+k)
            files[k] = path
    # Re-reading older reports is not an additional independent firm.
    for k,folder in [('jl23','第一阶段_产业依据与方程检验/研究复核/补采_企业成本/JL23.pdf'),
                     ('jl25','排产时点_20261220/云母企业核查/原件/jl0630.pdf')]:
        require(digest(base/folder) == digest(files[k]), 'SSE file and earlier archival copy')
    return files


def pages(files):
    result = {}
    reg = read(REG)
    for k in (*LOC, 'jl23', 'jl25'):
        numbers = {**reg['existing'], **reg['downloaded']}[k]['pages']
        lo, hi = min(numbers), max(numbers)
        data = subprocess.check_output(['pdftotext','-layout','-enc','UTF-8','-f',str(lo),
                                        '-l',str(hi),str(files[k]),'-'],stderr=subprocess.DEVNULL)
        chunks = data.decode('utf8').replace('\r','').split('\f')
        require(len(chunks) == hi-lo+2, 'Physical page count')
        result[k] = {i:chunks[i-lo] for i in numbers}
    return result


def compact(text):
    return ''.join(text.split())


def x(n):
    if n == '-':
        return None
    value = D(n.replace(',',''))
    require(value.is_finite() and value >= 0, 'Nonnegative printed field')
    return value


def plain(row):
    return [x(a) for a in row.split()]


def following(z, label, n=4):
    hit = re.search(r'^\s*'+re.escape(label), z, re.M)
    require(hit, 'Header '+label)
    values = (v for v in z[hit.end():].split() if re.fullmatch(r'(?:\d[\d,]*(?:\.\d+)?|-)',v))
    return [x(next(values)) for _ in range(n)]


def status(t, b):
    if b is None:
        return 'unknown'
    if b-U > t+U:
        return 'above'
    if b+U < t-U:
        return 'below'
    return 'touching'


def ledger(begin, acquisition, issue, end):
    gap = begin+acquisition-issue-end
    return gap, abs(gap) <= 4*U


def flows(page, key):
    new = key == 'rh3'
    n = 284 if new else 274
    periods = RH[1:][::-1] if new else RH[:4][::-1]
    main, a, b, buffer = [page[p] for p in (n,n+1,n+2,n+4)]
    require(all(k in compact(main) for k in ('本期采购','本期领用','期初库存','期末库存','单位：吨'))
            and 'α型锂辉石' in compact(a) and '氢氧化锂' in b and
            '未来2-3个月' in compact(buffer) and '每8吨锂精矿' in compact(buffer), 'Ronghui scope')
    if new:
        require('受托加工来' in main and '受托加工部分所使用的锂精矿为受托加工物资' in compact(page[293])
                and '确认为公司向洛克伍德采购的自有锂精矿' in compact(page[294])
                and '起运至交付' in compact(page[289]), 'Client scope and acquisition timing')
    block = [plain(u.split('锂精矿',1)[1]) for u in main.splitlines() if u.strip().startswith('锂精矿 ')]
    require(len(block) == 4 and all(len(z) == 5 for z in block), 'Ore balance lines')
    lc = following(a, '锂精矿投入量')
    oh = following(b, '锂精矿投入量', 4 if new else 3)
    if new:
        for p, amounts in [(440,lc),(441,oh)]:
            require(following(page[p],'锂精矿投入量') == amounts, 'Two uses by destination')
    uses = following(page[500 if new else 478],'当年度生产使用锂精矿')
    purchase = following(buffer, '锂精矿采购量（吨）')
    average = following(buffer, '平均采购量（吨）/次')
    number = plain(next(line for line in buffer.splitlines() if line.strip().startswith('采购次数 ')).split('采购次数')[1])
    own = following(buffer,'期末自有锂精矿结存') if new else [None]*4
    client = following(buffer,'期末受托加工结存量') if new else [None]*4
    total = following(buffer,'合计期末锂精矿结存' if new else '期末公司锂精矿结存')
    plan = following(buffer,'预计未来3个月预计锂盐生产量')
    safety = following(buffer,'锂精矿安全库存（吨）')
    records = []
    for j,t in enumerate(periods):
        start, buy, issued, end, _ = block[j]
        gap, covered = ledger(start,buy,issued,end)
        require(total[j] == end and plan[j]*8 == safety[j] and
                abs(purchase[j]-number[j]*average[j]) <= U*(1+number[j]), 'Printed planning controls')
        if new:
            require(own[j]+(client[j] or 0) == end, 'Attributed inventory')
        # The March report shows no hydroxide row for 2017. Check total independently.
        hydroxide = oh[j] if j < len(oh) else None
        if hydroxide is None:
            require(uses[j] == lc[j], 'No unallocated total in first year')
        process = lc[j]+(hydroxide or 0)
        records.append(dict(issuer='Ronghui',report=key,period=t,source_page=n,opening_t=start,
            purchase_inclusive_t=buy,issues_inclusive_t=issued,closing_t=end,gap_t=gap,closed=covered,
            purchase_table_t=purchase[j],purchases_n=number[j],avg_t=average[j],scope_difference_t=buy-purchase[j],
            owned_t=own[j],customer_t=client[j],customer_dash=new and client[j] is None,
            expected_salts_t=plan[j],reference_t=safety[j],reference_state=status(safety[j],end),
            owned_vs_same_reference=status(safety[j],own[j]),inventory_reference_ratio=end/safety[j],
            owned_reference_ratio=own[j]/safety[j] if new else None,lc_input_t=lc[j],oh_input_t=hydroxide,
            direct_use_t=uses[j],sum_product_inputs_t=process,use_table_difference_t=uses[j]-process,
            issue_minus_products_t=issued-process,substitution_gap_t=start+buy-process-end))
    return records


def selected(vintages, sale):
    a,b = [mapped([z for z in vintages if z['report'] == r],'period') for r in ('rh1','rh3')]
    for t in RH[1:-1]:
        require(all(a[t][k]==b[t][k] for k in ('opening_t','purchase_inclusive_t','issues_inclusive_t',
            'closing_t','reference_t','expected_salts_t','lc_input_t','oh_input_t')), 'Earlier edition overlap')
    chosen = []
    for t in RH:
        r = (b[t] if t in b else a[t]).copy()
        require(not chosen or chosen[-1]['closing_t'] == r['opening_t'], 'Consecutive reporting periods')
        r.update(sale_check_t=sale if t=='2019' else None,
                 unexplained_if_sale_in_issues_t=r['issue_minus_products_t']-sale if t=='2019' else None)
        chosen.append(r)
    return chosen


def later(data):
    # The later inventory detail is an accounting quantity, not verified in-factory material.
    a, b = data['ronghui'], data['rong23']
    require('暂存于南通港且尚未运送至公司仓库的锂精矿' in compact(data['rh23'][238]),
            'Material at port')
    sale = [x(re.search(r'2019年，公司向盛新锂能销售([\d,.]+)吨锂精矿',compact(r[n]))[1])
            for r,n in ((a,54),(b,51))]
    require(sale[0]==sale[1], '2019 sale')
    text = [list(map(x,re.search(r'锂精矿期末结存数量分别为([\d,.]+)吨、([\d,.]+)吨和([\d,.]+)吨',
            compact(r[n])).groups())) for r,n in ((a,209),(b,198))]
    require(text[0]==text[1], 'Other narrative quantities')
    prose = dict(zip(('2019','2020','2021'),text[0],strict=True))
    values, seen = [], {}
    for key, page, years in [('ronghui',121,['2022H1','2021','2020','2019']),
                             ('rong23',117,['2022','2021','2020'])]:
        r = data[key]
        accounting = {}
        for tag in ('原材料','在途物资'):
            line = next(l for l in r[page].splitlines() if re.match(r'^\s*'+tag+r'\s+\d',l))
            accounting[tag] = dict(zip(years,plain(' '.join(line.split()[1::2])),strict=True))
        for j,n in enumerate(range(page,page+len(years)-1)):
            row, = [plain(line.split('锂精矿',1)[1]) for line in r[n].splitlines()
                    if re.match(r'^\s*原材料\s+锂精矿\s+',line)]
            for t,(amount,unit) in zip(years[-j-2:][:2],(row[:2],row[2:]),strict=True):
                raw, transit = (accounting[k][t] for k in ('原材料','在途物资'))
                require(t not in seen or seen[t] == (amount,unit,raw,transit), 'Later table overlap')
                seen[t] = (amount,unit,raw,transit)
                min_value = (amount-U)*(unit-U)/M
                require(min_value <= raw+transit+2*U, 'Book amount against two categories')
                values.append(dict(issuer='Ronghui',report=key,source_page=n,period=t,reported_t=amount,
                    price_cny_t=unit,raw_10k=raw,transit_10k=transit,implied_10k=amount*unit/M,
                    above_raw=min_value>raw+U,narrative_t=prose.get(t),
                    conflict=t in prose and abs(amount-prose[t])>2*U,
                    share_outside_raw_lower_conditional=max(D(0),1-(raw+U)/min_value)))
    return values,sale[0]


def supply(edition):
    pairs = []
    for page, supplier in ((68,'Pilgangoora'),(69,'AMG')):
        z = edition[page]
        require('约定供应数量' in z and '实际采购数量' in z and supplier in z, 'Two named suppliers')
        if page == 69:
            require('按照当年发货数量统计，与入库数量存在时间性差异' in compact(z), 'Do not map to receipts')
        lines = re.findall(r'(202[012])\s*年度\s+([\d,.]+)\s+([\d,.]+)',z)
        require([row[0] for row in lines] == ['2020','2021','2022'], 'Agreement years')
        for t,agreed,reported in lines:
            a,p = x(agreed),x(reported)
            pairs.append(dict(supplier=supplier,year=t,page=page,agreed_t=a,reported_t=p,ratio=p/a,
                              time_basis='shipments' if page==69 else 'no_receipt_clock'))
    return pairs


def direction(lo,hi):
    return 'positive' if lo>0 else 'negative' if hi<0 else 'uncertain'


def net(own, outsourced, buy, sale, use):
    """Conditional on a dash meaning no activity. Units: physical tonnes, not LCE."""
    out = outsourced or D(0)
    base = own+buy-(sale or 0)-use
    half = 2*U*M+U+(U if sale is not None else 0)
    gross_half = half+(U*M if outsourced is not None else 0)
    return dict(net_t=base+out,net_lo=base+out-gross_half,net_hi=base+out+gross_half,
                direction=direction(base+out-gross_half,base+out+gross_half),omit_outsourced_t=base,
                omit_direction=direction(base-half,base+half))


def jiuling(data):
    records = []
    for k,main,price,sale,ts in [('jl23',186,200,186,JL[:4]),('jl25',213,227,214,JL[4:])]:
        z,detail = data[k][main],data[k][price]
        require('单位：万吨' in compact(data[k][main if k=='jl23' else 212]) and
                '单位：吨' in compact(detail), 'Jiuling ore quantities, not monetary value')
        if k=='jl23':
            require('分别为5.65吨、2.40万吨' in compact(z), 'Retain prose unit discrepancy')
        else:
            require('提前备货' in compact(detail) and '受托加工含锂矿石量' in compact(z),
                    'SC startup and distinct tolling direction')
        purchase = plain(next(line for line in detail.splitlines()
                              if line.strip().startswith('锂云母精矿 ')).split('锂云母精矿')[1])[::2]
        sc = (plain(next(line for line in detail.splitlines()
                    if line.strip().startswith('锂辉石精矿 ')).split('锂辉石精矿')[1])[::2]
              if k=='jl25' else [None]*len(ts))
        sale_line = [l for l in data[k][sale].splitlines() if '销量（吨）' in l][1 if k=='jl23' else 0]
        sales = plain(sale_line.split('销量（吨）')[1])
        series = [plain(next(line for line in z.splitlines() if line.strip().startswith('锂云母精矿'+key+' '))
                        .split(key)[1]) for key in ('自主产量','委外加工产量','外购量','销售量','当期生产投入量')]
        for t,own,other,broad,sold,use,b,s,h in zip(ts[::-1],*series,purchase,sales,sc,strict=True):
            require(abs(broad*M-b)<=U*M+U and (s is None)==(sold is None) and
                    (s is None or abs(sold*M-s)<=U*M+U), 'Rounded versus detailed ore tonnes')
            amounts = [own*M, other*M if other is not None else None, b, s, use*M]
            records.append(dict(issuer='Jiuling',report=k,period=t,year_only='H1' not in t,source_page=main,
                mica_self_t=amounts[0],mica_outsourced_t=amounts[1],mica_bought_t=b,mica_sold_t=s,
                mica_input_t=amounts[-1],coarse_purchase_t=broad*M,
                coarse_sale_t=sold*M if sold is not None else None,
                external_sc_t=h,sc_purchase_row=k=='jl25',prose_unit_conflict=t=='2019',**net(*amounts)))
    return [mapped(records,'period')[t] for t in JL]


def survey(base, paths):
    from bs4 import BeautifulSoup
    past = base/'供给扩张_20261225/原料库存A'
    index = past/'原件/msindex.html'
    known = read(PRE)
    require(digest(index)==known['context']['msindex']['sha256'], 'Earlier survey directory')
    urls = {a.get('href') for a in BeautifulSoup(index.read_bytes(),'html.parser').select('a')}
    survey = rows(past/'核验/mysteel.csv',read(VERIFY/PRE.name)['local_sha256']['mysteel.csv'])
    june, = [r for r in survey if r['month']=='2026-06' and r['coverage']=='current']
    data = []
    for n in range(6,12):
        k = 'ms26'+str(n).zfill(2)
        url = read(REG)['downloaded'][k]['url']
        p = BeautifulSoup(paths[k].read_bytes(),'html.parser')
        txt = ''.join(compact(e.get_text()) for e in p.select('#article-content > p'))
        stamp, = re.findall(r'2026-\d\d-\d\d \d\d:\d\d',p.get_text(' ',strip=True))
        require(url in urls and f'2026年{n}月外采矿锂盐厂锂矿库存' in p.title.get_text(strip=True)
                and p.select_one('#article-content'), 'Page month and identity')
        r = dict(month=f'2026-{n:02d}',published=stamp,source=k,scope='no_direct_paragraph',
                 firms=None,average_t=None,aggregate_t=None,change_t=None,check=None)
        if n == 6:
            old = past/'原件/ms2606.html'
            require(digest(old)==known['series'][k]['sha256'] and url==known['series'][k]['url'] and
                    stamp[:10]==june['issued'], 'June archive date')
            body = BeautifulSoup(old.read_bytes(),'html.parser')
            require(txt==''.join(compact(e.get_text()) for e in body.select('#article-content > p')),
                    'June article words unchanged')
            b = re.search(r'(\d+)家外采矿锂盐厂平均锂矿库存为([\d.]+)万吨',txt)
            require(b[1]==june['firms'] and x(b[2])*M==D(june['mean_t']), 'June mean only')
            r.update(firms=int(b[1]), average_t=x(b[2])*M,scope='mean')
        elif txt:
            hit = re.search(r'(\d+)家外采矿锂盐厂锂矿库存为(\d+\.\d)万吨，环比上升(\d+\.\d)万吨',txt)
            require(hit and '在厂' not in txt and '在途' not in txt, 'Undivided survey total')
            r.update(firms=int(hit[1]),aggregate_t=x(hit[2])*M,change_t=x(hit[3])*M,scope='total')
            if data[-1]['scope']=='total' and data[-1]['firms']==r['firms']:
                r['check'] = abs(r['aggregate_t']-data[-1]['aggregate_t']-r['change_t'])<=1500
        data.append(r)
    return data


def summary(v, chosen, late, suppliers, jl, external):
    years = [r for r in jl if r['year_only']]
    val = {r['period']:r for r in late}
    # Later filings and two supplier rows have distinct dates. They do not extend the ledger.
    substitutions = sum(abs(r['substitution_gap_t'])>5*U for r in chosen)
    flips = [r['period'] for r in years if {r['direction'],r['omit_direction']}=={'negative','positive'}]
    printed = sum(r['reported_t'] for r in suppliers if r['year']=='2020')
    main = mapped(chosen,'period')
    compare = abs(printed-main['2020']['purchase_inclusive_t'])>3*U
    mismatch = abs(main['2019']['unexplained_if_sale_in_issues_t'])>4*U
    use_revisions = sum(len({r['direct_use_t'] for r in v if r['period']==t})>1 for t in RH)
    prev,last = years[-2:]
    supply_shift = (last['mica_bought_t']+2*U < prev['mica_bought_t'] and
                    last['mica_outsourced_t']-2*M*U > prev['mica_outsourced_t'] and
                    last['mica_input_t']-2*M*U > prev['mica_input_t'])
    return dict(sha256_lf=fingerprints(FILES),plan_sha256_lf=INITIAL,
        scope='two separate processor disclosures and one aggregate external-ore survey; no estimation',
        processor_periods=dict(Ronghui=RH,Jiuling=JL),monthly_joint_plant_observations=0,
        rh=dict(versions=len(v),ledger_closed=sum(r['closed'] for r in chosen),product_substitution_rejected=substitutions,
            stock_split=sum(r['owned_t'] is not None for r in chosen),
            reference_reversal=sum(r['owned_t'] is not None and r['reference_state']!=r['owned_vs_same_reference'] for r in chosen),
            uses_outside_rounding=sum(abs(r['use_table_difference_t'])>3*U for r in v),
            selected_use_disagreements=sum(abs(r['use_table_difference_t'])>3*U for r in chosen),
            changes_across_vintages=use_revisions,issue_gap_exceeds_sale_precision=mismatch,
            supplier_and_ledger_totals_differ=compare,
            company_inventory_dates=len(val),valuation_above_raw_alone=sum(r['above_raw'] for r in val.values()),
            detail_narrative_conflicts=sum(r['conflict'] for r in val.values()),supplier_rows=len(suppliers),
            supplier_receipts=0,comparable_coverage='2017 to 2020 and 2021H1; later accounting dates audited separately'),
        jl=dict(annual=len(years),additional_half_year=len(jl)-len(years),
            explicit_sc_purchases=sum(r['external_sc_t'] is not None for r in jl),
            positive=sum(r['direction']=='positive' for r in years),negative=sum(r['direction']=='negative' for r in years),
            omit_reversals=len(flips),prose_unit_conflicts=sum(r['prose_unit_conflict'] for r in jl),
            conditional_on_printed_dashes_as_zero=True,latest_supply_shift=supply_shift),
        survey=dict(dates=[r['published'] for r in external],scope=[r['scope'] for r in external],
                    checks=sum(r['check'] is True for r in external),separate_factory_rows_added=0,
                    missing=[r['month'] for r in external if r['scope']=='no_direct_paragraph']))


def build(base, run, out):
    private_directory(out)
    files = archives(base, run)
    data = pages(files)
    v = flows(data['rh1'],'rh1')+flows(data['rh3'],'rh3')
    late, sale = later(data)
    chosen = selected(v,sale)
    suppliers = supply(data['rong23'])
    jl, external = jiuling(data),survey(base,files)
    tables = (v,chosen,late,suppliers,jl,external)
    return finish(out,summary(*tables),dict(zip(TABLES,tables,strict=True)))


def validate(v):
    check_hashes(v, FILES)
    registry()
    require(v['plan_sha256_lf']==INITIAL and v['processor_periods']==dict(Ronghui=RH,Jiuling=JL)
            and v['monthly_joint_plant_observations']==0, 'No monthly manufacturing panel')
    rh = v['rh']
    require(rh['versions']==8 and rh['ledger_closed']==rh['product_substitution_rejected']==5 and
            rh['stock_split']==4 and rh['reference_reversal']==1 and rh['uses_outside_rounding']==1 and
            rh['selected_use_disagreements']==0 and rh['changes_across_vintages']==1 and
            rh['issue_gap_exceeds_sale_precision'] and rh['supplier_and_ledger_totals_differ'] and
            rh['company_inventory_dates']==5 and
            rh['valuation_above_raw_alone']==4 and rh['detail_narrative_conflicts']==1 and
            rh['supplier_rows']==6 and rh['supplier_receipts']==0, 'Corporate audit')
    require(v['jl']==dict(annual=6,additional_half_year=1,explicit_sc_purchases=2,positive=5,negative=1,
                          omit_reversals=2,prose_unit_conflicts=1,conditional_on_printed_dashes_as_zero=True,
                          latest_supply_shift=True),
            'Separate enterprise, periods and ore types')
    a = v['survey']
    require(a['dates']==['2026-07-01 18:56','2026-07-31 17:35','2026-08-31 18:50',
                         '2026-09-30 18:30','2026-10-30 22:12','2026-11-30 17:38'] and
            a['scope']==['mean','total','total']+['no_direct_paragraph']*3 and
            a['checks']==1 and a['separate_factory_rows_added']==0 and
            a['missing']==['2026-09','2026-10','2026-11'], 'No substitution')
    require(set(v['local_sha256'])==set(TABLES) and
            all(re.fullmatch('[a-f0-9]{64}',h) for h in v['local_sha256'].values()), 'Local tables')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','run','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    report = validate(build(args.base,args.run,args.out))
    if args.publish:
        write_json(OUT,report)
    print(report['rh'],report['jl'])
