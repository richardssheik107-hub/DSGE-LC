"""Retrospective linkage of actual procurement contracts, filing status and market clocks."""
import argparse
import calendar
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
import re
from statistics import mean

from . import outlook
from .record import (ROOT, VERIFY, check_hashes, close, digest, doc, finish, fingerprints,
                     mapped, measurement, months, private_directory, read, require, rows, write_json)

REF = ROOT/'references/lc_evidence_order_timing_20261220.json'
OUT = VERIFY/'lc_evidence_order_timing_20261220.json'
FILES = [Path(__file__).resolve(), REF, doc('measurement'), outlook.OUT,
         ROOT/'references/lc_evidence_inputs_20261216.json']
SPEC = read(REF)
# Each snapshot has its own cutoff and materiality standard. No joining on row number.
TABLES = {'sy1':('2021-12-31',3500,[(343,1,19),(344,20,44),(345,45,46)]),
          'sy2':('2022-06-30',10000,[(367,1,22),(368,23,35)])}
PAT = re.compile(r'(\d+)([^\d]+?)(湖南裕能、广西裕能|湖南裕能|四川裕能|贵州裕能|云南裕能)'
                 r'碳酸锂(框架合同|[\d,]+\.\d{2}|[\d,]+万美元)(20\d\d)年(\d+)月(已完成|履行中)')


def parse_page(text,version,page,start,end):
    result = []
    for m in PAT.finditer(text):
        row,seller,buyer,amount,y,mo,status = m.groups()
        # Two supplier names split by the printed page break.
        seller = {'江西金辉锂业有':'江西金辉锂业有限公司',
                  '江苏春实能源有':'江苏春实能源有限公司'}.get(seller,seller)
        currency = 'framework' if amount=='框架合同' else 'USD' if '美元' in amount else 'CNY'
        value = None if currency=='framework' else float(amount.removesuffix('万美元').replace(',',''))
        period = f'{y}-{int(mo):02d}'
        cutoff,threshold,_ = TABLES[version]
        require(period<=cutoff[:7] and (currency!='CNY' or value>=threshold),'Contract header')
        result.append(dict(source=version,page=page,row=int(row),cutoff=cutoff,seller=seller,
            buyer=buyer,signed=period,currency=currency,amount_10k=value,status=status))
    require([z['row'] for z in result]==list(range(start,end+1)),f'Incomplete page {page}')
    return result


def verify_originals(base,raw):
    import pypdfium2 as pdf
    tables = []
    for k,source in SPEC['files'].items():
        path = raw/(k+'.pdf') if k!='YN_2022' else (
            base/'第一阶段_产业依据与方程检验/研究复核/实证准备_20261216/30_耗用与采购原件/YN_2022.pdf')
        require(path.stat().st_size==source['bytes'] and digest(path)==source['sha256'],'Source '+k)
        with pdf.PdfDocument(path) as f:
            for pg,phrases in source['pdf_checks'].items():
                page = f[int(pg)-1]
                t = re.sub(r'\s','',page.get_textpage().get_text_bounded())
                require(all(p in t for p in phrases),f'Check {k} p{pg}')
                if k in TABLES:
                    entry = next(z for z in TABLES[k][2] if z[0]==int(pg))
                    tables.extend(parse_page(t,k,*entry))
    return tables


def identity(z):
    return tuple(z[k] for k in ['seller','buyer','signed','currency','amount_10k'])


def reconcile(tables):
    active,excluded,history = {},Counter(),[]
    fixed = SPEC['fixed_t_by_sy1_row']
    for z in tables:
        # Exclude candidate matches to frameworks in the second-round reply, even
        # when the issuer also puts an amount against them in the prospectus.
        if z['signed']<'2020-01':
            excluded['earlier']+=1
        elif z['currency']=='framework':
            excluded['explicit_framework']+=1
        elif z['source']=='sy1' and z['row'] in (25,26,45):
            excluded['framework_overlap_unresolved']+=1
        else:
            key = identity(z)
            old = active.get(key)
            if old:
                require(old['source']!=z['source'],'Duplicate within filing')
                history.append(dict(seller=z['seller'],amount=z['amount_10k'],before=old['status'],
                                    after=z['status'],first=old['row'],last=z['row']))
                excluded['repeat']+=1
            active[key] = z
    c = [dict(**z,tonnes=fixed[str(z['row'])],unit_cny=z['amount_10k']*10000/fixed[str(z['row'])])
         for z in active.values() if z['source']=='sy1' and str(z['row']) in fixed]
    c.sort(key=lambda x:x['signed'])
    require(len(c)==6 and sum(x['tonnes'] for x in c)==9500 and
            sum(x['amount_10k'] for x in c)==35310 and all(x['signed'][:4]=='2020' for x in c),'Fixed amounts')
    # A second table identifies these six by seller, buyer, period, and face
    # amount, not by annual gross volumes or an assumed FIFO convention.
    for x in c:
        seller,buyer,period,face=SPEC['fixed_checks'][str(x['row'])]
        require(identity(x)==(seller,buyer,period,'CNY',face),'Independent match')
    # Never allocate a receipt, including balancing differences, to a named lot.
    year = [dict(**z,fixed_share=z['fixed_t']/z['actual_t'],
                 market_gap_per_fixed_t=z['repricing_wan']*10000/z['fixed_t'])
            for z in SPEC['receipt_summary']]
    receipts = sum(z['fixed_t'] for z in year)
    stats = dict(rows=len(tables),excluded=dict(excluded),retained=len(active),overlap=history,
                 currency=dict(Counter(x['currency'] for x in active.values())),
                 receipts=receipts,face_less_receipts=sum(x['tonnes'] for x in c)-receipts,
                 receipts_2021_fraction=year[1]['fixed_t']/receipts,
                 annual=year,contracts=c,active_count={})
    for tag in TABLES:
        for y in [2020,2021,2022]:
            batch = [z for z in tables if z['source']==tag and int(z['signed'][:4])==y and
                     identity(z) in active]
            if batch:
                stats['active_count'][f'{tag}_{y}'] = dict(rows=len(batch),
                    pending=sum(z['status']=='履行中' for z in batch),
                    past_sign_month=sum(z['status']=='履行中' and
                        z['signed']<z['cutoff'][:7] for z in batch))
    return stats,list(active.values())


def signing_span(t):
    if len(t)==10:
        return t,t
    n=calendar.monthrange(int(t[:4]),int(t[5:]))[1]
    return t+'-01',f'{t}-{n:02d}'


def returns(data,stamp,width=5):
    """Omit the entire unresolved date interval and do not shorten partial windows."""
    require(width>0,'Positive comparison width')
    a,b=signing_span(stamp)
    before=[t for t in data if t[0]<a][-width:]
    after=[t for t in data if t[0]>b][:width]
    def endpoints(v):
        return ('|'.join(t[0] for t in v),mean(t[1] for t in v) if len(v)==width else None)
    p0,x=endpoints(before)
    p1,y=endpoints(after)
    return dict(before=p0,after=p1,avg_before=x,avg_after=y,
                change_pct=100*(y/x-1) if x is not None and y is not None else None)


def uncertain_window(data,stamp):
    """A pooled bracketing comparison need not be possible on any exact day."""
    a,b=map(date.fromisoformat,signing_span(stamp))
    trials=[returns(data,(a+timedelta(days=i)).isoformat())['change_pct']
            for i in range((b-a).days+1)]
    values=[x for x in trials if x is not None]
    return dict(possible_dates=len(trials),full_dates=len(values),low_exact_pct=min(values,default=None),
                high_exact_pct=max(values,default=None))


def visible(timestamp,stamp):
    if not timestamp:
        return 'unavailable'
    a,b=signing_span(stamp)
    d=timestamp[:10]
    return 'earlier' if d<a else 'later' if d>b else 'unresolved'


def events(c):
    for x in c:
        yield 'YN'+str(x['row']),'sign',x['signed'],'y2022'
    for k in ['sy0','sy1','y2022','sy2']:
        yield k,'archive',SPEC['files'][k]['archive_date'],k
    for t in months('2020-08','2021-02'):
        yield 'YN2','dispatch_span',t,'sy0'
    for x in SPEC['other']:
        k,src=x['case'],x['source']
        yield k,'archive',SPEC['files'][src]['archive_date'],src
        for key in ('signed','ordered','due','repriced','delivered'):
            if key in x:
                yield k,key,x[key],src
        for t in x.get('sales_wan_t',{}):
            yield k,'sales_month',t,src
        for t in x.get('processed_feed_dates',[]):
            yield k,'to_processor',t,src
    yield 'TQ_DF','seller_archive','2022-06-25','1213820262'


def comparison(base,c):
    home=base/'第一阶段_产业依据与方程检验/研究复核'
    daily=[(z['date'],float(z['P'])) for z in measurement(home,'daily_local.csv','计算结果') if z['P']]
    require([a for a,_ in daily]==sorted(set(a for a,_ in daily)) and min(b for _,b in daily)>0,'Quote dates')
    panel=mapped(measurement(home,'months_local.csv','计算结果'),'month')
    audit=read(outlook.OUT)
    outlook.validate(audit)
    path=base/'生产决策_20261220/产量预期/核算/clock.csv'
    clock=mapped(rows(path,audit['local_sha256']['clock.csv']),'month')
    dates=months('2020-01','2025-09')
    require(list(panel)==dates and list(clock)==outlook.DATES,'Calendar')
    series=[]
    for k,what,t,src in events(c):
        m=t[:7]
        survey=clock.get(m,{})
        num=bool(survey.get('low',''))
        q=float(panel[m]['Q'])
        p=float(panel[m]['P'])
        position=dates.index(m)
        prior=float(panel[dates[position-1]]['Q']) if position>0 else None
        pub=SPEC['files'][src]['archive_date']
        item=dict(case=k,event=what,stamp=t,source=src,archive=pub,quote_unit='CNY/t',
             output_t=q,spot_month=p,book_pct=100*(q/prior-1) if prior else None,
             plan_time=survey.get('reported') if num else None,plan_low_pct=survey.get('low') if num else None,
             plan_high_pct=survey.get('high') if num else None,
             plan_seen=visible(survey.get('reported') if num else None,t),
             outcome_time=survey.get('release'),first_pct=survey.get('actual_pct'),
             outcome_seen=visible(survey.get('release'),t),**returns(daily,t),
             **uncertain_window(daily,t),change_1=returns(daily,t,1)['change_pct'],
             change_10=returns(daily,t,10)['change_pct'])
        series.append(item)
    return series,panel,daily


def archive_panel(linked,panel,daily):
    """The materiality filter censors both nonappearances and cross-vintage comparisons."""
    table=[]
    stats={}
    dates=list(panel)
    for z in linked:
        t=z['signed']
        i=dates.index(t)
        m=dates[i+1]
        item=dict(**z,archive_month=SPEC['files'][z['source']]['archive_date'],
                  spot_sign=float(panel[t]['P']),output_sign=float(panel[t]['Q']),
                  spot_next=float(panel[m]['P']),output_next=float(panel[m]['Q']),
                  **returns(daily,t))
        table.append(item)
    for yr in ('2020','2021','2022'):
        local=[z for z in table if z['signed'][:4]==yr]
        common=[z for z in local if z['currency']=='CNY' and z['amount_10k']>=10000]
        stats[yr]=dict(retained=len(local),months=len(set(z['signed'] for z in local)),
                       at_100m=len(common),common_months=len(set(z['signed'] for z in common)))
    return table,stats


def describe(series,panel):
    def event(k,kind):
        return next(z for z in series if z['case']==k and z['event']==kind)
    def change(i,j,key):
        return 100*(float(panel[j][key])/float(panel[i][key])-1)
    for m,value in [('2020-07',4.),('2020-09',4.01),('2021-02',7.47)]:
        close(float(panel[m]['P'])/10000,value,.005)
    shipment=[z for z in series if z['event']=='dispatch_span']
    require(len(shipment)==7,'Shipment window')
    summary=dict(first_to_last={k:change('2020-08','2021-02',k) for k in ('P','Q')},
        sign_to_last={k:change('2020-07','2021-02',k) for k in ('P','Q')},
        price_checks=3,distinct_sign_months=len(set(z['stamp'] for z in series if z['event']=='sign')),
        observed_fixed_sign_events=sum(z['event']=='sign' and z['change_pct'] is not None for z in series),
        archive_vs_transaction={},movements={})
    for k,kind in [('XXD','signed'),('YH','signed'),('TQ_DF','signed'),('WK','ordered'),('TL','signed')]:
        x,y=event(k,kind),event(k,'archive')
        summary['archive_vs_transaction'][k]=dict(transaction=x['change_pct'],archive=y['change_pct'],
            transaction_1=x['change_1'],transaction_10=x['change_10'],
            archive_1=y['change_1'],archive_10=y['change_10'],
            low_exact_pct=x['low_exact_pct'],high_exact_pct=x['high_exact_pct'],
            plan_at_transaction=x['plan_seen'],plan_at_archive=y['plan_seen'])
    for k,kind in [('XXD','signed'),('WK','due'),('YH','signed'),('TL','due')]:
        z=event(k,kind)
        if z['plan_low_pct'] is not None:
            low,high,actual=map(float,(z['plan_low_pct'],z['plan_high_pct'],z['first_pct']))
            summary['movements'][k]=dict(plan_seen=z['plan_seen'],release_seen=z['outcome_seen'],
                opposed=high<0<actual or low>0>actual,book_first_gap_pp=z['book_pct']-actual)
    return summary


def validate(v):
    check_hashes(v,FILES)
    require(v['version']==SPEC['version'] and v['event_rows']==36,'Design')
    z=v['procurement']
    require(z['rows']==81 and z['retained']+sum(z['excluded'].values())==81 and
            z['excluded']==dict(earlier=2,explicit_framework=1,framework_overlap_unresolved=3,repeat=2)
            and z['currency']==dict(CNY=72,USD=1),'Panel')
    require([(x['first'],x['last'],x['before'],x['after']) for x in z['overlap']]==
            [(39,1,'已完成','已完成'),(42,2,'履行中','已完成')],'Snapshot transition')
    require(len(z['contracts'])==6 and [x['row'] for x in z['contracts'] if x['status']=='履行中']==[1] and
            sum(x['tonnes'] for x in z['contracts'])==9500 and
            sum(x['amount_10k'] for x in z['contracts'])==35310,'Contracts')
    for x in z['contracts']:
        close(x['tonnes']*x['unit_cny']/10000,x['amount_10k'])
        seller,buyer,stamp,face=SPEC['fixed_checks'][str(x['row'])]
        require(identity(x)==(seller,buyer,stamp,'CNY',face)
                and SPEC['fixed_t_by_sy1_row'][str(x['row'])]==x['tonnes'],'Face crosscheck')
    for i,x in enumerate(z['annual']):
        a=SPEC['receipt_summary'][i]
        require(all(a[k]==x[k] for k in a),'Receipt values')
        close(x['fixed_share'],a['fixed_t']/a['actual_t'])
        close(x['market_gap_per_fixed_t'],a['repricing_wan']*10000/a['fixed_t'])
    require([v['materiality'][y]['at_100m'] for y in ('2020','2021','2022')]==[0,2,32],
            'Common size threshold')
    close(z['receipts'],8511)
    close(z['face_less_receipts'],989)
    close(z['receipts_2021_fraction'],2040.7/8511)
    t=v['timing']
    for case in t['archive_vs_transaction'].values():
        require(case['low_exact_pct']<=case['high_exact_pct'],'Timing interval')
    require(t['observed_fixed_sign_events']==5 and t['distinct_sign_months']==5 and
            t['price_checks']==3 and t['first_to_last']['P']>0>t['first_to_last']['Q'] and
            t['archive_vs_transaction']['WK']['plan_at_transaction']=='unresolved' and
            t['archive_vs_transaction']['YH']['plan_at_transaction']=='earlier' and
            t['archive_vs_transaction']['XXD']['plan_at_transaction']=='later' and
            all(t['movements'][k]['opposed'] for k in ['XXD','WK']),'Observation timing')
    require(set(v['local_sha256'])=={'filings.csv','linked.csv','events.csv'} and
            all(re.fullmatch('[0-9a-f]{64}',q) for q in v['local_sha256'].values()),'Local hashes')


def run(base,raw,out):
    tables=verify_originals(base,raw)
    z,linked=reconcile(tables)
    events_panel,panel,daily=comparison(base,z['contracts'])
    linked,materiality=archive_panel(linked,panel,daily)
    report=dict(version=SPEC['version'],sha256_lf=fingerprints(FILES),procurement=z,
                timing=describe(events_panel,panel),event_rows=len(events_panel),materiality=materiality)
    d=private_directory(out)
    result=finish(d,report,{'filings.csv':tables,'linked.csv':linked,'events.csv':events_panel})
    validate(result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--raw',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--record',action='store_true')
    args=p.parse_args()
    if args.base:
        base=args.base
        lab=base/'订单与货权_20261220/订单时点'
        v=run(base,args.raw or lab/'原件',args.out or lab/'核算')
        if args.record:
            write_json(OUT,v)
        else:
            require(v==read(OUT),'Independent run differs')
    else:
        require(not(args.record or args.out or args.raw),'Provide --base')
        validate(read(OUT))
    print('Order timing checks passed')
