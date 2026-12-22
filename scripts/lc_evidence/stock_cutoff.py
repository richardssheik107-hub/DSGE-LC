"""Audit weekly LC publication dates, additive route accounting and stock timing."""
import argparse
from datetime import date,timedelta
from pathlib import Path
import re

import numpy as np

from . import pickup_bridge as pb
from .record import (VERIFY,check_hashes,close,digest,doc,fingerprints,finish,intake,
                     mapped,measurement,private_directory,read,require,write_json)

OUT = VERIFY/'lc_evidence_stock_cutoff_20261223.json'
FILES = [*pb.FILES,pb.OUT,doc('measurement'),Path(__file__).resolve()]
SOURCES = [
    dict(file='103332975.html',url='https://news.smm.cn/news/103332975',
         date='2025-05-19',place='notice paragraphs 1 and 2',
         sha256='e560fad4bb80a948855ceb55613d6860e64b37a1e87a8de9e6404cee3c66b6db'),
    dict(file='wk_0505.pdf',url='https://www.wkjyqh.com/ueditor/jsp/upload/file/20250505/1746450790169033623.pdf',
         date='2025-05-05',pages=[1,4,12,24],
         sha256='6b6ef50bb082c4a80345e0c657b916d8529ea32afef73f603d4ae030aab925c2'),
    dict(file='wk_0510.pdf',url='https://www.wkjyqh.com/ueditor/jsp/upload/file/20250510/1746889322190074368.pdf',
         date='2025-05-10',pages=[1,4,12,24],
         sha256='b23dd6b3b9c75e0ad0227b459b4c9be40f88b5ef5682e93b1a0ee9f5397f8913')]
PLAN = dict(first='2024-05',last='2025-09',regular_days=7,shifts=list(range(-3,4)),
            first_issue=[6,8],weekly_stock_tags=['2025-04-30','2025-05-08'],
            inventory_in_reports=['2025-04-30','2025-05-09'],
            interpretation='Conditional alignment. Published stock label need not be count day. '
            'Three named production routes plus nonnegative unassigned remainder. '
            'No inferred transaction cutoff or conversion to sellable stock.',
            tolerance=1.e-7)
t0,t1,t2 = map(date.fromisoformat,('2025-04-24','2025-04-30','2025-05-08'))


def published(folder,home,ms,ws):
    """Verify the notice and two pre-revision publications against the signed book extracts."""
    import pypdfium2 as pdf
    from bs4 import BeautifulSoup
    files = [folder/r['file'] for r in SOURCES]
    for f,r in zip(files,SOURCES,strict=True):
        require(digest(f)==r['sha256'],'Archive '+f.name)
    html = BeautifulSoup(files[0].read_bytes(),'html.parser')
    notice = ''.join(html.get_text().split())
    require(all(x in notice for x in ('2025-05-19','4月25日-4月30日','5月1日至5月8日',
                                      '周度产量、分原料周度产量','均调整为7天产量数据')),
            'Publication windows')
    stocks = mapped(intake(home,'lc_inventory.csv'),'date')
    for i,f in enumerate(files[1:]):
        pages = {}
        with pdf.PdfDocument(f) as document:
            require(len(document)==31,'Original PDF')
            for n in SOURCES[i+1]['pages']:
                page = document[n-1]
                text = page.get_textpage()
                pages[n] = ''.join(text.get_text_bounded().split())
                text.close()
                page.close()
        require(SOURCES[i+1]['date'].replace('-','/') in pages[1],'PDF date')
        period = ('4.25-4.30','5.1-5.8')[i]
        for page in (4,12):
            pair = re.findall(re.escape(period)+r'，SMM国内碳酸锂产量(\d+)吨',pages[page])
            require(len(pair)==1,'Unique quantity')
            close(float(pair[0]),ws[(t1,t2)[i]][-1])
            q = re.findall(r'2025年4月国内碳酸锂产量(\d+)吨',pages[page])
            require(len(q)==1,'Monthly comparison')
            close(float(q[0]),ms['2025-04'][-1])
        stamp = date.fromisoformat(PLAN['inventory_in_reports'][i])
        label = PLAN['weekly_stock_tags'][i]
        inventory = re.findall(f'{stamp.month}月{stamp.day}日，国内碳酸锂周度库存报'+r'(\d+)吨',pages[24])
        require(len(inventory)==1 and 'SMM' in pages[24],'Stock label')
        close(float(inventory[0]),float(stocks[label]['stock_t']))
    return dict(reports=2,matching_week_totals=2,matching_stock_totals=2,
                matching_month_totals=1,stock_labels_equal=[True,False])
WK=['brine_t','mica_t','spodumene_t','total_t']
MN=['lc_output_brine_t','lc_output_lepidolite_t','lc_output_spodumene_t','lc_output_total_t']
IDS=['brine','mica','spodumene','remainder','total']
HALF=np.array([.5,.5,.5,2.,.5])


def values(row,cols):
    x=np.array([float(row[k])for k in cols])
    return np.r_[x[:3],x[-1]-sum(x[:-1]),x[-1]]


def blocks(home):
    ws = {date.fromisoformat(k):values(r,WK) for k,r in
          mapped(intake(home,'weekly_production.csv'),'date').items()}
    mi = mapped(measurement(home,'months_local.csv','计算结果'),'month')
    ms = {m:values(mi[m],MN) for m in pb.pc.SPAN}
    require(all(np.min(x)>0 for x in [*ms.values(),*ws.values()]),'Positive components')
    return ms,ws


def scan(ms,ws,shift=0):
    dates = sorted(ws)
    months0 = list(ms)
    w = [(t+timedelta(days=shift),ws[t]) for l,t in zip(dates,dates[1:]) if (t-l).days==7]
    failures=[]
    for i,left in enumerate(months0):
        for j in range(i,len(months0)):
            part=months0[i:j+1]
            a,b=date.fromisoformat(left+'-01'),pb.end(part[-1])
            qs=sum(ms[m]for m in part)
            reports=[r for t,r in w if a<=t-timedelta(days=6) and t<=b]
            if not reports:
                continue
            gap=sum(reports)-qs-(len(reports)+len(part))*HALF
            for h in np.flatnonzero(gap>0):
                failures.append(dict(source=IDS[h],left=left,right=part[-1],n=len(reports),
                                     minimum=float(gap[h]/qs[h])))
    return failures


def bridge(ms,ws,shift=0,which='joint',holiday='none',constants=False):
    """Minimax relative weekly discrepancy on a nonnegative monthly route ledger."""
    require(holiday in ('none','april','both') and which in [*IDS,'joint'],'Observation set')
    dates=sorted(ws)
    start=date.fromisoformat(next(iter(ms))+'-01')-timedelta(days=1)
    cutoff=pb.end(list(ms)[-1])
    week=[(t+timedelta(days=shift-7),t+timedelta(days=shift),ws[t]) for l,t in zip(dates,dates[1:]) if (t-l).days==7]
    week=[(l,t,w) for l,t,w in week if start<=l and t<=cutoff]
    if holiday!='none':
        require(shift==0,'Original first issue only')
        week.append((t0,t1,ws[t1]))
        if holiday=='both':
            week.append((t1,t2,ws[t2]))
    mm=[(date.fromisoformat(m+'-01')-timedelta(days=1),pb.end(m),row) for m,row in ms.items()]
    knots=sorted({k for l,t,x in week+mm for k in (l,t)})
    n=len(knots)-1
    scale=np.mean([row[-1] for row in ms.values()])
    joint=which=='joint'
    dim=4 if joint else 1
    basis=np.eye(dim*n+1+4*constants)
    data=basis[:dim*n].reshape(dim,n,-1)
    e=basis[-1]
    A,b=[],[]
    for reports,free in [(mm,False),(week,True)]:
        for l,t,x in reports:
            flows=data[:,knots.index(l):knots.index(t)].sum(1)
            cutoffs=[(0,0),(1,1),(2,2),(4,4)] if joint else [(0,IDS.index(which))]
            for j,h in cutoffs:
                y=flows[j] if j<dim else flows.sum(0)
                allow=x[h]*e/scale if free else 0.
                if constants and free:
                    offset=basis[dim*n+(j if j<3 else 3)]
                    A.extend([y-allow-(x[h]+HALF[h])*offset/scale,-y-allow+(x[h]-HALF[h])*offset/scale])
                    b.extend([0.,0.])
                    continue
                A.extend([y-allow,-y-allow])
                b.extend([(x[h]+HALF[h])/scale,(-x[h]+HALF[h])/scale])
    z,gap=pb.solve(e,np.vstack(A),np.array(b))
    return float(max(0.,e@z)),gap



def add_holiday(cal,totals,scale):
    A,b,E,nodes = cal
    constraints,targets = [],[]
    for l,u,amt in zip((t0,t1),(t1,t2),totals,strict=True):
        if amt is None:
            continue
        selector = np.zeros(A.shape[1])
        selector[nodes.index(l):nodes.index(u)] = 1.
        constraints.extend([selector,-selector])
        targets.extend([(amt+.5)/scale,(-amt+.5)/scale])
    return np.vstack([A,*constraints]),np.r_[b,targets],E,nodes


def aligned(ms,ws):
    """Calendar-closed 92-day interval and an independent terminal-month bound."""
    dates = sorted(t for t in ws if t1<t<=date(2025,7,31))
    require(len(dates)==13 and dates==[t2+timedelta(days=7*k) for k in range(13)],
            'May-July dates')
    months0 = ['2025-05','2025-06','2025-07']
    M = sum(ms[m] for m in months0)
    W = sum(ws[t] for t in dates)
    diff = W-M
    close(sum(diff[:-1]),diff[-1])
    # After rounding, a redistribution between the named and residual categories
    # must still make up at least the shortfall in the share of spodumene.
    transfer = (M[2]-1.5)/(M[-1]+1.5)-(W[2]+6.5)/(W[-1]-6.5)
    remainder = W[3]-ws[t2][3]-M[3]-(12+3)*HALF[3]
    wj = sum(ws[t][1] for t in dates[-4:])
    mj = ms['2025-07'][1]
    return dict(days=92,weeks=13,months=3,relative=dict(zip(IDS,(diff/M).tolist(),strict=True)),
                additive_share=dict(zip(IDS,(diff/M[-1]).tolist(),strict=True)),
                transfer_floor=float(transfer),remaining_excess_floor=float(remainder/M[3]),
                total_relaxation=float((W[-1]-M[-1]-8.)/W[-1]),
                mica_relaxation=float((W[1]-M[1]-8.)/W[1]),
                july_floor=float((wj-mj-2.5)/mj),july_relaxation=float((wj-mj-2.5)/wj))


def stock_tests(panel,stocks,volume,errors):
    q,m,_,_,_ = pb.readings(panel,stocks,volume)
    dates = [pb.end(r['month']) for r in panel]
    stats = []
    for offset,tag in [(-1,'earlier'),(0,'label'),(1,'later'),(0,'May9')]:
        stock = {t+timedelta(days=(1 if tag=='May9' and t==t2 else offset)):v
                 for t,v in stocks.items()}
        for variant in ['omit','april','both_soft']:
            soft = .02 if variant=='both_soft' else 0.
            cal = pb.calendar(panel,stock,volume,tolerance=soft,return_nodes=True)
            if variant!='omit':
                cal = add_holiday(cal,[volume[t1],volume[t2] if soft else None],q.mean())
            # Test the original calendar first, separately from any scaled observation.
            A,b,T,_ = cal
            errors.append(pb.solve(T[0],A,b)[1])
            distances = []
            for h in (1,2,3):
                value,gap,_ = pb.delayed(q,m,m,1.,h,cal=cal)
                errors.append(gap)
                distances.append(value)
            short,gap = pb.days(cal,dates,q,m,0,13)
            errors.append(gap)
            stats.append(dict(tag=tag,variant=variant,monthly=distances,at_most_13=short))
    return stats


def evaluate(base,folder):
    pb.validate(read(pb.OUT))
    panel,stocks,volume = pb.load(base)
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    ms,ws = blocks(home)
    for m,row in zip(ms,panel,strict=True):
        require(row['month']==m,'Dates')
        close(ms[m][-1],float(row['book_volume']))
    for t,val in ws.items():
        close(val[-1],volume[t])
    check = published(folder,home,ms,ws)
    cert = aligned(ms,ws)
    detail,errors,trials = [],[],[]
    for shift,holiday in [(s,'none') for s in PLAN['shifts']]+[(0,'april'),(0,'both')]:
        rates = {}
        for name in ('brine','mica','spodumene','total','joint','scales'):
            which = name if name!='scales' else 'joint'
            ratio,gap = bridge(ms,ws,shift,which,holiday,constants=name=='scales')
            errors.append(gap)
            rates[name] = ratio
        counts = {}
        if holiday=='none':
            problems = scan(ms,ws,shift)
            detail.extend(dict(shift=shift,**r) for r in problems)
            counts = {key:sum(x['source']==key for x in problems) for key in IDS}
        trials.append(dict(shift=shift,holiday=holiday,violations=counts,rates=rates))
    stock = stock_tests(panel,stocks,volume,errors)
    out = dict(sha256_lf=fingerprints(FILES),methods=PLAN,archive=SOURCES,
               source_checks=check,closed=cert,trials=trials,stocks=stock,
               solves=len(errors),max_certificate_error=max(errors))
    return out,detail


def validate(v):
    check_hashes(v,FILES)
    prev = pb.validate(read(pb.OUT))
    require(v['methods']==PLAN and v['archive']==SOURCES and
            v['source_checks']==dict(reports=2,matching_week_totals=2,matching_stock_totals=2,
                                     matching_month_totals=1,stock_labels_equal=[True,False]),
            'Publication audit')
    require(v['solves']==114 and 0<=v['max_certificate_error']<PLAN['tolerance'],'Certificates')
    x = v['closed']
    require((x['days'],x['weeks'],x['months'])==(92,13,3) and
            list(x['additive_share'])==list(x['relative'])==IDS,'Full interval')
    close(sum(x['additive_share'][k] for k in IDS[:-1]),x['relative']['total'])
    close(x['additive_share']['total'],x['relative']['total'])
    require(x['relative']['mica']>0>x['relative']['spodumene'] and
            0<x['remaining_excess_floor']<1 and 0<x['transfer_floor']<1 and
            0<x['july_relaxation']<x['july_floor']<1,'Signs and timing')
    scenarios = [(s,'none') for s in PLAN['shifts']]+[(0,'april'),(0,'both')]
    for r,params in zip(v['trials'],scenarios,strict=True):
        require((r['shift'],r['holiday'])==params,'Calendar assignment')
        a = r['rates']
        require(all(0<=z<1 for z in a.values()) and a['joint']+PLAN['tolerance']>=max(a.values()),
                'Independent routes are relaxations')
        if params[1]=='none':
            require(r['violations']['total']==0 and r['violations']['mica']>0,'Inside windows')
    base = v['trials'][3]
    close(base['rates']['mica'],x['july_relaxation'])
    close(v['trials'][-1]['rates']['joint'],x['mica_relaxation'])
    close(v['trials'][-1]['rates']['total'],x['total_relaxation'])
    seconds = [(tag,kind) for tag in ('earlier','label','later','May9')
               for kind in ('omit','april','both_soft')]
    for z,pair in zip(v['stocks'],seconds,strict=True):
        require((z['tag'],z['variant'])==pair and len(z['monthly'])==3
                and min(z['monthly'])>=0 and 0<=z['at_most_13']<1
                and max(np.diff(z['monthly']))<PLAN['tolerance'],'Monthly and daily bounds')
    older = prev['scenarios'][0]['clocks']['calendar']['max_delay_0_to_8']
    for a,b in zip(v['stocks'][3]['monthly'],older[1:4],strict=True):
        close(a,b)
    close(v['stocks'][3]['at_most_13'],prev['day_bounds'][0]['at_most_13'])
    if 'local_sha256' in v:
        require(set(v['local_sha256'])=={'subwindows.csv'} and
                len(v['local_sha256']['subwindows.csv'])==64,'Detail fingerprint')
    return v


def run(base,folder,out):
    dest = private_directory(out)
    v,detail = evaluate(base,folder)
    return finish(dest,validate(v),{'subwindows.csv':detail})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('base','archive','out'):
        parser.add_argument('--'+arg,type=Path)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    if args.base or args.archive or args.out:
        require(args.base and args.archive and args.out,'All three paths')
        result = run(args.base,args.archive,args.out)
        if args.publish:
            write_json(OUT,result)
        elif OUT.exists():
            require(validate(read(OUT))==result,'Local audit differs')
    else:
        require(not args.publish,'Full audit required')
        result = validate(read(OUT))
    print(result['solves'],result['max_certificate_error'])
    print(result['closed'])
    print(result['stocks'][1])
