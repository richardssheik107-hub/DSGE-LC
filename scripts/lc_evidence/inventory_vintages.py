"""Retrospective inventory audit. No fitting. Only aggregate results leave the study folder."""
import argparse
from calendar import monthrange
from datetime import date
from decimal import Decimal as D
from pathlib import Path
import json
import re
from statistics import median

from . import dispatch_round_inputs as monthly, dispatch_week_pair as weekly
from .record import ROOT, digest, mapped, months, read, require, rows

CAT = ROOT / 'data/catalog/20261228_inventory'
BASE = ROOT / 'data/catalog/20261227_supplement/checks.json'
EXPAND = {'2024-11': 'm_q2411', '2025-02': 'm_q2502'}
LABELS = ('08-13', '08-20', '08-27', '09-03', '09-10', '09-17')


def snapshot_text(root):
    from bs4 import BeautifulSoup
    text = {}
    for k, row in mapped(rows(CAT/'sources.csv'), 'id').items():
        require(re.fullmatch(r'[a-z0-9_]+', k), 'Invalid source ID')
        path = root/(k+'.raw')
        require(digest(path) == row['sha256'], 'Changed snapshot: '+k)
        data = path.read_bytes()
        try:
            body = data.decode('utf8')
        except UnicodeDecodeError:
            body = data.decode('gb18030')
        text[k] = re.sub(r'\s+', '', BeautifulSoup(body, 'html.parser').get_text())
    markers = {
        's_may': ['双轨并行', '上游、下游样本覆盖率保持不变'],
        's_old': ['当月下游企业碳酸锂需求量'], 's_first': ['其他环节进行了样本扩充'],
        's_month': ['全环节总计', '历史数据无任何变化'],
        's_sept': ['按实际货权归属', '回溯至2026年4月30日'],
        's_explain': ['调节库存仍不纳入', '四个估算分类'],
        'm_jan': ['中国厂家碳酸锂月度库存'], 'm_feb': ['中国冶炼厂家碳酸锂月度库存'],
        'm_scope': ['含实物仓单', '贸易商库存含代持库存', '贸易商61家'],
        'm_launch': ['207家','代持货物'], 'm_first': ['62家样本贸易商'],
        'm_later': ['62家样本贸易商'], 'm_check': ['代持的库存提货增加'],
        'm819origin': ['代持的库存，本身自有库存增加'],
    }
    for k, words in markers.items():
        require(all(w in text[k] for w in words), 'Method evidence: '+k)
    return text


def pick(text, pattern):
    match = re.search(pattern, text)
    require(match is not None, 'Missing source field: '+pattern)
    return tuple(D(n) for n in match.groups())


def pct(after, before):
    return round(float(100*(after/before-1)), 3)


def bridge(text, smm, steel):
    # Weekly sums, not components. Do not infer a missing level from a delta.
    dual = [
        pick(text['a813'], r'大样本库存总计减少\d+吨至(\d+)吨，小样本库存减少\d+吨至(\d+)吨')[::-1],
        pick(text['a820'], r'8月20日当周碳酸锂大样本库存环比减少\d+吨至(\d+)吨，现货库存降至(\d+)吨')[::-1],
        pick(text['a827'], r'8月27日当周，碳酸锂现货库存降至(\d+)吨，环比减少\d+吨；大样本库存降至(\d+)吨'),
        pick(text['a903'], r'合计(\d+)吨（环比-\d+吨）。碳酸锂大样本库存合计(\d+)吨'),
        pick(text['a910'], r'本周SMM碳酸锂周度库存为(\d+)吨.{0,130}?碳酸锂大样本库存为(\d+)吨'),
        pick(text['a917'], r'大样本库存总计为(\d+)吨，环比前一周减少\d+吨；小样本库存总计为(\d+)吨')[::-1]]
    days = [date.fromisoformat('2026-'+d) for d in LABELS]
    require(all(x.weekday() == 3 for x in days), 'Thursday labels')
    new = [smm[d]['total'] for d in days[2:]]
    require(new[0] == pick(text['b827'], r'2026-08-27(?:\d+-){4}(\d+)-')[0], 'August backcast')
    for n, key, pattern in [(1, 'a903', r'新样本库存合计(\d+)吨'),
                            (2, 'a910', r'货权口径库存.{0,96}?总计(\d+)吨'),
                            (3, 'a917', r'9月17日SMM新口径库存(\d+)吨')]:
        require(pick(text[key], pattern)[0] == new[n], 'Ownership total: '+key)
    require(pick(text['b903'], r'周度库存为(\d+)吨.{0,130}?碳酸锂大样本库存为(\d+)吨') == dual[3],
            'September old definitions')
    for j, key, pattern in [(0,'a820',r'大样本库存环比减少(\d+)吨至\d+吨，现货库存降至\d+吨、环比减少(\d+)吨'),
                            (1,'a827',r'现货库存降至\d+吨，环比减少(\d+)吨；大样本库存降至\d+吨，环比减少(\d+)吨'),
                            (2,'a903',r'合计\d+吨（环比-(\d+)吨）。碳酸锂大样本库存合计\d+吨，周度环比-(\d+)吨'),
                            (4,'a917',r'大样本库存总计为\d+吨，环比前一周减少(\d+)吨；小样本库存总计为\d+吨，环比前一周减少(\d+)吨')]:
        checks = pick(text[key],pattern)
        require(tuple(a-b for a,b in zip(dual[j], dual[j+1])) ==
                (checks[::-1] if j in (0,4) else checks), 'Old total changes: '+key)
    # One secondary report corroborates the inferred total only, not the three sectors.
    reported, fall = pick(text['m819'], r'Mysteel样本仓库库存(\d+)吨，周环比-(\d+)吨')
    delta = pick(text['m819origin'], r'本周碳酸锂总库存去化(\d+)吨')[0]
    require(steel[date(2026,8,12)]['total'] - reported == fall == delta, 'August total check')
    old, wide = zip(*dual)
    metrics = {key:pct(x[1],x[0]) for key,x in
               [('old',old[2:]),('may',wide[2:]),('ownership',new)]}
    metrics['incorrect_splice'] = pct(new[1],wide[2])
    private = [{'label':str(d), 'old_t':o, 'may_t':w, 'ownership_t':None if i<2 else new[i-2],
                'old_source': 'a'+d.strftime('%m%d').lstrip('0')}
               for i,(d,(o,w)) in enumerate(zip(days,dual,strict=True))]
    return dict(dual_weeks=len(dual), triple_weeks=len(new), week_change_pct=metrics,
                ownership_to_may_range=[round(float(f(new[i]/wide[i+2] for i in range(4))),3)
                                        for f in (min,max)],
                mysteel_total_aug19_secondary_confirmed=True), private


def shift(t, k=-1):
    year,m = divmod(int(t[:4])*12+int(t[5:])-1+k, 12)
    return f'{year}-{m+1:02}'


def days(t):
    return monthrange(*map(int,t.split('-')))[1]


def sign(x):
    return int(x>0)-int(x<0)


def coverage(i0,i1,q0,q1,d0=1,d1=1):
    require(min(i0,i1,q0,q1,d0,d1)>0, 'Nonpositive input')
    return sign(i1*d1*q0 - i0*d0*q1)


def count(a):
    return {'up':a.count(1), 'flat':a.count(0), 'down':a.count(-1)}


def paired(a,b):
    require(len(a)==len(b)>0, 'Paired sample')
    return {**weekly.summarize(zip(a,b)), 'both_up':sum(x==y==1 for x,y in zip(a,b))}


def rolling(q,t,lag):
    terms=[shift(t,-j-lag) for j in range(3)]
    if all(m in q for m in terms):
        return sum(q[m] for m in terms), sum(days(m) for m in terms)
    return None


def panel(plans,stocks,dates,use,original):
    q={m:D(r['reported']) for m,r in plans.items()}
    inv={m:D(r['mysteel']) for m,r in stocks.items() if r['mysteel']}
    flags={m for m in dates if 'expanded' in plans[m]['flags']}
    require(flags==set(original)==set(EXPAND), 'Expansion flags')
    result=[]
    for t in dates:
        p=shift(t)
        i0,i=inv[p],inv[t]
        def cov(v0,v):
            return coverage(i0,i,v0,v,days(p),days(t))
        day=cov(q[p],q[t])
        row=dict(month=t,tonnes=sign(i-i0),ratio=coverage(i0,i,q[p],q[t]),daily=day,
                 old_base=cov(q[p],original.get(t,q[t])),expanded=t in flags)
        for lag,key in [(0,'trailing3'),(1,'prior3')]:
            a,b=rolling(q,p,lag),rolling(q,t,lag)
            if a and b:
                row[key]=coverage(i0,i,a[0],b[0],a[1],b[1])
        if p in use and t in use:
            row['use']=cov(use[p],use[t])
        for k in (-1,1):
            # Opposing endpoint rounding, including both reported production steps.
            require(coverage(i0-k*D('.5'), i+k*D('.5'),
                             q[p]+k*D(plans[p]['actual_half']),q[t]-k*D(plans[t]['actual_half']),
                             days(p),days(t))==day,'Rounding-sensitive day sign: '+t)
        result.append(row)
    groups={}
    for key in ['tonnes','ratio','daily','old_base','trailing3','prior3','use']:
        sample=[r for r in result if key in r]
        groups[key]=dict(n=len(sample),all=count([r[key] for r in sample]),
                         when_tonnes_up=count([r[key] for r in sample if r['tonnes']==1]))
    # Exclude flows into the known new panels, then both sides as an extra guard.
    for key,drop in [('no_entry',flags),('neither_endpoint',flags|{shift(t,1) for t in flags})]:
        sample=[r for r in result if r['month'] not in drop]
        groups[key]=dict(n=len(sample),when_tonnes_up=count([r['daily'] for r in sample if r['tonnes']==1]))
    for key,subset in [('year_on_year',dates),('after_feb_2025',[t for t in dates if shift(t,-12)>'2025-02'])]:
        ms=[t for t in subset if shift(t,-12) in q and shift(t,-12) in inv]
        def compare(t):
            p=shift(t,-12)
            return (q[t]*days(p)/(q[p]*days(t)),inv[t]/inv[p],
                    (inv[t]*days(t)*q[p])/(inv[p]*days(p)*q[t]))
        changes=[compare(t) for t in ms]
        groups[key]=dict(n=len(ms), **{k:dict(up=sum(v>1 for v in x),down=sum(v<1 for v in x),
                                         median_pct=pct(median(x),D(1)))
                             for k,x in zip(('daily_output','stock','coverage'),zip(*changes),strict=True)})
    return groups,result


def cross_check(plans,stocks,dates):
    matched=[m for m in dates if stocks[m]['smm'] and stocks[shift(m)]['smm']]
    require(len(matched)==13 and matched[-1]=='2025-09', 'Original week labels only')
    def stats(ms):
        pairs=[]
        for t in ms:
            p=shift(t)
            out=[]
            for field in ['mysteel','smm']:
                i0,i=[D(stocks[d][field]) for d in (p,t)]
                q0,q=[D(plans[d]['reported']) if field=='mysteel' else
                      D(stocks[d]['q'])+D(stocks[d]['recycle']) for d in (p,t)]
                out.append((sign(i-i0), coverage(i0,i,q0,q),
                            coverage(i0,i,q0,q,days(p),days(t))))
            pairs.append(out)
        def score(n):
            return paired([x[n] for x,y in pairs],[y[n] for x,y in pairs])
        return dict(n=len(ms),tonnes=score(0),ratio=score(1),daily=score(2))
    return {'overlap':stats(matched),'prior_window':stats(matched[:-1]),
            'no_entry':stats([m for m in matched if m not in EXPAND])}


def weekly_check(steel,smm,back):
    stats,_=weekly.windows(steel,smm,back,False)
    # Changes in upstream shares address composition, not tonnes of custody.
    days={t for t in steel if t+weekly.DAY in smm and t+weekly.DAY not in back}
    pairs=sorted(t for t in days if t-weekly.WEEK in days)
    def share(x,t):
        return coverage(x[t-weekly.WEEK]['upstream'],x[t]['upstream'],
                        x[t-weekly.WEEK]['total'],x[t]['total'])
    def check(when):
        a,b=[share(steel,t) for t in when],[share(smm,t+weekly.DAY) for t in when]
        signs=[[weekly.directions(x,t+lag) for t in when]
               for x,lag in ((steel,weekly.DAY*0),(smm,weekly.DAY))]
        return dict(n=len(when),upstream_share=paired(a,b),
                    total_down=[sum(v['total']<0 for v in group) for group in signs],
                    upstream_up_while_total_down=[
                        sum(v['total']<0 and v['upstream']>0 for v in group) for group in signs],
                    upstream=paired(*[[v['upstream'] for v in group] for group in signs]))
    # Remove both differences using the index-only issue, not just one.
    weak=date(2026,9,9)
    return dict(signs=stats['same_week_all'],all=check(pairs),
                without_index=check([t for t in pairs if weak not in (t,t-weekly.WEEK)]))


RECEIPT = ROOT/'docs/validation/lc_evidence_survey_review_20261227.json'


def benchmark(inv,rates,targets):
    """Unit elasticity of inventory to daily production vs a flat inventory level."""
    from math import log
    losses=[]
    for t in targets:
        p=shift(t)
        if t not in rates or p not in rates:
            continue
        actual=log(inv[t]/inv[p])
        scale=log(rates[t]/rates[p])
        losses.append((abs(actual),abs(actual-scale)))
    n=len(losses)
    require(n>1, 'Not enough adjacent observations')
    base,alt=map(sum,zip(*losses))
    return dict(n=n,mae_flat=round(base/n,6),mae_scale=round(alt/n,6),
                wins=sum(a>b for a,b in losses),ties=sum(a==b for a,b in losses),
                leave_one_out_wins=sum(alt-b<base-a for a,b in losses))


def expansion(study,plans,stocks,targets):
    endpoint=read(RECEIPT)['files']
    def load(name):
        key='10_surveys/'+name+'.csv'
        def load_one(v):
            return rows(study/'数据归档_20261227'/('归档'+v)/key,endpoint[key])
        a=load_one('A')
        require(a==load_one('B'),'Mismatched releases')
        return mapped(a,'统计月')
    extra=months('2026-07','2026-11')
    plant,output=load('冶炼厂月库存'),load('碳酸锂产量与排产')
    q={m:D(r['reported']) for m,r in plans.items()}
    inv={m:D(r['mysteel']) for m,r in stocks.items() if r['mysteel']}
    for t in ['2026-06',*extra]:
        require('正文' in plant[t]['证据'] and '正文' in output[t]['证据'] and
                q[t]==D(output[t]['调研产量吨']) and
                inv.setdefault(t,D(plant[t]['数量吨']))==D(plant[t]['数量吨']), 'Survey link: '+t)
    scales={'daily':{t:x/days(t) for t,x in q.items()}}
    for lag,tag in enumerate(('trailing3','prior3')):
        scales[tag]={t:a[0]/a[1] for t in q if (a:=rolling(q,t,lag))}
    def compare(ms):
        return {tag:benchmark(inv,rate,ms) for tag,rate in scales.items()}
    common=[t for t in targets if all(t in v and shift(t) in v for v in scales.values())]
    new_directions=[coverage(inv[shift(t)],inv[t],q[shift(t)],q[t],days(shift(t)),days(t)) for t in extra]
    return dict(core=compare(targets),common=compare(common),later=compare(extra),
                later_tonnes=count([sign(inv[t]-inv[shift(t)]) for t in extra]),
                later_days=count(new_directions))


def check_example(text,plans,stocks,use):
    for t in ('2025-10','2025-11'):
        tag=t.replace('-','')[-4:]
        i=pick(text['i'+tag],r'冶炼厂家碳酸锂月度库存量为(\d+)吨')[0]
        q=pick(text['q'+tag],r'调研产量为([\d.]+)万吨')[0]*10000
        u=pick(text['u'+tag],r'中国碳酸锂月度耗用量为(\d+)吨')[0]
        require((i,q,u)==(D(stocks[t]['mysteel']), D(plans[t]['reported']), use[t]), 'Re-read '+t)


def consensus(records):
    keys=['daily','trailing3','prior3','use']
    outcomes={}
    for n in (2,3,4):
        matches=[r for r in records if r['tonnes']==1 and all(k in r for k in keys[:n])]
        outcomes['+'.join(keys[:n])]=dict(n=len(matches),all_down=sum(
            all(r[k]<0 for k in keys[:n]) for r in matches))
    return outcomes



def calculate(study,raw):
    book=read(monthly.signed.BOOK)
    dates=[m for m in months(*book['months']) if m!=book['exclude']]
    a,b=[monthly.levels(study, v, dates) for v in ('A','B')]
    require(a==b, 'Two archive reads differ')
    plans,stocks=monthly.signed.sources(study,'A')
    text=snapshot_text(raw)
    original={m:pick(text[k], r'原样本.{0,22}?为([\d.]+)[万w]吨')[0]*10000
              for m,k in EXPAND.items()}
    def table(name):
        path=study/'Agent/公开数据补采_20261227'/name
        require(digest(path,lf=True)==read(BASE)['input_sha256_lf'][name], 'Input hash: '+name)
        return rows(path)
    use={r['date']:D(r['value']) for f in ('prior','data') for r in table(f'05_use/{f}.csv')
         if r['quality']=='strict'}
    steel,_=weekly.levels(table('04_steel/data.csv'),'mysteel')
    smm,back=weekly.levels(table('03_smm/data.csv'),'smm')
    summary,private=bridge(text,smm,steel)
    check_example(text,plans,stocks,use)
    groups,flags=panel(plans,stocks,dates,use,original)
    return (dict(scale_benchmark=expansion(study,plans,stocks,dates),consensus=consensus(flags),
                 weekly_bridge=summary,monthly=groups,agreement=cross_check(plans,stocks,dates),
                 weekly_comparison=weekly_check(steel,smm,back),
                 sha256_lf={str(p.relative_to(ROOT).as_posix()):digest(p,lf=True) for p in
                            (CAT/'sources.csv',BASE,RECEIPT,monthly.signed.PLAN,monthly.signed.STOCK,
                             monthly.signed.BOOK,Path(__file__).resolve(),Path(weekly.__file__).resolve(),
                             Path(monthly.__file__).resolve(),Path(monthly.signed.__file__).resolve())}),
            {'smm_versions':private,'monthly_flags':flags,'original_panel_t':original})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--snapshots',type=Path,required=True)
    p.add_argument('--private',type=Path,help='New output directory outside the repository')
    args=p.parse_args()
    report,details=calculate(args.study,args.snapshots)
    def encode(x):
        return json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True,default=str)+'\n'
    if args.private:
        dest=args.private.resolve()
        require(not dest.is_relative_to(ROOT.resolve()), 'Private output must be outside repository')
        dest.mkdir(exist_ok=False)
        for k,x in [('summary',report),('details',details)]:
            (dest/(k+'.json')).write_text(encode(x),encoding='utf8',newline='\n')
    else:
        require(report==read(CAT/'summary.json'),'Changed result')
        print('Inventory archive and aggregate results match.')


if __name__=='__main__':
    main()
