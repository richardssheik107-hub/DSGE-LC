"""#444. Prior LFP plans and four separate LC refiner-stock clocks. Local archives only."""
import argparse
import re
from calendar import monthrange
from datetime import date,datetime,timedelta
from decimal import Decimal as D
from pathlib import Path

from . import emp_steel_timing as clock, live_predemand as bridge
from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,finish,mapped,months,
                     private_directory,read,require,rows,write_json)

DOC = ROOT/'references/lc_evidence_live_lfp_stock_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
TARGETS = months(*P['targets'])
SHORT = months(*P['common'])
CALENDAR = months(*P['stock_calendar'])
material = bridge.src
timing = clock.src
late = timing.ev
follow = late.steel
early = follow.se
shift = timing.shift
FILES = list(dict.fromkeys([*bridge.FILES,bridge.OUT,*clock.FILES,clock.OUT,
                            *follow.FILES,follow.OUT,early.OUT,DOC,Path(__file__).resolve()]))


def signed(gap,radius):
    require(radius>=0,'Nonnegative resolution')
    return int(gap>radius)-int(gap< -radius)


def indicators(t,prior,half0,plan,half1):
    """Use only the two displayed numbers in the earlier article."""
    x,u,y,v = map(D,(prior,half0,plan,half1))
    require(x>u>0 and y>v>0,'Positive amounts')
    n0,n1 = [monthrange(*map(int,z.split('-')))[1] for z in (shift(t,-1),t)]
    return dict(monthly=signed(y-x,v+u),per_day=signed(y*n0-x*n1,v*n0+u*n1))


def check_sources():
    bridge.validate(read(bridge.OUT))
    for mod in (clock,material,late,follow,early):
        check_hashes(read(mod.OUT),mod.FILES)
    require(timing.LFP==TARGETS==months('2026-02','2026-08') and SHORT==TARGETS[:-1]
            and CALENDAR==months('2025-11','2026-09'),'Prespecified consecutive months')


def plans(study,v):
    root = study/'真实校准_20261225'
    folder = root/('钢联需求'+P['versions'][v]['demand'])
    tbl,paths = material.inventory(study/'钢联补充_20261225')
    material.check_long(tbl)
    data = mapped(tbl[material.LFP],'统计月')
    raw = mapped(bridge.checked(folder,material.OUT,'lfp.csv'),'period')
    pairs = mapped(bridge.checked(folder,material.OUT,'plans.csv'),'target')
    timing_folder = root/('钢联公告'+P['versions'][v]['timing'])
    items = rows(timing_folder/'surveys.csv',read(clock.OUT)['local_sha256']['surveys.csv'])
    reported = mapped([z for z in items if z['product']=='LFP'],'target')
    first = study/'实据校核_20261225'/('下游预告'+v)
    earlier = mapped(rows(first/'bridge.csv',read(bridge.OUT)['local_sha256']['bridge.csv']),'month')
    require(list(earlier)==TARGETS[:5] and list(reported)==TARGETS,'Confirm prior windows')
    bodies = {}
    for month in [shift(TARGETS[0],-1),*TARGETS]:
        article = data[month]
        url = article['来源']
        body = material.parse(paths[url])
        require(body['full'] and article['频率']=='月' and article['证据']=='网页正文','Full article')
        rec = material.lfp(article,{url:body})
        require(rec['grade']=='body' and rec['same_date'] and rec['posted_last_day'] and
                all((z==D(raw[month][k]) if isinstance(z,D) else str(z)==raw[month][k])
                    for k,z in rec.items()),'Original date, label, tonne precision or source')
        bodies[month] = rec
    result = {}
    for t in TARGETS:
        a,b = bodies[shift(t,-1)],bodies[t]
        observed,r = reported[t],pairs[t]
        require(bridge.eligibility(t,a,b,r['quote_day'])=='eligible' and
                r['both_body']=='True' and a['posted']==observed['forecast']==r['lfp_time'] and
                b['posted']==observed['release']==r['report_time'] and
                a['source']==observed['forecast_source'] and b['source']==observed['actual_source'] and
                a['source']!=b['source'] and observed['direct']=='1','Two dated #351/#355 bodies')
        amounts = [a[k] for k in ('reported_t','actual_half_t','planned_t','plan_half_t')]
        require(amounts==[D(observed[k]) for k in ('prior','prior_half','planned','plan_half')],
                'Article tonnages and displayed precision')
        signs = indicators(t,*amounts)
        require(signs['monthly']==int(observed['total_sign']) and
                signs['per_day']==int(observed['day_sign']),'#355 sign bridge')
        if t in earlier:
            old = earlier[t]
            require(old['status']=='eligible' and old['posted']==a['posted'] and
                    old['later_posted']==b['posted'] and old['sha256']==a['sha256'] and
                    old['later_sha256']==b['sha256'] and int(old['direction'])==signs['monthly'],
                    '#430a early subset')
        result[t] = dict(target=t,posted=a['posted'],source=a['source'],sha256=a['sha256'],
                         evidence=a['grade'],later_evidence=b['grade'],
                         prior_t=amounts[0],prior_half=amounts[1],planned_t=amounts[2],
                         plan_half=amounts[3],**signs,later=b['posted'],later_source=b['source'],
                         later_sha256=b['sha256'])
    return result


def printed(file,t,ref,stamp):
    """Check the direct statement only. Ignore the meta-description and generated summary."""
    from bs4 import BeautifulSoup
    url = ref['url']
    require(digest(file)==ref['sha256'] and file.stat().st_size==ref.get('bytes',ref.get('size')),
            'Archived refiner page')
    doc = BeautifulSoup(file.read_bytes(),'html.parser')
    title = doc.title.get_text(strip=True)
    expected = 'Mysteel数据：中国碳酸锂库存（'+t.replace('-','.')+'）_我的钢铁网'
    when = doc.select_one('.publish-time').get_text(strip=True)
    path_day = datetime.strptime(url.split('/')[-2],'%y%m%d%H').date()
    require(when==stamp==ref.get('seen_label',when) and when[:7]>t and
            datetime.strptime(when,'%Y-%m-%d %H:%M').date()==path_day and
            title==ref.get('title',title)==expected,'Inventory month, timestamp or URL date')
    body = doc.select_one('#article-content')
    require(body is not None,'Missing page')
    paragraphs = body.find_all('p',recursive=False)
    amount = None
    if paragraphs:
        # The January body omits the leading zero present in the title.
        text = ''.join(''.join(p.get_text().split()) for p in paragraphs)
        result = re.fullmatch(r'【Mysteel?碳酸锂-库存】(\d{4})年(\d{1,2})月，中国冶炼厂家碳酸锂月度库存量为(\d+)吨。',text)
        require(result and (int(result[1]),int(result[2]))==tuple(map(int,t.split('-')))
                and int(result[3])>0,'One direct inventory paragraph for the statistical month')
        amount = int(result[3])
    return dict(month=t,posted=when,source=url,sha256=ref['sha256'],tonnes=amount,
                evidence='body' if amount else 'no_direct_paragraph')


def stocks(study,v):
    main,run = study/'改期与市场_20261225',study/'真实校准_20261225'
    ext,extra,tail = main/'调查扩展A',main/'调查延续A',run/'后段核对来源A'
    root = study/'钢联补充_20261225'
    r = P['versions'][v]
    original = timing.source(run/('市场'+r['market']),'emp_market','monthly.csv','month')
    extended = timing.source(run/('后段核对'+r['late']),'emp_validation','inventory.csv','month')
    cross = timing.source(run/('钢联交叉'+r['stock']),'emp_steel','survey.csv','month')
    file = '研究表/冶炼厂月库存.csv'
    hashes = {k:h for h,k in (a.split('  ',1) for a in (root/'文件清单.sha256').read_text('utf-8-sig').splitlines())}
    require(digest(root/'文件清单.sha256')==read(material.REG)['manifest_sha256'],
            'Inventory bundle edition')
    supplement = mapped(rows(root/file,hashes[file]),'统计月')
    history,later = [read(mod.REG)['monthly'] for mod in (early,follow)]
    sources = late.protocol()
    ledger = {}
    for t in CALENDAR:
        z = cross[t]
        pages = []
        for folder,refs in [(ext,history),(extra,later)]:
            if t in refs:
                meta = refs[t]
                pages.append(printed(folder/'原件'/meta['file'],t,meta,z['i_time']))
        if t in extended:
            meta = sources['steel'+t[-2:]]
            receipt = tail/(meta['key']+'.json')
            require(meta==dict(read(receipt),receipt_sha256=digest(receipt)),'Inventory receipt')
            pages.append(printed(tail/meta['file'],t,meta,z['i_time']))
        require(len(pages)==1+int(t in ('2026-02','2026-06')),'Source splices')
        x = pages[0]
        level = x['tonnes']
        require(all((q['source'],q['posted'],q['tonnes'])==(x['source'],x['posted'],level) for q in pages)
                and z['i_src']==x['source'] and z['i_t']==('' if level is None else str(level))
                and (level is None)==(t=='2026-09'),'Direct paragraph coverage')
        if t in original:
            a = original[t]
            require((x['posted'],x['source'],x['sha256'])==(a['published'],a['stock_url'],a['stock_sha256'])
                    and level==D(a['mysteel']) and z['i_basis']=='321','#321')
        if t in extended:
            b = extended[t]
            require((x['posted'],x['source'])==(b['published'],b['url']) and
                    b['status']==('printed' if level else 'no_direct_paragraph') and
                    b['stock']==z['i_t'],'#330')
        if t in supplement:
            a = supplement[t]
            require(a['来源']==x['source'] and a['发布时点']==x['posted'] and
                    a['频率']=='月' and ((level is None and a['证据']!='网页正文') or
                    (level is not None and a['证据']=='网页正文' and level==D(a['数量吨']))),
                    '#348 source, status or direct quantity')
        ledger[t] = dict(**x,basis=z['i_basis'],other_hash=pages[1]['sha256'] if len(pages)>1 else None)
    return ledger


def change(ledger,end):
    before = shift(end,-1)
    if before not in ledger or end not in ledger:
        return None
    first,last = ledger[before],ledger[end]
    if first['tonnes'] is None or last['tonnes'] is None:
        return None
    require(min(last['tonnes'],first['tonnes'])>0,'Stock levels')
    return dict(begin=before,end=end,known=max(first['posted'],last['posted']),
                direction=signed(last['tonnes']-first['tonnes'],1))


def visible(ledger,stamp):
    pairs = [change(ledger,t) for t in ledger]
    valid = [r for r in pairs if r and r['known'][:10]<stamp[:10]]
    return max(valid,key=lambda r:r['end']) if valid else None


def panel(bulletins,ledger):
    result = []
    for t,x in bulletins.items():
        a = visible(ledger,x['posted'])
        require(a is not None and a['end']<t,'Earlier adjacent stocks')
        for k in P['clocks']:
            end = a['end'] if k=='visible' else shift(t,{'prior':-1,'current':0,'next':1}[k])
            item = change(ledger,end)
            result.append(dict(target=t,clock=k,begin=shift(end,-1),end=end,notice=x['posted'],
                known=item['known'] if item else None,inventory=item['direction'] if item else None,
                **{z:x[z] for z in P['signals']}))
    return result


def counts(data,kind):
    known = [r for r in data if r['inventory'] is not None]
    points = [(r[kind],r['inventory']) for r in known if r[kind] and r['inventory']]
    n = len(points)
    same = sum(x==y for x,y in points)
    px,py = (sum(z[i]>0 for z in points) for i in (0,1))
    base = px*py+(n-px)*(n-py)
    return dict(total=len(data),distinct=len({r['end'] for r in known}),missing=len(data)-len(known),
                unclear=len(known)-n,n=n,same=same,opposite=n-same,
                signal_varies=0<px<n,stock_varies=0<py<n,
                expected=round(base/n,8) if n else None,
                balance=signed(n*same-base,0) if n else None)


def summarize(data):
    summary,omitted = [],[]
    for group,dates in [('all',TARGETS),('common',SHORT)]:
        for clock_name in P['clocks']:
            items = [r for r in data if r['clock']==clock_name and r['target'] in dates]
            require([r['target'] for r in items]==dates,'Fixed calendar')
            for kind in P['signals']:
                report = counts(items,kind)
                drops = [dict(group=group,clock=clock_name,signal=kind,excluded=t,
                              **counts([r for r in items if r['target']!=t],kind)) for t in dates]
                omitted.extend(drops)
                tally = {k:sum(z['balance']==val for z in drops)
                         for k,val in [('lower',-1),('tie',0),('higher',1),('undefined',None)]}
                summary.append(dict(group=group,clock=clock_name,signal=kind,**report,drop=tally))
    return summary,omitted


def check_header(info):
    check_hashes(info,FILES)
    require(info['id']==444 and info['replicas']==['A','B'] and
            info['coverage']==dict(pairs=7,refs=8,pages=11,direct=10,visible_changes=6,
                                   strict_prior=0,strict_current=0,joint_publication_days=1,
                                   visible_lags={'2':6,'3':1}) and
            set(info['local_sha256'])=={'plans.csv','refiner.csv','clocks.csv','omissions.csv'} and
            all(re.fullmatch('[0-9a-f]{64}',h) for h in info['local_sha256'].values()),
            'Sources and clocks')


def validate_local(info):
    check_header(info)
    require(info['design']==P,'Full local design')
    expected = [(g,k,z) for g in ('all','common') for k in P['clocks'] for z in P['signals']]
    require(len(info['results'])==len(expected),'All reports')
    for row,(g,k,z) in zip(info['results'],expected,strict=True):
        total = 7 if g=='all' else 6
        missing = int(k=='next' and g=='all')
        require((g,k,z)==(row['group'],row['clock'],row['signal']) and
                row['total']==total and row['missing']==missing and
                row['distinct']==total-missing-int(k=='visible') and row['unclear']>=0 and
                row['same']+row['opposite']==row['n']==total-missing-row['unclear'] and
                min(row['same'],row['opposite'],*row['drop'].values())>=0 and
                sum(row['drop'].values())==total and 0<=row['expected']<=row['n'] and
                row['balance']==signed(row['same']-row['expected'],0) and
                ((row['signal_varies'] and row['stock_varies']) or row['balance']==0),
                'Signs, coverage and checks')
    return info


HEADER = ('id','sha256_lf','coverage','local_sha256','replicas')
PUBLIC = ('clock','n','same','opposite','expected')


def release(info):
    """Never pair the six contiguous counts with their seven-month superset."""
    validate_local(info)
    six = [r for r in info['results'] if r['group']=='common' and r['signal']=='monthly']
    constant = all(not r['signal_varies'] for r in info['results'] if r['signal']=='per_day')
    record = {k:info[k] for k in HEADER}
    record.update(window=P['common'],signal='monthly',per_day_constant=constant,
                  results=[{k:r[k] for k in PUBLIC} for r in six])
    return validate(record)


def validate(info):
    require(set(info)==set(HEADER)|{'window','signal','per_day_constant','results'},
            'No private statistics or second sample')
    check_header(info)
    require(info['window']==P['common'] and info['signal']=='monthly'
            and info['per_day_constant'] is True and len(info['results'])==len(P['clocks']),
            'One common window, monthly only')
    for name,row in zip(P['clocks'],info['results'],strict=True):
        require(set(row)==set(PUBLIC) and row['clock']==name and row['n']==len(SHORT) and
                all(type(row[k]) is int and row[k]>=0 for k in ('same','opposite')) and
                row['same']+row['opposite']==row['n'] and 0<=row['expected']<=row['n'],
                'Only aggregate matches in the common sample')
    return info


def collect(study,v):
    check_sources()
    articles = plans(study,v)
    ledger = stocks(study,v)
    data = panel(articles,ledger)
    def known(clock_name):
        return sum(r['clock']==clock_name and r['known'] is not None and
                   r['known'][:10]<r['notice'][:10] for r in data)
    require(known('visible')==len(TARGETS),'Publishable history')
    days = [r['posted'][:10] for r in ledger.values() if r['tonnes'] is not None]
    coverage = dict(pairs=len(articles),refs=len({r[k] for r in articles.values()
                    for k in ('source','later_source')}),pages=len(ledger),direct=len(days),
                    visible_changes=len({r['end'] for r in data if r['clock']=='visible'}),
                    strict_prior=known('prior'),strict_current=known('current'),
                    joint_publication_days=len(days)-len(set(days)),
                    visible_lags={str(i):sum(r['clock']=='visible' and r['end']==shift(r['target'],-i)
                                             for r in data) for i in (2,3)})
    summary,omitted = summarize(data)
    return dict(id=444,sha256_lf=fingerprints(FILES),design=P,coverage=coverage,results=summary),{
        'plans.csv':list(articles.values()),'refiner.csv':list(ledger.values()),
        'clocks.csv':data,'omissions.csv':omitted}


def run(study,v,dest,match=None,publish=False):
    require((v=='B')==bool(match) and (not publish or match),'A then B with fresh local outputs')
    require(not dest.resolve().is_relative_to(ROOT),'Private records must remain outside repository')
    info,tables = collect(study,v)
    finish(private_directory(dest),info,tables)
    if match:
        require(match.resolve()!=dest.resolve() and read(match/'audit.json')==info and
                all(digest(match/f)==h for f,h in info['local_sha256'].items()),'A/B disagreement')
        result = release(dict(**info,replicas=['A','B']))
        write_json(dest/'publication.json',result)
        if publish:
            if OUT.is_file():
                require(read(OUT)==result,'Existing public certificate differs')
            else:
                write_json(OUT,result)
    print(v,info['coverage'],len(info['results']),'comparisons',len(tables['omissions.csv']),'deletions')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--version',choices=['A','B'],required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--match',type=Path)
    cli.add_argument('--public',action='store_true')
    args = cli.parse_args()
    run(args.study,args.version,args.dest,args.match,args.public)
