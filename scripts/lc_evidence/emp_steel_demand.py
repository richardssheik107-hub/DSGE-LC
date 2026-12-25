"""351. Historical release times, downstream surveys and reported product inventory."""
import argparse
from collections import Counter
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path
import re

from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped,
                     months, private_directory, read, require, rows, write_json)

REG = ROOT/'references/lc_evidence_emp_steel_demand_20261225.json'
PLAN = REG.with_name('lc_evidence_emp_steel_demand_plan_20261225.json')
CONTROL = '840c1ee27829d39f6071db9efcdede254c3b947f469a6b21ee070d8262141717'
OUT = VERIFY/REG.name
PRIOR = VERIFY/'lc_evidence_emp_inputs_20261225.json'
CLOCK = VERIFY/'lc_evidence_emp_steel_20261225.json'
FILES = [REG,PLAN,PRIOR,CLOCK,Path(__file__).resolve()]
LFP,USE,WEEK = '磷酸铁锂产量与计划','碳酸锂月耗用','分环节碳酸锂周库存'
COLS = {LFP:['调研产量吨','下月计划吨'],USE:['数量吨'],
        WEEK:['合计吨','锂盐厂吨','贸易商吨','材料厂及终端吨']}
CONTENT = {'网页正文':'body','仅页面摘要，待核':'summary'}


def inventory(src):
    cfg = read(REG)
    require(digest(PLAN,True)==CONTROL,'Initial scope')
    man = src/'文件清单.sha256'
    require(digest(man)==cfg['manifest_sha256'],'Archive version')
    listed = {}
    for line in man.read_text('utf-8-sig').splitlines():
        sig,key = line.split('  ',1)
        require(key not in listed,'Manifest key')
        listed[key] = sig

    def source(name):
        path = (src/name).resolve()
        require(path.is_relative_to(src.resolve()) and path.suffix in ('.csv','.html')
                and digest(path)==listed[name],'Wrong local source')
        return path

    tbl = {k:rows(source('研究表/'+k+'.csv')) for k in [*COLS,'抓取索引','数值长表','正文筛选表']}
    idx = mapped(tbl['抓取索引'],'来源')
    chosen = [r['来源'] for k in COLS for r in tbl[k]]
    extra = cfg['duplicate']
    urls = [*chosen,extra['url']]
    require(len(set(urls))==len(urls)==30 and idx[extra['url']]['SHA256']==extra['sha256'],
            'Unique and duplicate sources')
    files = {u:source(idx[u]['本地相对路径']) for u in urls}
    require(all(idx[u]['SHA256']==listed[idx[u]['本地相对路径']] for u in urls),'Index integrity')
    require(not any(r['来源'] in set(urls) for r in tbl['数值长表'] if r['数据表'] not in COLS),
            'Source reused by another topic')
    return tbl,files


def check_long(tbl):
    fields = {}
    for k,keys in COLS.items():
        for r in tbl[k]:
            for key in keys:
                period = r['下月'] if key=='下月计划吨' else r.get('统计月',r.get('统计日'))
                fields[r['来源'],key] = [k,r[key],period,r['发布时点'],r['证据']]
    long = {}
    for r in tbl['数值长表']:
        if r['数据表'] not in COLS:
            continue
        key = r['来源'],r['指标']
        a,b,t,d,g = fields[key]
        require(key not in long and r['数据表']==a and r['单位']=='吨' and D(r['数值'])==D(b)
                and r['统计期']==t and r['发布时点']==d and r['证据']==g,'Long table month or value')
        long[key] = r
    screen = [r for r in tbl['正文筛选表'] if r['数据表'] in COLS]
    require(set(fields)==set(long) and all(long[r['来源'],r['指标']]==r for r in screen) and
            len({(r['来源'],r['指标']) for r in screen})==len(screen),'Screened subset')
    return len(long),dict(Counter(r['数据表'] for r in screen))


def parse(path):
    from lxml import html
    doc = html.fromstring(path.read_text('utf8'))
    txt = ''.join(''.join(x.text_content().split()) for x in doc.xpath('//*[@id="article-content"]/p'))
    meta = ''.join(''.join(doc.xpath('//meta[@name="description"]/@content')).split())
    title = ''.join(doc.xpath('//title/text()'))
    stamp, = set(re.findall(r'202[56]-\d\d-\d\d \d\d:\d\d',doc.text_content()))
    return dict(title=title,issued=stamp,full=txt,summary=meta,sha=digest(path))


def duplicates(src,pages,tbl):
    from lxml import html
    cfg = read(REG)
    first = pages[tbl[WEEK][-1]['来源']]
    extra = pages[cfg['duplicate']['url']]
    require(first['full'] and not extra['full'] and first['summary'] and
            all(first[k]==extra[k] for k in ('title','summary','issued')),'Duplicate inventory source')
    ref = cfg['round_two']
    p = src/'第二轮核验'/ref['file']
    require(digest(p)==ref['sha256'],'Original second-round file')
    html2 = html.fromstring(p.read_text('utf8'))
    matched = pages[tbl[LFP][-1]['来源']]
    require(html2.xpath('//link[@rel="canonical"]/@href')==[ref['url']] and
            matched['issued'] in html2.text_content() and not matched['full'] and
            ''.join(html2.xpath('//span[@class="summary-text"]/text()')).strip()==matched['summary'],
            'Secondary republication, not an additional observation')


def common(row,pages):
    url = row['来源']
    data = pages[url]
    stamp = row['发布时点']
    d = datetime.strptime(stamp,'%Y-%m-%d %H:%M')
    path_date = datetime.strptime(url.split('/')[-2],'%y%m%d%H')
    status = 'body' if data['full'] else 'summary'
    require(CONTENT[row['证据']]==status and data['issued']==stamp,'Visibility or date mismatch')
    return dict(period=next(iter(row.values())),posted=stamp,path_day=path_date.date().isoformat(),
                same_date=path_date.date()==d.date(),grade=status,source=url,sha256=data['sha']),(
                data['full'] or data['summary'])


def next_month(t):
    a = date.fromisoformat(t+'-01')
    return (a.replace(day=28)+timedelta(days=4)).replace(day=1)


def qty(text):
    value = D(text)
    return value*10000,D(5000).scaleb(value.as_tuple().exponent)


def lfp(r,pages):
    z,t = common(r,pages)
    i = int(r['统计月'][-2:])
    next_day = next_month(z['period'])
    require(r['原单位']=='万吨' and next_day.isoformat()[:7]==r['下月'] and
            f'2026年{i}月磷酸铁锂产量' in pages[r['来源']]['title'],'Reported period')
    parts = t.split('预计',1)
    actual = re.search(fr'2026年{i}月，?国内磷酸铁锂产量为?([\d.]+)万吨',parts[0])
    planned = re.match(fr'(?:2026年)?{next_day.month}月(?:磷酸铁锂)?产量(?:将[升降]至|为)?([\d.]+)万吨',parts[1])
    require(actual and planned,'LFP amount and target month')
    a,da = qty(actual[1])
    b,db = qty(planned[1])
    require(a==D(r['调研产量吨']) and b==D(r['下月计划吨']),'Printed LFP units')
    return dict(**z,reported_t=a,actual_half_t=da,target=r['下月'],planned_t=b,plan_half_t=db,
                before_start=z['posted'][:10]<next_day.isoformat(),
                posted_last_day=z['posted'][:10]==(next_day-timedelta(days=1)).isoformat())


def use(r,pages):
    z,t = common(r,pages)
    hit = re.search(r'(\d+)年(\d+)月，?中国碳酸锂月度耗用量为([\d,.]+)吨',t)
    require(hit and f'{hit[1]}-{int(hit[2]):02}'==z['period'] and
            D(hit[3].replace(',',''))==D(r['数量吨']),'Monthly use')
    close = next_month(z['period'])-timedelta(days=1)
    lag = (date.fromisoformat(z['posted'][:10])-close).days
    return dict(**z,use_t=D(r['数量吨']),days_after_end=lag,strict=z['grade']=='body' and z['same_date']
                and lag>0)


def article_quantity(t,label):
    # Some notes give "changed by ... tonnes to ... tonnes".
    match = re.search(label+r'(?:环节)?(?:库存)?(?:[增减][加少][\d,]+吨至|[增降]至|小幅累库至|去库加快至|转为去库至)?([\d,]+)吨',t)
    require(match,'Inventory wording '+label)
    return D(match[1].replace(',',''))


def week(r,pages):
    z,t = common(r,pages)
    day = date.fromisoformat(z['period'])
    require(day.strftime('%Y%m%d') in pages[r['来源']]['title'],'Stock date from title')
    vals = [article_quantity(t,label) for label in
            (r'碳酸锂(?:总|周度)',r'(?:锂)?盐厂',r'贸易商(?:（含代持）)?',r'材料厂及终端')]
    require(vals==[D(r[c]) for c in COLS[WEEK]],'Components')
    gap = vals[0]-sum(vals[1:])
    require(abs(gap)==abs(D(r['分项加总差吨'])),'Component check')
    return dict(**z,total=vals[0],refiner=vals[1],trader=vals[2],downstream=vals[3],
                gap_total_less_parts=gap,within_rounding=abs(gap)<=2,
                mentions_custody='代持' in t,release_days=(date.fromisoformat(z['posted'][:10])-day).days)


def difference(actual,expected,tolerance):
    d = actual-expected
    return 'above' if d>tolerance else 'below' if d < -tolerance else 'unclear'


def timing(lfp_rows,prior):
    observed = mapped(lfp_rows,'period')
    index = mapped(prior,'month')
    result = []
    for r in lfp_rows:
        t = r['target']
        s,a = index[t],observed.get(t)
        require(s['plan_time'] and s['plan_src']!=r['source'],'Distinct prior survey')
        result.append(dict(target=t,lfp_time=r['posted'],salt_plan_time=s['plan_time'],
                           salt_plan_basis=s['plan_basis'],earlier_than_salt_plan=r['posted']<s['plan_time'],
                           quote_day=s['day'],before_quote=r['posted'][:10]<s['day'] if s['day'] else None,
                           report_time=a['posted'] if a else None,forecast_grade=r['grade'],
                           reported_grade=a['grade'] if a else None,both_body=a is not None and
                           a['grade']==r['grade']=='body',
                           difference_t=a['reported_t']-r['planned_t'] if a else None,
                           direction=difference(a['reported_t'],r['planned_t'],
                               a['actual_half_t']+r['plan_half_t']) if a else 'unknown'))
    return result


def elapsed(pairs):
    return dict(n=len(pairs),earlier_than_salt=sum(r['earlier_than_salt_plan'] for r in pairs),
                earlier_than_quote=sum(r['before_quote'] is True for r in pairs),
                forecast_actual=dict(Counter(r['direction'] for r in pairs)))


def stocks_range(stocks):
    transitions = list(zip(stocks,stocks[1:]))
    require(all((date.fromisoformat(v['period'])-date.fromisoformat(u['period'])).days==7
                for u,v in transitions),'Weekly spacing')
    def opposite(x,y):
        changes = [(difference(v[x],u[x],1),difference(v[y],u[y],1)) for u,v in transitions]
        return sum(set(pair)=={'above','below'} for pair in changes)
    return dict(dates=len(stocks),exact=sum(r['gap_total_less_parts']==0 for r in stocks),
                within_rounding=sum(r['within_rounding'] for r in stocks),
                custody_explicit=sum(r['mentions_custody'] for r in stocks),
                next_day=sum(r['release_days']==1 for r in stocks),
                same_day=sum(r['release_days']==0 for r in stocks),pairs=len(transitions),
                direct_pairs=sum(a['grade']==b['grade']=='body' for a,b in transitions),
                exploratory_opposite={k:opposite('total',k) for k in ('refiner','trader','downstream')})


def build(study,run,out):
    source = study/'钢联补充_20261225'
    tbl,files = inventory(source)
    n,screen = check_long(tbl)
    pages = {url:parse(file) for url,file in files.items()}
    duplicates(source,pages,tbl)
    original = rows(run/'投入A/inputs.csv',read(PRIOR)['local_sha256']['inputs.csv'])
    prior = rows(run/'钢联交叉B/survey.csv',read(CLOCK)['local_sha256']['survey.csv'])
    require([r['month'] for r in original if r['lfp_t']]==months('2020-01','2025-09'),'LFP history')
    materials = [lfp(r,pages) for r in tbl[LFP]]
    use_rows = [use(r,pages) for r in tbl[USE]]
    stocks = [week(r,pages) for r in tbl[WEEK]]
    require([r['period'] for r in materials]==months('2026-01','2026-11') and
            [r['period'] for r in use_rows]==months('2025-12','2026-09'),'Month order')
    pairs = timing(materials,prior)
    missing = [t for t in months(original[-1]['month'],materials[0]['period'])][1:-1]
    verify = [r for r in use_rows if r['strict']]
    require([r['period'] for r in verify]==[r['统计期'] for r in tbl['正文筛选表'] if r['数据表']==USE],
            'Preserve the source clock flags')
    report = dict(sha256_lf=fingerprints(FILES),first_distinct=len(pages)-1,duplicate_count=1,
                  verified_reposted_summary=1,columns=n,screen=screen,
                  grades={k:dict(Counter(CONTENT[r['证据']] for r in tbl[k])) for k in COLS},
                  lfp=dict(history=len(original),gap=missing,posted_last_day=sum(r['posted_last_day']
                       for r in materials),before_start=sum(r['before_start'] for r in materials),
                       body_pairs=elapsed([r for r in pairs if r['both_body']]),
                       body_plans=elapsed([r for r in pairs if r['forecast_grade']=='body']),
                       all_plans=elapsed(pairs)),
                  use=dict(strict=len(verify),before_end=sum(r['days_after_end']<0 for r in use_rows),
                       path_diff=sum(not r['same_date'] for r in use_rows),
                       positive_lags=sorted(r['days_after_end'] for r in verify),
                       monthly_clock_and_lfp_pair=len({r['period'] for r in verify}&
                       {r['target'] for r in pairs if r['both_body']})),
                  weekly=stocks_range(stocks),new_order_records=0)
    return finish(private_directory(out),report,{'lfp.csv':materials,'plans.csv':pairs,
                  'use.csv':use_rows,'stocks.csv':stocks})


def validate(v):
    check_hashes(v,FILES)
    require(digest(PLAN,True)==CONTROL and v['first_distinct']==29 and
            v['duplicate_count']==v['verified_reposted_summary']==1 and v['columns']==64 and
            v['screen']=={LFP:16,USE:3,WEEK:4} and v['new_order_records']==0,'Release scope')
    require(v['grades']=={LFP:dict(body=8,summary=3),USE:dict(body=8,summary=2),
                          WEEK:dict(body=1,summary=7)},'Body counts')
    facts = v['lfp']
    require(facts['history']==69 and facts['gap']==months('2025-10','2025-12') and
            facts['before_start']==facts['posted_last_day']==11,'Separate vintages')
    for key,n,salt,quotes,distribution in [
            ('body_pairs',7,5,7,dict(above=4,below=3)),
            ('body_plans',8,6,8,dict(above=4,below=4)),
            ('all_plans',11,8,10,dict(above=5,below=5,unknown=1))]:
        require(facts[key]==dict(n=n,earlier_than_salt=salt,earlier_than_quote=quotes,
                                 forecast_actual=distribution),'Forecast publication timing')
    require(v['use']==dict(strict=3,before_end=1,path_diff=5,positive_lags=[10,22,24],
                           monthly_clock_and_lfp_pair=1),'Use sample')
    require(v['weekly']==dict(dates=8,exact=8,within_rounding=8,custody_explicit=1,next_day=5,
            same_day=3,pairs=7,direct_pairs=0,exploratory_opposite=dict(refiner=5,trader=0,downstream=2)),
            'Stock records')
    require(set(v['local_sha256'])=={'lfp.csv','plans.csv','use.csv','stocks.csv'},'Output names')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    result = validate(build(args.study,args.run,args.out))
    if args.publish:
        write_json(OUT,result)
    elif OUT.exists():
        require(result==read(OUT),'Certified run differs')
    print(result['first_distinct'],result['lfp']['body_pairs'],result['use']['strict'])
