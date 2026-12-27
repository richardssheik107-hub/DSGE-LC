"""Third steel-survey vintage. Join observed login transcriptions, never upgrade summaries by inference."""
import argparse
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path

from . import delivery_clock as clock, delivery_vintage as v
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, mapped, read, require, rows,
                     write_csv, write_json)

VERSION = '20261227.1'
CAT = v.CAT / '20261227'
OUT = VERIFY / 'lc_evidence_survey_review_20261227.json'
INPUT = '登录逐篇复核_20261227.csv'
TRANSCRIPTION = 'dbcb8ca75e2be00472ff7701df8e46cff0e3ef79afb5b10a463af42f47160041'
FILES = [Path(__file__).resolve(), Path(v.__file__).resolve(), Path(clock.__file__).resolve(),
         v.OUT, clock.OUT, v.LATEST/'survey_coverage.csv']
TOPICS = {'分工艺即期成本利润':17, '贸易商锂矿周库存':10, '港口锂矿周库存':11, '澳矿发运至中国':12}
BLOCK = 'https://xny.mysteel.com/a/26102313/A237A2E6F6F04DD2.html'
AMBIG = 'https://xny.mysteel.com/a/26082720/40925A7223B357F9.html'
SRC = '来源'
ISSUES = [
    dict(标记='ACCESS_LIMITED', 专题='分工艺即期成本利润', 统计日='2026-10-22', 范围='锂辉石成本及利润',
         原因='已登录，原页两次提示暂无新能源频道访问权限', 处理='仅保留摘要，不进正文筛选表', 来源=BLOCK),
    dict(标记='SOURCE_AMBIGUOUS', 专题='港口锂矿周库存', 统计日='2026-08-27', 范围='国内港口实物总量',
         原因='原文数字的分隔符存疑，沿用前版标记', 处理='全国合计留空，镇江港原值保留，整条不进正文筛选表', 来源=AMBIG)]
NOTES = {x[SRC]:x['标记']+'｜'+x['原因']+'。'+x['处理'] for x in ISSUES}


def confirm(old, new, fields):
    """Check separately transcribed body against the signed queue and each long-format item."""
    url = old[SRC]
    require(new[SRC]==url and new['序号']==old['序号'] and new['核对日']=='2026-12-27' and
            new['页面登录']=='是' and new['标示发布时点']==old['发布时点'] and
            new['单位']==old['单位'] and fields and
            [a['指标'] for a in fields]==old['原始指标顺序'].split(' / '), 'Announcement identity')
    for a in fields:
        require(a[SRC]==url and a['证据']==v.ABSTRACT and a['数据表']==old['类别'] and
                all(a[k]==old[k] for k in ('工艺','统计期','区间终日','发布时点','单位')),
                'Original summary fields')
    if url==BLOCK:
        require(old['序号']=='13' and old['统计期']=='2026-10-22' and old['工艺']=='锂辉石' and
                '暂无新能源频道访问权限' in new['访问结果'] and not any(
                  value for key,value in new.items() if key.startswith('正文')), 'Do not infer a body')
        return False
    require(new['访问结果']=='已读正文' and new['正文工艺']==old['工艺'] and
            new['正文统计日']==old['统计期'] and new['正文区间终日']==old['区间终日'] and
            all(a['样本家数']==new['正文样本家数'] for a in fields), 'Body scope')
    if old['类别']=='澳矿发运至中国':
        require((date.fromisoformat(old['区间终日'])-date.fromisoformat(old['统计期'])).days==6,
                'Only seven-day shipments')
    actual = [Decimal(a['数值']) for a in fields]
    require(actual==list(map(Decimal,new['正文数值'].split(' / ')))==
            list(map(Decimal,old['原记录'].split(' / '))), 'Check levels, units and sign')
    return True


def annotate(row, confirmed):
    r = dict(row)
    url = r[SRC]
    if url in confirmed:
        require(r['证据']==v.ABSTRACT, 'Summary required')
        r['证据'] = v.BODY
    if url in NOTES:
        r['备注'] = '。'.join(filter(None,[r['备注'],NOTES[url]]))
    if r.get('数据表')=='澳矿发运至中国' or '发运万吨' in r:
        if (r.get('统计期') or r.get('起始日'))=='2026-09-28':
            r['备注'] = '公告环比与相邻两期显示值之差不一致，保留水平，环比待核'
    return r


def pairs(records, body):
    updated = []
    for row in records:
        a,b = [row[x+'来源'] in body for x in ['辉石','云母']]
        label = '均为正文' if a and b else '仅辉石正文' if a else '仅云母正文' if b else '摘要待核'
        if row['辉石来源']==BLOCK:
            require(label=='仅云母正文','No complete pair on restricted date')
            label += '（辉石受限）'
        updated.append(dict(row,证据=label))
    require(len(updated)==19 and sum(r['证据']=='均为正文' for r in updated)==18,'Paired process days')
    return updated


def index(tables, kept, changed):
    summary = []
    for previous in rows(v.LATEST/'survey_coverage.csv'):
        key = previous['专题']
        block = tables[key]
        old = int(previous['正文筛选项'])
        freq = Counter(a['证据'] for a in block)
        n = sum(a[SRC] in changed for a in block)
        count = sum(a['数据表']==key for a in kept)
        current = sum(v0 for k,v0 in freq.items() if '正文' in k)
        require(n==TOPICS.get(key,0) and len(block)==int(previous['记录数']) and
                current==int(previous['累计正文记录'])+n, 'Topic totals')
        entry = dict(previous,原正文筛选项=str(old),正文筛选项=str(count),新增筛选项=str(count-old),
                     本轮登录核对=str(n),累计正文记录=str(current),
                     登录核对=str(freq[v.BODY]+freq['登录页正文核对']),仅摘要=str(freq[v.ABSTRACT]))
        summary.append(entry)
    return summary


def derive(study, version, review):
    parent = study/'数据归档_20261226'/('归档'+version)
    v.verify(parent)
    clocks = clock.inputs(study,version)
    subs = parent/v.SUB
    queue = mapped(rows(parent/'login_review'/(v.WAIT+'.csv')), SRC)
    data = rows(subs/'数值长表.csv')
    prior = rows(subs/(v.SELECT+'.csv'))
    trans = mapped(review,SRC)
    grouped = defaultdict(list)
    for row in data:
        grouped[row[SRC]].append(row)
    require(len(trans)==51 and set(trans)==set(queue)=={a[SRC] for a in data if a['证据']==v.ABSTRACT}
            and set(grouped)==set(clocks) and len(grouped)==181, 'Complete cited population')
    confirmed = {url for url,r in queue.items() if confirm(r,trans[url],grouped[url])}
    require(set(queue)-confirmed=={BLOCK}, 'Single access exception')
    updated = [annotate(r,confirmed) for r in data]
    changes = [dict(r,入选='1',证据变化=queue[r[SRC]]['序号']) for r in updated if r[SRC] in confirmed]
    original = v.keys(prior)
    selected = [r for r in updated if (r[SRC],r['指标'],r['统计期']) in original or r[SRC] in confirmed]
    require(len(updated)==len(v.keys(updated))==335 and len(changes)==88 and
            len(selected)==len(v.keys(selected))==321 and v.keys(selected)==original|v.keys(changes)
            and len({r[SRC] for r in selected})==170 and
            all('正文' in r['证据'] and r[SRC] not in NOTES for r in selected), 'Exact screening set')
    require(all(all(a[k]==z[k] for k in a if k not in ('证据','备注'))
                for a,z in zip(data,updated,strict=True)), 'Level or key changed')
    tables = {r['类别']:[annotate(a,confirmed) for a in rows(subs/(r['类别']+'.csv'))]
              for r in rows(subs/'复核概览.csv')}
    by_url = mapped([r for block in tables.values() for r in block], SRC)
    require(set(by_url)==set(grouped) and all(r['证据']==by_url[r[SRC]]['证据'] for r in updated),
            'Topic and long tables agree')
    for url in confirmed:
        for item in grouped[url]:
            require(Decimal(by_url[url][item['指标']])==Decimal(item['数值']), 'Wide value')
    require(not by_url[AMBIG]['国内港口实物万吨'] and by_url[AMBIG]['其中镇江港万吨'] and
            by_url[AMBIG]['证据']=='原文疑点，待核' and by_url[BLOCK]['证据']==v.ABSTRACT,
            'Missing total and restricted summary')
    body = {u for u,r in by_url.items() if '正文' in r['证据']}
    require(set(by_url)-body==set(NOTES), 'Two source exceptions')
    coverage = index(tables,selected,confirmed)
    tables.update({'数值长表':updated, v.SELECT:selected, '本轮变更':changes, '复核概览':coverage,
                   '双工艺同日对照':pairs(rows(subs/'双工艺同日对照.csv'),body),
                   '排产兑现对照':rows(subs/'排产兑现对照.csv'),
                   '待核2条':ISSUES,'逐篇复核':review})
    selected_set = {x[SRC] for x in selected}
    stamps = [dict(a,evidence=by_url[u]['证据'],screened=int(u in selected_set),
                   upgraded=int(by_url[u]['证据']==v.BODY)) for u,a in clocks.items()]
    require(sum(a['screened'] for a in stamps)==170 and
            all(a['first_seen_verified']=='0' for a in stamps), 'No new first release timestamps')
    return tables,stamps,parent



def verify_public():
    v.verify()
    clock.verify()
    r = read(OUT)
    check_hashes(r,FILES)
    require(r['version']==VERSION and r['transcription']==TRANSCRIPTION and
            r['matched']==50 and r['inspected']==51 and r['items_checked']==88 and
            r['selected_articles']==[120,170] and r['selection']==[233,321] and
            r['body']==[129,179] and r['amounts_edited']==0 and r['pairs']==18,
            'Release counts')
    for k in ['survey_coverage.csv','issues.csv']:
        require(digest(CAT/k,True)==r['indexes'][k], 'Public table '+k)
    require(rows(CAT/'issues.csv')==ISSUES,'Source flags')
    coverage = rows(CAT/'survey_coverage.csv')
    previous = mapped(rows(v.LATEST/'survey_coverage.csv'),'专题')
    require(set(mapped(coverage,'专题'))==set(previous), 'Same topics')
    for a in coverage:
        key = a['专题']
        prior = previous[key]
        n = TOPICS.get(key,0)
        count = n*(1 if key=='澳矿发运至中国' else 2)
        require(int(a['本轮登录核对'])==n and int(a['新增筛选项'])==count and
                int(a['原正文筛选项'])==int(prior['正文筛选项'])==int(a['正文筛选项'])-count and
                int(a['登录核对'])==int(prior['登录核对'])+n and
                int(a['累计正文记录'])==int(prior['累计正文记录'])+n and
                int(a['仅摘要'])==int(prior['仅摘要'])-n and
                sum(int(a[k]) for k in v.base.FIELDS)==int(a['记录数']) and
                all(a[k]==prior[k] for k in ('统计起点','统计终点','长表数值项','记录数','原文疑点',
                                              '频道权限受限','频率','长表单位')), 'Topic drift')
    for k,x in [('记录数',181),('累计正文记录',179),('原文疑点',1),('频道权限受限',1),
                ('仅摘要',1),('长表数值项',335),('正文筛选项',321)]:
        require(sum(int(a[k]) for a in coverage)==x,'Overall count '+k)
    require(len(r['files'])==20 and all(len(bytes.fromhex(h))==32 for h in r['files'].values()),
            'Private inputs and outputs')
    return r


def verify(dest):
    record = verify_public()
    require(read(dest/'audit.json')==record,'Archive receipt')
    for k,h in record['indexes'].items():
        require(digest(dest/k,True)==h,'Local index '+k)
    for k,h in record['files'].items():
        f = (dest/k).resolve()
        require(f.is_relative_to(dest.resolve()) and digest(f)==h,'Private file '+k)
    return record


def build(study, version, dest, public=False):
    require(not dest.exists() and not dest.resolve().is_relative_to(ROOT) and
            dest.resolve().is_relative_to(study.resolve()),'Use a new licensed folder')
    review = rows(study/'数据归档_20261227'/INPUT,TRANSCRIPTION)
    tables,stamps,prior = derive(study,version,review)
    for k,series in tables.items():
        write_csv(dest/v.SUB/(k+'.csv'),series)
    write_csv(dest/'clocks.csv',stamps)
    v.copy_one(prior/'calendar.csv',dest/'calendar.csv',digest(prior/'calendar.csv'))
    artifacts = sorted((dest/v.SUB).glob('*.csv'))+[dest/'calendar.csv',dest/'clocks.csv']
    public_tables = {'survey_coverage.csv':tables['复核概览'],'issues.csv':tables['待核2条']}
    hashes = {}
    for name,data in public_tables.items():
        path = dest/name
        write_csv(path,data)
        hashes[name] = digest(path,True)
        if public:
            v.copy_one(path,CAT/name,digest(path))
    r = dict(version=VERSION,sha256_lf=fingerprints(FILES),transcription=TRANSCRIPTION,
             inspected=len(review),matched=sum(a['访问结果']=='已读正文' for a in review),
             items_checked=len(tables['本轮变更']),amounts_edited=0,
             selection=[233,len(tables[v.SELECT])],body=[129,sum(int(a['累计正文记录'])
                      for a in tables['复核概览'])],selected_articles=[120,sum(a['screened'] for a in stamps)],
             pairs=sum(x['证据']=='均为正文' for x in tables['双工艺同日对照']),indexes=hashes,
             files={p.relative_to(dest).as_posix():digest(p) for p in artifacts})
    write_json(dest/'audit.json',r)
    if public:
        write_json(OUT,r)
    return verify(dest)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path)
    parser.add_argument('--dest',type=Path)
    parser.add_argument('--version',choices=['A','B'],default='A')
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    if args.study:
        require(args.dest,'Specify a new archive')
        result = build(args.study,args.version,args.dest,args.public)
    else:
        require(not args.public,'Private rebuild required')
        result = verify(args.dest) if args.dest else verify_public()
    print(VERSION,'verified', 'private' if args.dest else 'public only',result['body'],result['selection'])
