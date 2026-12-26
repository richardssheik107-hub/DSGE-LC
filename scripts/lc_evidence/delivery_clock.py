"""Offline source clocks for the licensed 20261226.1 survey archive."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from lxml import html

from . import delivery_vintage as v
from .record import (ROOT, VERIFY, digest, read, rows, mapped, require, write_csv,
                     write_json, fingerprints, check_hashes)


DOC = ROOT/'references/lc_evidence_delivery_clock_20261226.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [DOC,Path(__file__).resolve(),v.OUT,*v.FILES]
ZONE = timezone(timedelta(hours=8))
ARCHIVE = '数据归档_20261226'
TABLE = 'clocks.csv'
FLAGS = ('missing','same_minute','same_day','different_day')


def ts(x):
    """Parse a timezone-aware timestamp into the Shanghai calendar."""
    parsed = datetime.fromisoformat(x)
    require(parsed.tzinfo is not None,'Explicit time offset required')
    return parsed.astimezone(ZONE).replace(tzinfo=None).isoformat(' ',timespec='seconds')


def tag(shown, stamp):
    if not stamp:
        return 'missing'
    return ('same_minute' if shown[:16]==stamp[:16] else
            'same_day' if shown[:10]==stamp[:10] else 'different_day')


def article(raw):
    doc = html.fromstring(raw.decode('utf8'))
    visible = doc.xpath('//span[contains(@class,"publish-time")]/text()')
    require(len(visible)==1,'One visible date')
    shown = datetime.strptime(visible[0].strip(),'%Y-%m-%d %H:%M').isoformat(' ',timespec='minutes')
    meta = set(doc.xpath('//meta[@name="publish"]/@content'))
    require(len(meta)<=1,'Conflicting meta clocks')
    secondary = ''
    if meta:
        value = re.fullmatch(r'published at (.{19}) from .+',meta.pop())
        require(value,'Meta timestamp format')
        secondary = datetime.strptime(value[1],'%Y-%m-%d %H:%M:%S').isoformat(' ')
    nodes = []
    for block in doc.xpath('//script[@type="application/ld+json"]/text()'):
        item = json.loads(block)
        nodes.extend(obj for obj in item.get('@graph',[item])
                     if obj.get('@type') in ('Article','NewsArticle'))
    require(len(nodes)<=1,'Multiple article clocks')
    node = nodes[0] if nodes else {}
    published,modified = (ts(node[k]) if node.get(k) else '' for k in ('datePublished','dateModified'))
    return shown,published,modified,secondary


def compare(shown,published,modified,meta,url_day):
    latest = max(shown+':00',published,modified,meta)
    if url_day > latest[:10]:
        latest = url_day+' 23:59:59'
    return dict(conservative=latest,safe_day=latest[:10],pub_check=tag(shown,published),
                mod_check=tag(shown,modified),meta_check=tag(shown,meta),
                url_day_diff=int(url_day!=shown[:10]),first_seen_verified=0)


def extract(study, archive):
    require(v.verify(archive)['version']==P['depends'],'Survey vintage')
    src = study/'钢联补充_20261225'
    index = mapped(rows(archive/'baseline/08_surveys/抓取索引.csv',P['index_sha256']),v.SOURCE)
    surveys = archive/v.SUB
    selected = {row[v.SOURCE] for row in rows(surveys/(v.SELECT+'.csv'))}
    grouped = defaultdict(list)
    for row in rows(surveys/'数值长表.csv'):
        grouped[row[v.SOURCE]].append(row)
    require(len(grouped)==181 and selected<=grouped.keys()<=index.keys(),'Article index')
    output = []
    for url,group in sorted(grouped.items()):
        info = index[url]
        path = (src/info['本地相对路径']).resolve()
        require(path.parent==(src/'原始资料').resolve() and path.suffix=='.html' and
                digest(path)==info['SHA256'],'Signed HTML input only')
        shown,published,modified,meta = article(path.read_bytes())
        seen = ts(info['采集时刻'])
        route = urlsplit(url)
        match = re.fullmatch(r'/a/(\d{6})\d\d/[A-F0-9]+\.html',route.path)
        require(route.hostname=='xny.mysteel.com' and match,'Source URL')
        label = datetime.strptime('20'+match[1],'%Y%m%d').date().isoformat()
        fields = compare(shown,published,modified,meta,label)
        require(fields['conservative']<=seen,'Clock after physical archive')
        first = group[0]
        require(all(x['发布时点']==shown and x['证据']==first['证据'] and
                    x['数据表']==first['数据表'] for x in group),'Source metadata')
        targets = {x['统计期'] for x in group if x['指标']=='下月计划吨'}
        periods = {x['统计期'] for x in group if x['指标']!='下月计划吨'}
        require(len(periods)==1 and len(targets)<=1,'Source survey period')
        period = periods.pop()
        plan = next(iter(targets),'')
        if plan:
            prev = datetime.strptime(period,'%Y-%m')
            require(plan==(prev+timedelta(days=32)).strftime('%Y-%m'),'Plan horizon')
        output.append(dict(source=url,topic=first['数据表'],period=period,end=first['区间终日'],
                           plan_month=plan,screened=int(url in selected),upgraded=int(first['证据']==v.BODY),
                           evidence=first['证据'],shown=shown,published=published,modified=modified,
                           meta=meta,url_day=label,capture=seen,**fields,html_sha256=info['SHA256']))
    return output


def summarize(articles):
    def counts(col):
        tally = Counter(t[col] for t in articles)
        require(set(tally)<=set(FLAGS),'Clock category')
        return {key:tally[key] for key in FLAGS}
    return dict(n=len(articles),published=counts('pub_check'),modified=counts('mod_check'),
                meta=counts('meta_check'),
                meta_is_modified=sum(bool(r['modified']) and r['modified']==r['meta'] for r in articles),
                url_diff=sum(int(r['url_day_diff']) for r in articles),
                shifted_days=sum(r['safe_day']!=r['shown'][:10] for r in articles),
                shifted_months=sum(r['safe_day'][:7]!=r['shown'][:7] for r in articles),
                first_verified=sum(int(r['first_seen_verified']) for r in articles))


def slices(data):
    return {name:summarize([x for x in data if all(int(x[field]) for field in name.split('_')
                                                    if field!='all')]) for name in P['slices']}


def validate(result):
    check_hashes(result,FILES)
    require(result['version']==P['version'] and len(bytes.fromhex(result['sha256']))==32,'Archive identity')
    for key,n,late in zip(P['slices'],[181,120,24,22],[39,31,3,2],strict=True):
        z = result['counts'][key]
        require(z['n']==n and z['first_verified']==0 and z['shifted_days']==late and
                0<=z['shifted_months']<=late,'Clock subset')
        for field in ('published','modified','meta'):
            counts = z[field]
            require(set(counts)==set(FLAGS) and min(counts.values())>=0 and sum(counts.values())==n,
                    'Clock grouping')
        require(z['meta_is_modified']==n-z['modified']['missing'],'Publication meta definition')
    return result


def verify(folder=None):
    checked = validate(read(OUT))
    if folder is not None:
        require(read(folder/'audit.json')==checked,'Private certificate')
        series = rows(folder/TABLE,checked['sha256'])
        require(slices(series)==checked['counts'] and len(mapped(series,'source'))==181,'Private clocks')
    return checked


def inputs(study,version='A'):
    require(version in ('A','B'),'Choose A or B')
    folder = Path(study)/ARCHIVE/('披露时点'+version)
    return mapped(rows(folder/TABLE,verify(folder)['sha256']),'source')


def build(study,archive,dest,public=False):
    require(not dest.exists() and dest.resolve().is_relative_to(study.resolve()) and
            not dest.resolve().is_relative_to(ROOT),'Fresh private output')
    clocks = extract(study,archive)
    write_csv(dest/TABLE,clocks)
    result = validate(dict(version=P['version'],sha256_lf=fingerprints(FILES),
                           counts=slices(clocks),sha256=digest(dest/TABLE)))
    write_json(dest/'audit.json',result)
    if public:
        write_json(OUT,result)
    verify(dest)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--dest',type=Path)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    if a.study:
        require(a.archive and a.dest,'Archive and fresh destination required')
        build(a.study,a.archive,a.dest,a.public)
    else:
        require(not a.public and not a.archive,'Full inputs for rebuild')
        verify(a.dest)
    print(P['version'],'verified', 'licensed' if a.dest else 'public only')
