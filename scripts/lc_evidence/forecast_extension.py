"""Read dated national Mysteel production releases and preserve the plan/actual boundary."""
import argparse
from calendar import monthrange
from datetime import date, datetime
from decimal import Decimal as D
from pathlib import Path
import re
from urllib.parse import urljoin

from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped,
                     months, private_directory, read, require, rows, write_json)

REG = ROOT/'references/lc_evidence_forecast_extension_20261225.json'
OLD = ROOT/'references/lc_evidence_cross_outlook_20261220.json'
OUT = VERIFY/REG.name
FILES = [REG, OLD, Path(__file__).resolve()]
LEVELS = months('2025-07','2026-06')
TARGET = LEVELS[1:]
TABLES = ('monthly.csv','vintages.csv','overlap.csv')
PATTERN = re.compile(r'(20\d\d)年(\d{1,2})月(?:国内碳酸锂)?(?:调研)?(产量|国内排产|排产)'
                     r'为(\d+\.\d+)万吨，环比(上升|上涨|增长|下降|下跌)(\d+\.\d+)%')
FIELDS = ['actual_t','planned_t','actual_pct','planned_pct',
          'actual_half_t','plan_half_t','actual_half_pp','plan_half_pp']


def decode(body):
    matches = PATTERN.findall(''.join(body.split()))
    require(len(matches)==2 and matches[0][2]=='产量' and matches[1][2].endswith('排产'),
            'Require one actual and one distinct production forecast')
    row = {}
    for j,(year,num,_,level,direction,rate) in enumerate(matches):
        name,prefix = ('actual','actual') if j==0 else ('planned','plan')
        t = f'{year}-{int(num):02}'
        row['month' if j==0 else 'plan_month'] = t
        a,b = D(level),D(rate)
        require(a>0 and a*10000==int(a*10000) and b>=0,'Printed precision')
        row[name+'_t'] = int(a*10000)
        row[name+'_pct'] = b if direction in ('上升','上涨','增长') else -b
        row[prefix+'_half_t'] = D(5000).scaleb(a.as_tuple().exponent)
        row[prefix+'_half_pp'] = D('0.5').scaleb(b.as_tuple().exponent)
    require(months(row['month'],row['plan_month'])==[row['month'],row['plan_month']],
            'Consecutive observation months')
    return row


def compatible(prior,half,qty,qty_half,rate,rate_half):
    """Closed display intervals. Products suffice because both levels and factors are positive."""
    require(prior>half>0 and qty>qty_half>0 and 100+rate>rate_half>0,'Positive support')
    lower = (prior-half)*(100+rate-rate_half)
    upper = (prior+half)*(100+rate+rate_half)
    return max(lower,100*(qty-qty_half))<=min(upper,100*(qty+qty_half))


def receipt(src,key,meta):
    p = src/(key+'.json')
    r = read(p)
    require(digest(p)==meta['receipt_sha256'] and r['key']==key and
            r['status']==meta['status']==200 and r['url']==r['redirect']==meta['source_url'] and
            r['time']==meta['fetched_utc'] and r['sha256']==meta['sha256'] and
            r['size']==meta['size'] and r['file']==meta['file'],'Local receipt '+key)


def page(folder,meta):
    from bs4 import BeautifulSoup
    f = folder/meta['file']
    require(f.stat().st_size==meta['size'] and digest(f)==meta['sha256'],'Archive '+f.name)
    return BeautifulSoup(f.read_bytes(),'html.parser')


def links(h,url):
    return {urljoin(url,a['href']) for a in h.select('a[href]')}


def articles(base,src):
    reg = read(REG)
    old = base/'生产决策_20261220/Mysteel'
    ref = read(OLD)
    sources = mapped(rows(old/'archive.csv',ref['private_sha256']['archive.csv']),'code')
    earlier = mapped(rows(old/'monthly.csv',ref['private_sha256']['monthly.csv']),'month')
    listed = set()
    for key,meta in reg['indexes'].items():
        receipt(src,key,meta)
        h = page(src,meta)
        require('供应' in h.title.get_text(),'Public production index')
        listed.update(links(h,meta['source_url']))
    collected = []
    for key,meta in reg['articles'].items():
        if meta['archive']=='extension':
            receipt(src,key,meta)
            folder = src
        else:
            folder = old/'原件'
            require(all(meta[k]==sources[key][k] for k in ('month','reported','source_url','sha256')),
                    'Previous release '+key)
        h = page(folder,meta)
        title = h.title.get_text(strip=True)
        require('Mysteel' in title and title.startswith('Mysteel数据')==(meta['series']=='survey'),
                'Publication type '+key)
        if key=='202509':
            listed.update(links(h,meta['source_url']))
        stamp, = re.findall(r'20\d\d-\d\d-\d\d\s\d\d:\d\d',h.get_text(' ',strip=True))
        require(stamp==meta['reported'] and datetime.strptime(stamp,'%Y-%m-%d %H:%M').strftime(
                '/%y%m%d%H/') in meta['source_url'],'Time and path')
        # Paragraphs exclude the generated summary on the June page. No thumbnail or chart input.
        block = h.select_one('#article-content') or h.select_one('#text')
        paragraphs = ''.join(s.get_text(strip=True) for s in block.select('p'))
        data = decode(paragraphs)
        t = data['month']
        y,m = map(int,t.split('-'))
        require(t==meta['month'] and date.fromisoformat(stamp[:10])>=date(y,m,monthrange(y,m)[1])
                and stamp[:7] in (t,data['plan_month']),'Observation and publication periods')
        if meta['series']=='survey':
            require('中国碳酸锂产量' in title and '调研国内排产' in paragraphs and
                    not re.search(r'新增.{0,35}样本|扩样|原样本|原口径|更正|修订|修正',paragraphs),
                    'Inspect definition or revision '+key)
        if key in sources:
            require(all(D(sources[key][k])==data[k] for k in FIELDS),'Prior article numbers '+key)
        collected.append(dict(code=key,**data,reported=stamp,series=meta['series'],
                              source_url=meta['source_url'],sha256=meta['sha256']))
    require(all(r['source_url'] in listed for r in collected if r['series']=='survey' and
                r['code'] not in sources),'Official article index')
    return collected,earlier


def vintages(releases):
    first,archive,counts = {},[],{}
    for t in LEVELS:
        dated = sorted([r for r in releases if r['month']==t],key=lambda r:r['reported'])
        require(dated and dated[0]['series']=='survey' and len({r['reported'] for r in dated})==len(dated),
                'Earliest explicit dated pair '+t)
        first[t] = dated[0]
        counts[t] = len(dated)
        for r in dated:
            different = [k for k in FIELDS if first[t][k]!=r[k]]
            archive.append(dict(**r,selected=r is first[t],difference='|'.join(different)))
    require(len(releases)==len(archive),'Unassigned release')
    return first,archive,counts


def pair(prior,actual):
    t = actual['month']
    require(prior['plan_month']==t and prior['reported']<actual['reported'] and
            prior['reported'][:7]<=t<=actual['reported'][:7],'Forecast before realization')
    q0,h0 = prior['actual_t'],prior['actual_half_t']
    q,f = actual['actual_t'],prior['planned_t']
    flags = [compatible(q0,h0,z[k+'_t'],z[p+'_half_t'],z[k+'_pct'],z[p+'_half_pp'])
             for z,k,p in ((prior,'planned','plan'),(actual,'actual','actual'))]
    return dict(month=t,prior_t=q0,planned_t=f,actual_t=q,plan_reported=prior['reported'],
                reported=actual['reported'],plan_url=prior['source_url'],source_url=actual['source_url'],
                plan_sha256=prior['sha256'],sha256=actual['sha256'],planned_pct=prior['planned_pct'],
                actual_pct=actual['actual_pct'],plan_half_t=prior['plan_half_t'],
                actual_half_t=actual['actual_half_t'],prior_half_t=h0,
                plan_half_pp=prior['plan_half_pp'],actual_half_pp=actual['actual_half_pp'],
                plan_rate_compatible=flags[0],level_rate_compatible=flags[1],
                plan_code=prior['code'],actual_code=actual['code'],unit='t',freq='month',
                rates='percent_mom',reported_zone='China_site_wall_time',
                pre_month=prior['reported'][:7]<t,actual_in_month=actual['reported'][:7]==t,
                plan_is_forecast=True,actual_is_forecast=False)


def overlap(panel,old):
    check = []
    for r in panel[:2]:
        m = r['month']
        prev = old[m]
        fields = [k for k in ('prior_t',*FIELDS) if D(prev[k])!=r[k]]
        check.append(dict(month=m,old_reported=prev['reported'],new_reported=r['reported'],
                          old_plan=prev['plan_reported'],new_plan=r['plan_reported'],
                          prior_code=prev['actual_code'],prior_plan_code=prev['plan_code'],
                          new_code=r['actual_code'],new_plan_code=r['plan_code'],
                          differences='|'.join(fields)))
    return check



def validate(info):
    check_hashes(info,FILES)
    reg = read(REG)
    src = reg['articles']
    require(len(reg['indexes'])==6 and len(src)==26 and len({x['sha256'] for x in src.values()})==26
            and len({x['source_url'] for x in src.values()})==26,'Distinct articles')
    require(info['coverage']==TARGET==months(*reg['period']) and info['bridge']==TARGET[:2]==reg['bridge']
            and info['target']==TARGET[1:],'Continuous survey calendar')
    dates = {}
    for t in LEVELS:
        dated = sorted((m['reported'],k) for k,m in src.items() if m['month']==t)
        require(info['counts'][t]==len(dated) and dated[0][1]==info['selected'][t]
                and src[dated[0][1]]['series']=='survey','Release order '+t)
        dates[t] = dated[0][0]
    stamps = {t:[dates[p],dates[t]] for p,t in zip(LEVELS[:-1],TARGET,strict=True)}
    require(info['posting_dates']==stamps and all(a<b for a,b in stamps.values()),
            'Available plan then reported production')
    require(info['pre_month']==[t for t,(a,b) in stamps.items() if a[:7]<t] and
            info['actual_in_month']==[t for t,(a,b) in stamps.items() if b[:7]==t],
            'Same-month and prior-month time stamps')
    require(info['clock_replaced']=={'new':dates['2025-08'],'old':src['202508c']['reported']}
            and dates['2025-08']<src['202508c']['reported'],'Previously available clock')
    require(not info['version_disagreements'] and not info['overlap_disagreements']
            and info['plan_incompatible']==['2025-08','2026-04']
            and info['actual_incompatible']==['2026-02'],'Preserve precision flags')
    require(set(info['local_sha256'])==set(TABLES) and
            all(re.fullmatch('[0-9a-f]{64}',v) for v in info['local_sha256'].values()),'Private files')
    return info


def run(base,src,out,publish=False):
    collected,old = articles(base,src)
    first,archive,counts = vintages(collected)
    panel = [pair(first[p],first[t]) for p,t in zip(LEVELS[:-1],TARGET,strict=True)]
    bridge = overlap(panel,old)
    require(bridge[0]['old_reported']==bridge[1]['old_plan']
            and bridge[0]['new_reported']==bridge[1]['new_plan']
            and bridge[0]['old_plan']==bridge[0]['new_plan']
            and bridge[1]['old_reported']==bridge[1]['new_reported'],'Bridge posting date')
    rec = dict(sha256_lf=fingerprints(FILES),coverage=TARGET,target=TARGET[1:],bridge=TARGET[:2],
               counts=counts,selected={t:r['code'] for t,r in first.items()},
               posting_dates={r['month']:[r['plan_reported'],r['reported']] for r in panel},
               pre_month=[r['month'] for r in panel if r['pre_month']],
               actual_in_month=[r['month'] for r in panel if r['actual_in_month']],
               clock_replaced=dict(old=bridge[0]['old_reported'],new=bridge[0]['new_reported']),
               version_disagreements=[r['code'] for r in archive if r['difference']],
               overlap_disagreements=[r['month'] for r in bridge if r['differences']],
               plan_incompatible=[r['month'] for r in panel if not r['plan_rate_compatible']],
               actual_incompatible=[r['month'] for r in panel if not r['level_rate_compatible']])
    tables = dict(zip(TABLES,[panel,archive,bridge],strict=True))
    info = validate(finish(private_directory(out),rec,tables))
    if publish:
        write_json(OUT,info)
    elif OUT.exists():
        require(info==read(OUT),'Different from the portable record')
    return info


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('base','src','out'):
        parser.add_argument('--'+flag,type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    print(run(**vars(parser.parse_args()))['local_sha256'])
