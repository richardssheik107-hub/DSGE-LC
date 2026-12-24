"""Reopen public monthly route tables, keeping each report vintage and any discrepancies."""
import argparse
from calendar import monthrange
from datetime import date
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
import re
import subprocess
from urllib.parse import urljoin

from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish,
                     months, private_directory, read, require, rows, write_json)

REG = ROOT/'references/lc_evidence_production_followup_20261225.json'
PLAN = ROOT/'references/lc_evidence_extension_plan_20261225.json'
EXPECTED = 'e7c64cc7096499856d8b58cff43bfe27eeda245cf1ef1da3e6eaa03fefb63f02'
OUT = VERIFY/REG.name
F192 = VERIFY/'lc_evidence_supply_frontier_20261223.json'
F236 = VERIFY/'lc_evidence_late_overlap_20261225.json'
PRIOR = ROOT/'references/lc_evidence_late_overlap_20261225.json'
FILES = [REG,PLAN,F192,F236,PRIOR,Path(__file__).resolve()]
TARGET = months('2026-02','2026-06')
ROUTES = ('sc','mica','salt','recycle')
COLS = (*ROUTES,'q','total')
RATES = ('sc_rate','mica_rate','salt_rate')
TABLES = ('levels.csv','vintages.csv','checks.csv','rates.csv')
DATE = re.compile(r'(20\d{2})/(\d{1,2})/(\d{1,2})\s+(.+)$')


def protocol():
    plan = read(PLAN)
    # The predeclared digest was taken on Windows, before the Git LF conversion.
    raw = PLAN.read_bytes()
    normalized = raw.replace(b"\r\n", b"\n")
    require(normalized.endswith(b"\n"), "Terminating newline")
    original = normalized[:-1]+b"\r\n"  # Only the final newline was CRLF.
    require(sha256(original).hexdigest()==EXPECTED and plan['window']==TARGET and
            plan['pair_months']==TARGET[1:],'Frozen extension')
    return read(REG)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = set()
        self.weekly = {}
        self.active = None
        self.awaiting = None
        self.posted = {}

    def handle_starttag(self,tag,attrs):
        if tag=='a' and 'href' in dict(attrs):
            self.active = urljoin('https://www.thqh.com.cn/',dict(attrs)['href'])
            self.hrefs.add(self.active)

    def handle_endtag(self,tag):
        if tag=='a':
            self.active = None

    def handle_data(self,data):
        hit = re.fullmatch(r'碳酸锂周报-(\d{8})',data.strip())
        if hit and self.active:
            self.awaiting = date.fromisoformat(hit[1]).isoformat()
            self.weekly[self.awaiting] = self.active
        elif self.awaiting and re.fullmatch(r"20\d{2}-\d{2}-\d{2}",data.strip()):
            self.posted[self.awaiting] = data.strip()
            self.awaiting = None


def archives(src,reg):
    """Read local originals only. Failed attempts are recorded but never used as evidence."""
    links,listed,posted = {},{},{}
    for key,meta in reg['sources'].items():
        f = src/(key+'.json')
        require(f.is_file() and digest(f)==meta['receipt_sha256'],'Source receipt '+key)
        r = read(f)
        require(r['key']==key and all(r.get(k)==meta.get(k) for k in
                ('url','file','time','sha256','size','status','error')),'Receipt fields '+key)
        if not r.get('file'):
            require(meta['role']=='timeout' and r['error']=='ReadTimeout','Missing source')
            continue
        file = src/r['file']
        require(file.stem==key and file.stat().st_size==meta['size'] and
                digest(file)==meta['sha256'] and r['redirect']==r['url'] and r['status']==200,
                'Source file '+key)
        if meta['role']=='index':
            parser = Links()
            parser.feed(file.read_text(encoding='utf8'))
            parser.close()
            links[key] = parser.hrefs
            if key in ('week1','page2'):
                listed.update(parser.weekly)
                posted.update(parser.posted)
    for meta in reg['sources'].values():
        if 'listed' in meta:
            require(meta['url'] in links[meta['listed']],'Unverified link '+meta['url'])
        if meta['role']=='monthly_report':
            require(listed[meta['issue']]==meta['url'] and posted[meta['issue']]==meta['index_date'],
                    'Dated report')
    require(min(k for k in listed if k>'2026-06-30')==reg['sources'][reg['chosen']]['issue'],
            'First visible issue after June')
    return sorted(listed)


def pages(path):
    data = subprocess.check_output(['pdftotext','-layout','-enc','UTF-8',str(path),'-'],
                                   stderr=subprocess.DEVNULL)
    return data.decode('utf8').split('\f')


def extract(text,issue):
    title = ''.join(text.split())
    require(all(x in title for x in ('碳酸锂月度产量','总产量同比环比锂辉石锂云母盐湖回收',
                                    '碳酸锂产量（吨）','SMM、iFinD、通惠期货研发部'))
            and not any(x in title for x in ('预测','预计','排产','计划','预估')),'Historical table')
    data = {}
    for line in text.splitlines():
        m = DATE.search(line)
        if not m:
            continue
        year,mm,dd = map(int,m.groups()[:3])
        day = date(year,mm,dd)
        month = day.isoformat()[:7]
        require(dd==monthrange(year,mm)[1] and month<issue[:7] and month not in data,'Closed month')
        fields = m[4].split()
        require(len(fields)==7 and all(re.fullmatch(r'-?\d+(?:\.\d+)?',z) for z in fields[1:3]),
                'Monthly columns')
        total = int(fields[0])
        sc,mica,salt,recycle = map(int,fields[3:])
        q = sc+mica+salt
        require(min(sc,mica,salt,recycle)>0 and q==total-recycle,'Monthly balance')
        data[month] = dict(sc=sc,mica=mica,salt=salt,recycle=recycle,q=q,total=total)
    require(data and list(data)==months(min(data),max(data))[::-1],'Descending monthly table')
    return data


def report(src,meta):
    doc = pages(src)
    issue = date.fromisoformat(meta['issue'])
    require(re.search(fr'{issue.year}年0?{issue.month}月0?{issue.day}日',''.join(doc[0].split())),
            'Cover date')
    p = meta['page']
    qty = extract(doc[p-1],meta['issue'])
    rt = doc[p]
    require('碳酸锂氢氧化锂锂辉石锂云母盐湖' in ''.join(rt.split()) and
            '锂盐开工率（%）' in ''.join(rt.split()), 'Operating rate columns')
    days = set()
    for line in rt.splitlines():
        row = DATE.search(line)
        if row:
            y,m,d = map(int,row.groups()[:3])
            key = f'{y}-{m:02}'
            values = list(map(int,row[4].split()))
            require(key in qty and key not in days and d==monthrange(y,m)[1] and
                    len(values)==5 and min(values)>=0 and max(values)<=100,'Monthly rate')
            qty[key].update(zip(RATES,values[-3:],strict=True))
            days.add(key)
    require(days==set(qty),'Rate dates')
    return qty


def hc_check(file):
    doc = pages(file)
    text = ''.join(doc[10].split())
    require('2026年6月5日' in ''.join(doc[0].split()) and '指标锂辉石锂云母盐湖回收' in text and
            '资料来源：SMM，海证期货研究所' in text,'Separate May cross-check')
    row, = [s.split('5月产量（吨）')[1].split() for s in doc[10].splitlines() if '5月产量（吨）' in s]
    sc,mica,salt,recycle = map(int,row)
    return dict(sc=sc,mica=mica,salt=salt,recycle=recycle)


def prior_tables(base,src,reg):
    first = read(PRIOR)['production']
    path = base/'第一阶段_产业依据与方程检验/研究复核/来源原件'/first['source']
    require(digest(path)==first['sha256']==reg['previous_sha256'],'March original')
    prior = report(path,dict(issue=first['date'],page=first['pages'][0]))
    results = {'march':prior}
    for key,meta in reg['sources'].items():
        if meta['role']=='monthly_report':
            results[key] = report(src/meta['file'],meta)
    # Published tables 192 and 236 are derivative checks, not additional survey providers.
    for label,ref,location,filename,begin in [
            ('192',F192,base/'高库存持续降载_20261223/产线边界_对照B','survey.csv','2025-06'),
            ('236',F236,src.parent/'后期核验A','levels.csv','2025-09')]:
        panel = rows(location/filename,read(ref)['local_sha256'][filename])
        require([a['month'] for a in panel]==months(begin,'2026-02'),'Prior reference interval')
        subset = {}
        for a in panel:
            route = {k:int(float(a[k])) for k in ROUTES}
            require(all(route[k]==float(a[k]) for k in ROUTES),'Reported integer tonnes')
            q = route['sc']+route['mica']+route['salt']
            subset[a['month']] = dict(**route,q=q,total=q+route['recycle'])
            if label=='192':
                subset[a['month']].update({k:int(float(a[k])) for k in RATES})
            require(all((k not in a or float(a[k])==value) and prior[a['month']][k]==value
                        for k,value in subset[a['month']].items()),'Original table mapping')
        results[label] = subset
    results['hc0605'] = {'2026-05':hc_check(src/'hc0605.pdf')}
    return results


def compare(selected,other,key,log):
    common = sorted(set(selected)&set(other))
    require(common and common==months(common[0],common[-1]),'Continuous comparison '+key)
    summary = {}
    for col in (*COLS,*RATES):
        covered = [t for t in common if col in other[t]]
        if not covered:
            continue
        require(covered==common,'Field support')
        errors = 0
        for t in covered:
            left,right = selected[t][col],other[t][col]
            errors += int(left!=right)
            log.append(dict(source=key,month=t,field=col,selected=left,comparison=right,
                            difference=left-right))
        summary[col] = errors
    return dict(begin=common[0],end=common[-1],n=len(common),mismatches=summary)


def validate(v):
    check_hashes(v,FILES)
    reg = protocol()
    selected = reg['sources'][reg['chosen']]
    require(v['selected']==reg['chosen']=='th0723' and v['source_sha256']==selected['sha256'] and
            v['months']==TARGET and v['missing']==[] and v['balanced']==len(TARGET) and
            v['issue']==selected['issue']=='2026-07-23' and v['listed']==selected['index_date'] and
            v['plan_sha256']==EXPECTED,'Selection and balance')
    require(v['issues']==sorted(set(v['issues'])) and
            min(t for t in v['issues'] if t>'2026-06-30')==v['issue'],'Weekly listing')
    spans = dict(march=('2024-02','2026-02'),th0420=('2024-02','2026-03'),
                 th0611=('2024-02','2026-05'),th0828=('2024-03','2026-06'),
                 hc0605=('2026-05','2026-05'))
    spans.update({'192':('2025-06','2026-02'),'236':('2025-09','2026-02')})
    require(set(spans)==set(v['overlap']),'Every check')
    count = 0
    for key,(start,end) in spans.items():
        z = v['overlap'][key]
        cols = ROUTES if key=='hc0605' else COLS if key=='236' else (*COLS,*RATES)
        require(z['begin']==start and z['end']==end and z['n']==len(months(start,end)) and
                list(z['mismatches'])==list(cols) and
                all(0<=x<=z['n'] for x in z['mismatches'].values()),'Field comparisons '+key)
        count += z['n']*len(cols)
    require(v['comparisons']==count and v['differences']==sum(sum(z['mismatches'].values())
            for z in v['overlap'].values()) and v['differences']==0,'Recheck discrepancies')
    require(set(v['local_sha256'])==set(TABLES) and
            all(len(z)==64 for z in v['local_sha256'].values()),'Private tables')
    return v


def run(base,src,out,publish=False):
    reg = protocol()
    issues = archives(src,reg)
    series = prior_tables(base,src,reg)
    key = reg['chosen']
    a = reg['sources'][key]
    data = series[key]
    require(all(t in data for t in TARGET) and max(data)==TARGET[-1],'Five closed production months')
    checks = []
    overlap = {k:compare(data,other,k,checks) for k,other in series.items() if k!=key}
    levels,rates,vintages = [],[],[]
    for t in TARGET:
        origin = dict(source_url=a['url'],sha256=a['sha256'],issue=a['issue'])
        levels.append(dict(month=t,**{k:data[t][k] for k in COLS},**origin,page=a['page']))
        rates.append(dict(month=t,**{k:data[t][k] for k in RATES},**origin,page=a['rate_page']))
    for k in ('march','th0420','th0611','th0723','th0828'):
        for t,r in sorted(series[k].items()):
            vintages.append(dict(source=k,month=t,**r))
    summary = dict(sha256_lf=fingerprints(FILES),plan_sha256=EXPECTED,selected=key,
                   issue=a['issue'],listed=a['index_date'],source_sha256=a['sha256'],issues=issues,
                   months=[r['month'] for r in levels],missing=[],
                   balanced=sum(r['q']==r['total']-r['recycle'] for r in levels),
                   overlap=overlap,comparisons=len(checks),differences=sum(z['difference']!=0 for z in checks))
    private_directory(out)
    tables = dict(zip(TABLES,[levels,vintages,checks,rates],strict=True))
    output = validate(finish(out,summary,tables))
    if publish:
        write_json(OUT,output)
    print('Selected',key,'months',output['months'],'comparisons',len(checks),
          'mismatches',output['differences'])
    return output


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for field in ('base','src','out'):
        cli.add_argument('--'+field,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
