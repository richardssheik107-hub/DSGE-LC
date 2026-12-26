"""Archive the 25 December login review as a new licensed vintage, without editing v1."""
import argparse
from collections import Counter
from decimal import Decimal
from pathlib import Path
import shutil
from zipfile import ZipFile

from scripts import archive_lc_data as base
from .record import (ROOT, VERIFY, read, require, rows, mapped, write_csv, write_json, digest,
                     fingerprints, check_hashes)

DOC = ROOT/'references/lc_evidence_delivery_vintage_20261226.json'
P = read(DOC)
OUT = VERIFY/DOC.name
CAT = ROOT/'data/catalog'
LATEST = CAT/'20261226'
FILES = [DOC,Path(__file__).resolve(),Path(base.__file__).resolve(),
         *(CAT/f for f in ['private_tables.csv','month_coverage.csv','receipts.json','survey_coverage.csv'])]
STOCK = '冶炼厂月库存'
WEEK = '分环节碳酸锂周库存'
BODY = '已核对登录正文'
CROSS = '摘要与华安期货年报相符'
ABSTRACT = '仅页面摘要，待核'
WAIT = '剩余待核51条'
ADDED = '登录正文数值'
TABLE = '全量数值长表'
SELECT = '正文筛选表'
SOURCE = '来源'
SUB = '10_surveys'
CODE = '20261226.1'


def keys(data):
    return {(x[SOURCE],x['指标'],x['统计期']) for x in data}


def compare(before,after,first,screened,details,trials):
    require(len(before)==len(after)==len(keys(after))==335,'One-to-one observations')
    confirmed = mapped([r for r in trials if r['核对结果']=='相符'],SOURCE)
    changed = []
    for a,b in zip(before,after,strict=True):
        require(a.keys()==b.keys() and all(a[k]==b[k] for k in a if k not in ('证据','备注')),
                'Different amounts, dates, units, sources or populations')
        if a['证据']!=b['证据']:
            require(a['证据'] in (CROSS,ABSTRACT) and b['证据']==BODY and b[SOURCE] in confirmed,
                    'Documented evidence upgrades only')
            changed.append(b)
    require(len(first)==179 and len(screened)==233 and keys(first)<=keys(screened) and
            len(keys(screened))==233 and all(a in after for a in screened),'Strict sample')
    require(len(details)==len(changed)==56 and keys(details)==keys(changed)
            and {a[SOURCE] for a in changed}==set(confirmed),'Transcription coverage')
    by = {(x[SOURCE],x['指标'],x['统计期']):x for x in before}
    for z in details:
        a = by[z[SOURCE],z['指标'],z['统计期']]
        require(z['核验状态']=='相符' and z['原证据']==a['证据'] and z['原数值']==a['数值']
                and Decimal(a['数值'])==Decimal(z['数值']) and z['单位']==a['单位']
                and z['发布时点']==a['发布时点'],'Transcribed number')
    for url,r in confirmed.items():
        q = [y for y in changed if y[SOURCE]==url]
        require(' / '.join(y['指标'] for y in q)==r['原始指标顺序'] and
                [Decimal(y['数值']) for y in q]==[Decimal(v.strip()) for v in r['登录正文'].split('/')]
                and all((base.date_range(y['统计期'])==base.date_range(r['统计期'])+1
                     if y['指标']=='下月计划吨' else y['统计期']==r['统计期']) and
                    y['发布时点']==r['发布时点'] and
                        y['区间终日']==r['区间终日'] and y['数据表']==r['类别'] for y in q),
                'Login article and aligned fields')
    omitted = [y for y in changed if y not in screened]
    require({confirmed[y[SOURCE]]['序号'] for y in omitted}=={'55','64'} and len(omitted)==2 and
            keys(screened)-keys(first)==keys(changed)-keys(omitted),'Review exclusions')
    return [dict(x,入选=int(x in screened),证据变化=confirmed[x[SOURCE]]['序号']) for x in changed]


def cell_value(c):
    return c.hyperlink.target if c.hyperlink else (c.value if c.value is not None else '')


def workbook(file,expected,source,actual):
    import openpyxl
    with ZipFile(file) as z:
        require(z.testzip() is None,'Workbook container integrity')
    w = openpyxl.load_workbook(file,read_only=False,keep_links=False)
    try:
        require(set(w.sheetnames)==set(expected)|set(source)|{'说明'} and len(w.sheetnames)==19,
                'All sheets')
        for name,items in {**expected,**source}.items():
            page = w[name]
            require([c.value for c in page[1]]==list(items[0]) and len(items)+1==page.max_row,
                    'Sheet schema '+name)
            data = []
            for cells,orig in zip(page.iter_rows(min_row=2),items,strict=True):
                row = orig.copy()
                for k,c in zip(orig,cells,strict=True):
                    x = cell_value(c)
                    if name in source and k in ('证据','备注','排产证据','产量证据'):
                        row[k] = str(x)
                    elif isinstance(x,(float,int)):
                        require(abs(Decimal(str(x))-Decimal(orig[k]))<Decimal('1e-9'),'Workbook number '+name)
                    else:
                        require(str(x)==orig[k],'Workbook text '+name+' '+k)
                if SOURCE in row and name in source:
                    require(row['证据']==actual[row[SOURCE]],'Evidence field '+name)
                data.append(row)
            if name in source:
                source[name] = data
    finally:
        w.close()


def copy_one(p,d,expected):
    require(digest(p)==expected,'Wrong source '+p.name)
    d.parent.mkdir(exist_ok=True,parents=True)
    with p.open('rb') as f,d.open('xb') as w:
        shutil.copyfileobj(f,w)
    require(digest(d)==expected,'Local copy '+p.name)


def original(steel,dest):
    folder = steel/'登录页复核_20261225晚'
    manifest = folder/'SHA256SUMS.txt'
    files = {}
    require(digest(manifest)==P['manifest'],'Updated login receipt')
    for line in manifest.read_text(encoding='utf-8-sig').splitlines():
        h,k = line.split('  ',1)
        require(Path(k).name==k and k not in files and (folder/k).resolve().parent==folder.resolve(),
                'Signed path')
        files[k] = h
    require(len(files)==8,'Signed inputs')
    for k,h in {**files,manifest.name:P['manifest']}.items():
        copy_one(folder/k,dest/k,h)
    name = '复测记录_20261226.csv'
    copy_one(steel/name,dest/name,P['retest'])
    retry = rows(dest/name)
    require(len(retry)==1 and retry[0]['序号']=='13' and retry[0]['本轮新增']=='0' and
            retry[0]['剩余待核']=='51','Channel still restricted')
    return files


def coverage(source,records,kept,trials):
    output = rows(CAT/'survey_coverage.csv')
    for row in output:
        name = row['专题']
        raw = source[name]
        freq = Counter(z['证据'] for z in raw)
        require(len(raw)==int(row['记录数']) and
                len([z for z in records if z['数据表']==name])==int(row['长表数值项']),'Stable series')
        row['原正文筛选项'] = row['正文筛选项']
        row['正文筛选项'] = str(sum(z['数据表']==name for z in kept))
        row['新增筛选项'] = str(int(row['正文筛选项'])-int(row['原正文筛选项']))
        row['本轮登录核对'] = str(freq[BODY])
        row['累计正文记录'] = str(freq[BODY]+freq['网页正文']+freq['登录页正文核对'])
        row['频道权限受限'] = str(sum(x['核对结果']=='正文权限受限' and x['类别']==name for x in trials))
        for value,k in zip(base.LEVELS,base.FIELDS,strict=True):
            row[k] = str(freq[value]+(freq[BODY] if k=='登录核对' else 0))
        require(sum(int(row[k]) for k in base.FIELDS)==len(raw),'Survey classification')
    return output


def calendar(v1,stock):
    data = rows(v1/'07_calendars/emp_steel_calendar.csv')
    index = mapped(data,'month')
    upgrades = []
    for item in stock:
        t,i = item['统计月'],item['数量吨']
        prev = index[t]
        require((prev['supp_i_time'],prev['supp_i_src'])==(item['发布时点'],item[SOURCE]),
                'Inventory release')
        if item['证据']==BODY:
            require(not prev['supp_i_t'] and prev['supp_i_later_t']==i,'Old corroboration')
            prev.update(supp_i_t=i,supp_i_basis=BODY)
            upgrades.append(t)
        else:
            require(prev['supp_i_t']==i,'Overlap')
    require(upgrades==['2026-09','2026-10','2026-11'],'Stock windows')
    updates = []
    for a in data:
        deadline = a['supp_plan_time']
        if not deadline:
            continue
        key = a['month']
        prior = [t for t,r in index.items() if t<key and r['supp_i_t'] and
                 r['supp_i_time'] and r['supp_i_time']<deadline]
        latest = max(prior,default=a['supp_last_printed_stock_at_plan'])
        if latest>a['supp_last_printed_stock_at_plan']:
            require(latest in upgrades,'Unexpected historical change')
            lag = base.date_range(key)-base.date_range(latest)
            updates.append(key)
            a.update(supp_last_printed_stock_at_plan=latest,supp_month_lag=lag,
                     supp_opening_stock_visible=int(lag==1))
    public = rows(CAT/'month_coverage.csv')
    for r in public:
        if r['month'] in upgrades:
            require(r['stock']=='later_check','Keep v1 interpretation')
            r['stock'] = 'manual'
    require(len(data)==len(public)==264 and updates==['2026-11','2026-12'],'Calendar changes')
    return data,public,updates


def validate(r):
    check_hashes(r,FILES)
    require(r['version']==CODE and r['articles']==181 and r['amounts']==335 and
            r['changed_amounts']==0 and r['notes_changed']==9 and
            r['confirmed']==24 and r['prior_abstracts']==21 and r['prior_secondary']==3 and
            r['login_values']==56 and r['selection']==[179,233] and
            r['selected_articles']==[98,120] and r['open_abstracts']==51 and
            r['body']==129 and r['doubt']==1 and r['access']==1,'Review count')
    require(r['changed_plan_clocks']==['2026-11','2026-12'] and
            r['retest_added']==0 and r['workbook_tabs']==19,'Release and scope')
    require(len(r['files'])>=26 and all(len(bytes.fromhex(h))==32 for h in r['files'].values()),
            'Archive signatures')
    return r


def verify(folder=None):
    result = validate(read(OUT))
    for k in ['month_coverage.csv','survey_coverage.csv']:
        require(digest(LATEST/k,True)==result['indexes'][k],'Public index '+k)
    series = rows(LATEST/'survey_coverage.csv')
    for column,target in [('记录数',181),('长表数值项',335),('累计正文记录',129),('本轮登录核对',24),
                          ('原正文筛选项',179),('正文筛选项',233),('新增筛选项',54),('仅摘要',51),
                          ('原文疑点',1),('频道权限受限',1)]:
        require(sum(int(z[column]) for z in series)==target,'Index total '+column)
    first,current = [rows(k/'month_coverage.csv') for k in [CAT,LATEST]]
    require(len(first)==len(current)==264,'Calendar size')
    for a,b in zip(first,current,strict=True):
        require(b==(dict(a,stock='manual') if a['stock']=='later_check' else a),'Index calendar')
    if folder:
        require(not folder.resolve().is_relative_to(ROOT),'Private folder')
        require(read(folder/'audit.json')==result,'Receipt must match')
        for k,h in result['files'].items():
            f = (folder/k).resolve()
            require(f.is_relative_to(folder.resolve()) and digest(f)==h,'Changed file '+k)
        for k,h in result['indexes'].items():
            require(digest(folder/k,True)==h,'Index mismatch')
        for row in rows(CAT/'private_tables.csv'):
            require(digest(folder/'baseline'/row['asset'])==row['sha256'],'Prior copy')
    return result


def build(study,dest,public):
    require(not dest.exists() and dest.resolve().is_relative_to(study.resolve()) and
            not dest.resolve().is_relative_to(ROOT),'Fresh private output')
    root = study/'钢联补充_20261225'
    v1 = dest/'baseline'
    base.prepare(study,v1)
    require(digest(v1/'receipts.json')==P['first_receipt'],'Prior version')
    folder = dest/'login_review'
    files = original(root,folder)
    def load(label):
        name = label+'.csv'
        return rows(folder/name,files[name])
    after,screened,details,trials,pending,total = [load(k) for k in
            (TABLE,SELECT,ADDED,'核对记录',WAIT,'复核概览')]
    confirmed = [z for z in trials if z['核对结果']=='相符']
    require(len(mapped(trials,SOURCE))==75 and [x for x in trials if not x['登录正文']]==pending
            and Counter(r['核对结果'] for r in pending)=={'本轮未访问':50,'正文权限受限':1},
            'Pending announcements')
    earlier = v1/'08_surveys'
    first,before = rows(earlier/(SELECT+'.csv')),rows(earlier/'数值长表.csv')
    changes = compare(before,after,first,screened,details,trials)
    evidence = {r[SOURCE]:r['证据'] for r in after}
    require(len(evidence)==181 and all(evidence[r[SOURCE]]==r['证据'] for r in after),'Unique notices')
    sheets = {'覆盖概览':total,'本次正文核对':confirmed,'待核51条':pending,'本轮数值':details,
              SELECT:screened,TABLE:after}
    book = {z['类别']:rows(earlier/(z['类别']+'.csv')) for z in total}
    for name in ['双工艺同日对照','排产兑现对照']:
        book[name] = rows(earlier/(name+'.csv'))
    workbook(folder/'钢联补充数据_登录核验版.xlsx',sheets,book,evidence)
    for r in book[WEEK]:
        require(int(r['合计吨'])==sum(int(r[k]) for k in ('锂盐厂吨','贸易商吨','材料厂及终端吨')),
                'Three locations')
    for r in book['排产兑现对照']:
        require(all(evidence[r[k+'来源']]==r[k+'证据'] for k in ['排产','产量']),'Plan links')
    surveys = coverage(book,after,screened,trials)
    data,public_months,updates = calendar(v1,book[STOCK])
    book.update({'数值长表':after,SELECT:screened,'本轮变更':changes,'复核概览':total})
    for k,v in book.items():
        write_csv(dest/SUB/(k+'.csv'),v)
    write_csv(dest/'calendar.csv',data)
    public_files = {}
    for name,series in [('month_coverage.csv',public_months),('survey_coverage.csv',surveys)]:
        path = dest/name
        with path.open('xb') as f:
            f.write(base.encoded(series))
        public_files[name] = digest(path,True)
    artifacts = [*folder.iterdir(),*(dest/SUB).iterdir(),dest/'calendar.csv']
    stats = Counter(evidence.values())
    signed = {f.relative_to(dest).as_posix():digest(f) for f in sorted(artifacts)}
    out = dict(version=CODE,sha256_lf=fingerprints(FILES),files=signed,indexes=public_files,
               articles=len(evidence),amounts=len(after),changed_amounts=0,login_values=len(changes),
               notes_changed=sum(z['备注']!=y['备注'] for z,y in zip(after,before,strict=True)),
               confirmed=len(confirmed),prior_abstracts=len({r[SOURCE] for r in details if r['原证据']==ABSTRACT}),
               prior_secondary=len({r[SOURCE] for r in details if r['原证据']==CROSS}),
               selection=[len(first),len(screened)],selected_articles=[len({r[SOURCE] for r in data})
                         for data in (first,screened)],body=sum(v for k,v in stats.items() if '正文' in k),
               open_abstracts=stats[ABSTRACT],doubt=stats['原文疑点，待核'],access=1,retest_added=0,
               changed_plan_clocks=updates,workbook_tabs=len(book)-4+len(sheets)+1)
    validate(out)
    write_json(dest/'audit.json',out)
    if public:
        for k in public_files:
            copy_one(dest/k,LATEST/k,digest(dest/k))
        write_json(OUT,out)
    verify(dest)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path)
    p.add_argument('--dest',type=Path)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    if a.study:
        require(a.dest is not None,'Fresh destination')
        build(a.study,a.dest,a.public)
    else:
        require(not a.public,'Use --public with full rebuild only')
        verify(a.dest)
    print(CODE,'verified', 'licensed files' if a.dest else 'public index only')
