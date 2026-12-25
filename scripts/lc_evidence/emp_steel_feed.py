"""Section 349. Reopen the local ore tables without importing any collection code."""
import argparse
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal as D
import json
from pathlib import Path
import re

from .record import (ROOT, VERIFY, check_hashes, digest, finish, fingerprints, mapped,
                     private_directory, read, require, rows, write_json)

PLAN = ROOT/'references/lc_evidence_emp_steel_feed_plan_20261225.json'
DESIGN = 'b9f92acc24bd648840c6b3c527b362230ac41b9ed049d1f8803a681cc625532d'
REG = PLAN.with_name('lc_evidence_emp_steel_feed_20261225.json')
OUT = VERIFY/REG.name
OLDER = PLAN.with_name('lc_evidence_sc_rawstock_20261225.json')
RECENT = PLAN.with_name('lc_evidence_emp_rawstock_20261225.json')
FILES = [PLAN,REG,OLDER,RECENT,VERIFY/OLDER.name,VERIFY/RECENT.name,Path(__file__).resolve()]
TABLES = {'processor':'外采矿盐厂月库存','port':'港口锂矿周库存',
          'trader':'贸易商锂矿周库存','ship':'澳矿发运至中国'}
GRADES = {'网页正文':'body','登录页正文核对':'manual','仅页面摘要，待核':'summary','原文疑点，待核':'issue'}
FIELDS = {'processor':['合计万吨','在厂万吨','在途万吨','户均万吨','七月起公告环比万吨'],
          'port':['国内港口实物万吨','其中镇江港万吨'],
          'trader':['现货万吨','可售万吨'],'ship':['发运万吨']}
MAIN = ('body',)
MAN = ('body','manual')
ALL = ('body','manual','summary')
T = D(10000)


def reg():
    require(digest(PLAN,True)==DESIGN,'Initial controls')
    return read(REG)


def manifest(src):
    cfg = reg()
    manifest_file = src/'文件清单.sha256'
    require(digest(manifest_file)==cfg['manifest_sha256'],'Use the archived first round')
    listed = {}
    for line in manifest_file.read_text('utf-8-sig').splitlines():
        h,name = line.split('  ',1)
        require(name not in listed,'Nonunique manifest name')
        listed[name] = h
    def file(name):
        path = (src/name).resolve()
        require(path.is_relative_to(src.resolve()) and path.suffix in ('.html','.csv') and
                digest(path)==listed[name],'Wrong archived input')
        return path
    inputs = {k:rows(file('研究表/'+k+'.csv')) for k in [*TABLES.values(),'登录核对',
              '抓取索引','数值长表','正文筛选表']}
    idx = mapped(inputs['抓取索引'],'来源')
    urls = [r['来源'] for k in TABLES.values() for r in inputs[k]]
    require(len(urls)==len(set(urls))==cfg['source_urls'],'Unique article keys')
    for url in urls:
        path = idx[url]['本地相对路径']
        require(listed[path]==idx[url]['SHA256'] and file(path).is_file(),'Index vs original')
    return inputs,idx


def archive_tables(inputs):
    refs = {}
    for k,name in TABLES.items():
        for r in inputs[name]:
            for key in FIELDS[k]:
                if r[key]:
                    refs[r['来源'],key] = (name,r)
    wide = {}
    for line in inputs['数值长表']:
        if line['数据表'] not in TABLES.values():
            continue
        key = line['来源'],line['指标']
        name,r = refs[key]
        require(name==line['数据表'] and key not in wide and line['单位']=='万吨' and
                D(line['数值'])==D(r[key[1]]) and line['统计期']==next(iter(r.values())) and
                line['区间终日']==r.get('终止日','') and line['样本家数']==r.get('样本家数','') and
                all(r[f]==line[f] for f in ('发布时点','频率','证据','备注')),'Long row vs topic')
        wide[key] = line
    require(set(refs)==set(wide),'All weekly and monthly columns covered')
    screened = [r for r in inputs['正文筛选表'] if r['数据表'] in TABLES.values()]
    require(len(set((r['来源'],r['指标']) for r in screened))==len(screened) and
            all(wide[r['来源'],r['指标']]==r for r in screened),'Screen is subset')
    return len(wide),len(screened)


def half(v):
    return D(5).scaleb(v.as_tuple().exponent-1)


def interval(q):
    return max(D(0),q-half(q)),q+half(q)


def share(sale,total):
    lo,hi = interval(sale)
    a,b = interval(total)
    require(a>0 and lo<=b,'Saleable fraction')
    return lo/b,min(D(1),hi/a)


def trend(left,right):
    a,b = left
    c,d = right
    return 1 if c>b else -1 if d<a else 0


def compatible(before,after,change):
    if change is None:
        return None
    change_half = D(0) if change==0 else half(change)
    return abs(after-before-change)<=half(before)+half(after)+change_half


def one(expr,text):
    m = re.search(expr,text)
    require(m,'Missing original field '+expr[:18])
    return m


def sign(tail):
    a = re.match(r'[，,。；]?环比(?:上周)?(增加减少|上升|增加|累积|减少|下降|不变|持平)([\d.]+)?',tail)
    if not a or a[1]=='增加减少':
        return None
    if a[1] in ('不变','持平'):
        return D(0)
    return D(a[2])*(1 if a[1] in ('增加','上升','累积') else -1)


def html_text(file,r):
    from lxml import html
    doc = html.fromstring(file.read_text('utf8'))
    require(r['发布时点'] in doc.text_content(),'Page time')
    direct = ''.join(''.join(x.text_content().split()) for x in doc.xpath('//*[@id="article-content"]/p'))
    summary = ''.join(''.join(doc.xpath('//meta[@name="description"]/@content')).split())
    title = ''.join(doc.xpath('//title/text()'))
    g = GRADES[r['证据']]
    require(bool(direct)==(g in ('body','issue')),'Published text or metadata only')
    return direct or summary,title


def extract(k,r,source,login):
    txt,title = html_text(source,r)
    day = next(iter(r.values()))
    end = r.get('终止日',day)
    grade = GRADES[r['证据']]
    d = date.fromisoformat(day+'-01' if k=='processor' else day)
    stamp = date.fromisoformat(r['发布时点'][:10])
    require(stamp>=date.fromisoformat(end+'-01' if k=='processor' else end) and
            stamp.year==d.year==2026 and r['频率']==('月' if k=='processor' else '周'),
            'Disclosure clock')
    n = r.get('样本家数','')
    x = y = mean = pipe = change = subchange = None
    duration = None
    note = ''
    if k=='processor':
        require(f'{d.year}年{d.month}月外采矿锂盐厂锂矿库存' in title and
                re.search(fr'{d.month}月(?:调研)?{n}家外采矿锂盐厂',txt),'Factory month')
        if d.month==6:
            mean = D(one(r'平均锂矿库存为([\d.]+)万吨',txt)[1])
        else:
            m = one(r'锂矿库存为：?([\d.]+)万吨',txt)
            x = D(m[1])
            if d.month<=5:
                y = D(one(r'在厂库存([\d.]+)万吨',txt)[1])
                pipe = D(one(r'在途（[^）]+）库存为([\d.]+)万吨',txt)[1])
                note = 'arrival_week' if '一周内到厂' in txt else 'unspecified_transit'
            else:
                change = sign(txt[m.end():])
                require(change is not None,'Processor release change')
        days = re.search(r'平均锂矿库存天数为([\d.]+)天',txt)
        require((D(days[1]) if days else None)==(D(r['天数']) if r['天数'] else None),'Days')
        amounts = [x,y,pipe,mean,change]
    elif k in ('port','trader'):
        dd = one(r'0?(\d+)月0?(\d+)日',txt)
        require((int(dd[1]),int(dd[2]))==(d.month,d.day),'Weekly date')
        if k=='port':
            m = one(r'国内港口锂精?矿(?:实物)?库存为([\d.,]+)万吨',txt)
            if ',' in m[1]:
                require(grade=='issue' and not r[FIELDS[k][0]],'No inferred decimal')
                note = 'malformed_national'
            else:
                x = D(m[1])
            sub = one(r'镇江港库存为?([\d.]+)万吨',txt)
        else:
            require(n+'家样本锂矿贸易商' in txt,'Traders')
            m = one(r'锂矿现货库存为?([\d.]+)万吨',txt)
            x = D(m[1])
            sub = one(r'可售库存为?([\d.]+)万吨',txt)
            note = 'previous_unusable' if '原口径' in txt else ''
        y = D(sub[1])
        if x is not None:
            require(x>=y,'Component')
        if k=='trader':
            require(abs(y*100/x-D(r['可售比例百分数']))<=D('0.005'),'Saleable share')
        change,subchange = sign(txt[m.end():]),sign(txt[sub.end():])
        amounts = [x,y]
    else:
        t = one(r'(\d{4})年(\d+)月(\d+)日[-至](\d+)月(\d+)日',txt)
        a,b,c,h,j = map(int,t.groups())
        require(date(a,b,c)==d and date(a,h,j).isoformat()==end,'Shipping endpoints')
        duration = (date(a,h,j)-d).days+1
        require(duration==int(r['天数']) and duration>=1,'Inclusive days')
        m = one(r'澳洲锂精矿发运至中国总量为?([\d.]+)万吨',txt)
        x = D(m[1])
        change = sign(txt[m.end():])
        note = 'conflicting_change_text' if '增加减少' in txt else (
               'heading_typo' if '增减少' in txt else '')
        amounts = [x]
    for key,computed in zip(FIELDS[k],amounts,strict=True):
        require((D(r[key]) if r[key] else None)==computed,'Source vs table '+k+' '+day+' '+key)
    if grade=='manual':
        receipt = login[r['来源']]
        values = [D(z.strip()) for z in receipt['核对值'].split('/')]
        require(values==[D(n),x,change if k=='processor' else y] and
                receipt['核对日期']=='2026-12-25','Authenticated note vs summary')
    return dict(series=k,begin=day,end=end,issued=r['发布时点'],grade=grade,count=n,
                total=x,part=y,transit=pipe,average=mean,release_change=change,part_change=subchange,
                period_days=duration,days=r.get('天数','') if k=='processor' else '',scope_note=note,
                source=r['来源'],source_sha256=digest(source))


def earlier(study,run,observations):
    one = study/'供给扩张_20261225/原料库存A/核验/mysteel.csv'
    two = run/'矿料核对B/external_sample.csv'
    q1 = rows(one,read(VERIFY/OLDER.name)['local_sha256'][one.name])
    q2 = rows(two,read(VERIFY/RECENT.name)['local_sha256'][two.name])
    a = mapped([r for r in q1 if r['coverage']=='current' and r['month']>='2026-01'],'month')
    b = mapped(q2,'month')
    old = read(OLDER)['series']
    late = read(RECENT)['downloaded']
    out = []
    prior_urls = {r['url'] for r in [*old.values(),*late.values()]}
    for r in observations:
        month = r['begin']
        n = 0
        s = 0
        if r['series']!='processor':
            require(r['source'] not in prior_urls,'Previously observed weekly source')
            label = 'new_source'
        else:
            if month in a:
                ref = a[month]
                require(ref['issued']==r['issued'][:10] and ref['firms']==r['count'] and
                        old[ref['source']]['url']==r['source'],'Prior release')
                for key,col in [('total','gross_t'),('part','plant_t'),('transit','pipeline_t'),
                                ('average','mean_t'),('days','days')]:
                    if r[key] in (None,''):
                        require(not ref[col],'Previously observed')
                        continue
                    v = D(r[key]) if key=='days' else T*r[key]
                    require(v==D(ref[col]),'Overlapping January-June values')
                    n += 1
            if month in b:
                ref = b[month]
                require(ref['published']==r['issued'] and late[ref['source']]['url']==r['source'],
                        'Late publication')
                if ref['scope']!='no_direct_paragraph':
                    require(ref['firms']==r['count'],'Overlap sample')
                    for key,col in [('total','aggregate_t'),('average','average_t'),
                                    ('release_change','change_t')]:
                        if r[key] is not None:
                            require(T*r[key]==D(ref[col]),'Overlapping June-August values')
                            s += 1
                        else:
                            require(not ref[col],'Missing overlapping field')
                else:
                    require(r['grade']=='manual','No prior body and new note')
            require(month in a or month in b,'Unlinked monthly source')
            label = 'already_numeric' if n+s else 'new_manual_number'
        out.append(dict(series=r['series'],period=month,grade=r['grade'],matched_297=n,
                        matched_334=s,increment=label,source=r['source']))
    return out


def second_round(src,idx,traders):
    from lxml import html
    cfg = reg()['second_round_check']
    branch = src/'第二轮核验'
    lines = (branch/'二轮访问.jsonl').read_text('utf-8-sig').splitlines()
    notes = [json.loads(line) for line in lines if line.strip()]
    file = branch/cfg['file']
    require(digest(file)==cfg['sha256'] and any(r.get('url')==cfg['url'] and
            r.get('file')==cfg['file'] and r.get('sha256')==cfg['sha256'] and
            r.get('status')==200 and r.get('blocked') is False for r in notes),
            'Second archive file integrity')
    record = mapped(traders,'begin')[cfg['period']]
    original = src/idx[record['source']]['本地相对路径']
    a = html.fromstring(file.read_text('utf8')).xpath('//span[@class="summary-text"]/text()')
    b = html.fromstring(original.read_text('utf8')).xpath('//meta[@name="description"]/@content')
    require(record['grade']=='summary' and a and b and ''.join(a).strip()==''.join(b).strip(),
            'Summary only reproduced by the second archive')
    return dict(identical_summary=1,new_periods=0,new_bodies=0)


def matched(u,v):
    if u['series']!=v['series'] or u['count']!=v['count']:
        return 'membership'
    k = u['series']
    if u['total'] is None or v['total'] is None:
        return 'no_balance'
    if k=='processor':
        a,b = date.fromisoformat(u['begin']+'-01'),date.fromisoformat(v['begin']+'-01')
        if (a.replace(day=28)+timedelta(days=4)).replace(day=1)!=b:
            return 'gap'
        if u['scope_note']!=v['scope_note']:
            return 'scope'
    else:
        gap = (date.fromisoformat(v['begin'])-date.fromisoformat(u['end'])).days
        if k=='ship':
            if u['period_days']!=7 or v['period_days']!=7:
                return 'nonweek'
            if gap!=1:
                return 'gap'
        elif gap!=7:
            return 'gap'
    return 'aligned'


def compare(u,v):
    k = u['series']
    valid = matched(u,v)
    grades = {u['grade'],v['grade']}
    tier = next((t for t in ('issue','summary','manual','body') if t in grades))
    flags = dict(total_sign=None,part_sign=None,share_sign=None,change_valid=None,part_change_valid=None,
                 change_exact=None)
    if valid=='aligned':
        a,b = u['total'],v['total']
        flags.update(total_sign=trend(interval(a),interval(b)),
                     change_valid=compatible(a,b,v['release_change']),
                     change_exact=None if v['release_change'] is None else b-a==v['release_change'])
        if u['part'] is not None and v['part'] is not None:
            c,d = u['part'],v['part']
            flags.update(part_sign=trend(interval(c),interval(d)),
                         part_change_valid=compatible(c,d,v['part_change']))
            if k=='trader':
                flags['share_sign'] = trend(share(c,a),share(d,b))
    return dict(series=k,left=u['begin'],right=v['begin'],grade=tier,status=valid,**flags)


def counts(pairs,x,y):
    rows_ = [z for z in pairs if z[x] is not None and z[y] is not None]
    opposite = sum(z[x]*z[y]<0 for z in rows_)
    agreement = sum(z[x]*z[y]>0 for z in rows_)
    return dict(n=len(rows_),same=agreement,opposite=opposite,unclear=len(rows_)-opposite-agreement)


def group(pairs,allowed):
    good = [p for p in pairs if p['status']=='aligned' and p['grade'] in allowed]
    by = {k:[p for p in good if p['series']==k] for k in TABLES}
    port = mapped(by['port'],'right')
    synced = [dict(port=port[p['right']]['total_sign'],sale=p['part_sign'],trade=p['total_sign'])
              for p in by['trader'] if p['right'] in port and port[p['right']]['left']==p['left']]
    release = {k:dict(n=len(lines),checked=sum(v['change_valid'] is not None for v in lines),
                      exact=sum(v['change_exact'] is True for v in lines),
                      inconsistent=sum(v['change_valid'] is False for v in lines),
                      parts_checked=sum(v['part_change_valid'] is not None for v in lines),
                      parts_inconsistent=sum(v['part_change_valid'] is False for v in lines))
               for k,lines in by.items()}
    return dict(adjacent=release,trade_sale=counts(by['trader'],'total_sign','part_sign'),
                trade_share=counts(by['trader'],'total_sign','share_sign'),
                port_trader=counts(synced,'port','trade'),port_sale=counts(synced,'port','sale'))


def overall(data,contrast,pairs,n,screen):
    result = {}
    for k,group_rows in data.items():
        series = [r for r in pairs if r['series']==k]
        stamps = [z['issued'][:10] for z in group_rows]
        stats = dict(periods=len(group_rows),first=group_rows[0]['begin'],last=group_rows[-1]['end'],
                     grade=dict(Counter(r['grade'] for r in group_rows)),
                     spacing=dict(Counter(p['status'] for p in series)),
                     release_range=[min(stamps),max(stamps)])
        if k=='processor':
            components = [s for s in group_rows if s['part'] is not None and s['transit'] is not None]
            stats.update(splits=len(components),component_sums=sum(compatible(s['part'],s['total'],s['transit'])
                         for s in components),average_only=sum(s['average'] is not None for s in group_rows),
                         later_month_release=sum(s['begin']<s['issued'][:7] for s in group_rows),
                         reported_days=sum(bool(s['days']) for s in group_rows))
        elif k=='ship':
            stats.update(seven_day=sum(r['period_days']==7 for r in group_rows),
                         overlap_neighbors=sum(u['end']>=v['begin'] for u,v in zip(group_rows,group_rows[1:])),
                         notes=dict(Counter(s['scope_note'] for s in group_rows if s['scope_note'])),
                         posting_lags_days=sorted({(date.fromisoformat(r['issued'][:10])-
                                                  date.fromisoformat(r['end'])).days for r in group_rows}))
        else:
            stats.update(valid_totals=sum(r['total'] is not None for r in group_rows),
                         consecutive_gaps_days=sorted({(date.fromisoformat(v['begin'])-
                                    date.fromisoformat(u['end'])).days for u,v in zip(group_rows,group_rows[1:])}))
        result[k] = stats
    return dict(sha256_lf=fingerprints(FILES),first_round_values_only=True,coverage=result,
                long_columns=n,screened_columns=screen,
                increment=dict(Counter(r['increment'] for r in contrast)),
                checks_297=sum(r['matched_297'] for r in contrast),
                checks_334=sum(r['matched_334'] for r in contrast),
                same_factory_month_new=0,operating_hours_or_plant_receipts=0,
                original=group(pairs,MAIN),with_manual=group(pairs,MAN),with_summary=group(pairs,ALL))


def run_all(study,run,out):
    source = study/'钢联补充_20261225'
    inputs,index = manifest(source)
    n,screen = archive_tables(inputs)
    login = mapped(inputs['登录核对'],'来源')
    data,obs,pairs = {},[],[]
    for k,label in TABLES.items():
        group_rows = [extract(k,r,source/index[r['来源']]['本地相对路径'],login) for r in inputs[label]]
        require([z['begin'] for z in group_rows]==sorted({z['begin'] for z in group_rows}),'Dates')
        data[k] = group_rows
        obs.extend(group_rows)
        pairs.extend(compare(u,v) for u,v in zip(group_rows,group_rows[1:]))
    contrast = earlier(study,run,obs)
    report = overall(data,contrast,pairs,n,screen)
    report['second_round'] = second_round(source,index,data['trader'])
    return finish(private_directory(out),report,
                  {'offline.csv':obs,'increments.csv':contrast,'pairs.csv':pairs})


def validate(v):
    check_hashes(v,FILES)
    reg()
    require(v['first_round_values_only'] and v['long_columns']==153 and v['screened_columns']==89
            and v['increment']==dict(already_numeric=8,new_manual_number=3,new_source=76) and
            (v['checks_297'],v['checks_334'])==(17,5) and
            v['second_round']==dict(identical_summary=1,new_periods=0,new_bodies=0),'Incremental sources')
    require(v['same_factory_month_new']==v['operating_hours_or_plant_receipts']==0,'No factory exposure')
    c = v['coverage']
    require(c['processor']['component_sums']==c['processor']['splits']==5 and
            c['processor']['average_only']==1 and c['processor']['later_month_release']==3 and
            c['processor']['reported_days']==1 and c['ship']['overlap_neighbors']==3 and
            c['ship']['seven_day']==22,'Disclosure scopes')
    grades = {'processor':dict(body=8,manual=3),'trader':dict(body=14,manual=1,summary=11),
              'port':dict(body=13,issue=1,summary=12),'ship':dict(body=11,summary=13)}
    for k,g in grades.items():
        require(c[k]['grade']==g and c[k]['periods']==sum(g.values()),'Evidence source')
    for section,ns,conflicts in [('original',[3,11,12,6],[0,0,0,0]),('with_manual',[6,11,12,6],[0,0,0,0]),
                                 ('with_summary',[6,22,23,16],[0,0,1,2])]:
        a = v[section]['adjacent']
        require([a[k]['n'] for k in TABLES]==ns and [a[k]['inconsistent'] for k in TABLES]==conflicts
                and all(s['parts_inconsistent']==0 and s['exact']+s['inconsistent']<=s['checked']<=s['n']
                        for s in a.values()),'Weekly comparisons')
    main = v['original']
    require(main['port_trader']==dict(n=10,same=5,opposite=4,unclear=1) and
            main['trade_share']==dict(n=12,same=6,opposite=2,unclear=4) and
            main['port_sale']==dict(n=10,same=4,opposite=4,unclear=2) and
            main['trade_sale']==dict(n=12,same=10,opposite=0,unclear=2),'No substitution')
    require(set(v['local_sha256'])=={'offline.csv','increments.csv','pairs.csv'},'Private output names')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    v = validate(run_all(args.study,args.run,args.out))
    if args.publish:
        write_json(OUT,v)
    elif OUT.exists():
        require(v==read(OUT),'Full audit changed')
    print(v['increment'],v['original']['port_trader'],v['second_round'])
