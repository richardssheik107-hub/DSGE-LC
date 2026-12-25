"""Crosswalk the first offline survey package against previous vintages without replacement."""
import argparse
from collections import Counter
from decimal import Decimal
from pathlib import Path

from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,finish,mapped,months,
                     private_directory,read,require,rows,write_json)

DOC = ROOT/'references/lc_evidence_emp_steel_20261225.json'
OUT = VERIFY/DOC.name
PLAN = read(DOC)
OLD = {k:VERIFY/f'lc_evidence_{k}_20261225.json' for k in
       ('emp216_join','emp_market','emp_late','emp_validation','forecast_extension')}
FILES = [DOC,*OLD.values(),Path(__file__).resolve()]
QUANTITY = '碳酸锂产量与排产'
STOCK = '冶炼厂月库存'
DIRECT = '网页正文'
LOGIN = '登录页正文核对'
CROSS = '摘要与华安期货年报相符'


def check_bundle(folder):
    path = folder/'文件清单.sha256'
    require(digest(path)==PLAN['bundle_sha256'],'Changed receipt, register a new vintage')
    verified = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        sha,rel = line.split('  ',1)
        file = (folder/rel).resolve()
        require(file.is_relative_to(folder.resolve()) and rel not in verified and
                digest(file)==sha,'Receipt '+rel)
        verified[rel] = sha
    def table(key):
        f = '研究表/'+key+'.csv'
        return rows(folder/f,verified[f])
    raw = mapped(table('抓取索引'),'来源')
    for r in raw.values():
        require(verified[r['本地相对路径']]==r['SHA256'],'Original bytes')
    counts = {}
    for r in table('覆盖概览'):
        k = r['数据表']
        part = table(k)
        require(len(part)==int(r['记录数']) and all(x['来源'] in raw for x in part),'Survey '+k)
        counts[k] = dict(n=len(part),start=r['最早'],end=r['最晚'],
                         evidence=dict(Counter(v['证据'] for v in part)))
    data,selection = table('数值长表'),table('正文筛选表')
    def bag(q):
        return Counter(tuple(row.values()) for row in q)
    require(not (bag(selection)-bag(data)) and all(r['来源'] in raw for r in data)
            and all(r['证据'] in (DIRECT,LOGIN) for r in selection),'Evidence subset')
    return table,dict(files=len(verified),responses=len(raw),studies=counts,
                      surveys=sum(a['n'] for a in counts.values()),values=len(data),
                      screened=len(selection),evidence=dict(Counter(r['证据'] for r in data)))


def history(root,key,file):
    return mapped(rows(file,read(OLD[key])['local_sha256'][file.name]),'month')


def compare_schedule(table,old):
    printed = mapped(table(QUANTITY),'统计月')
    require(list(printed)==months('2026-01','2026-11'),'Plan period')
    login = mapped(table('登录核对'),'来源')
    monthly = {}
    for key,r in old.items():
        monthly[key] = dict(q_t=r['actual_t'],actual_time=r['reported'],actual_src=r['source_url'],
                      actual_basis='257',plan_t=r['planned_t'],plan_time=r['plan_reported'],
                      plan_src=r['plan_url'],plan_basis='257')
    matches = Counter()
    for t,r in printed.items():
        if r['证据']==LOGIN:
            x,y = login[r['来源']]['核对值'].split(' / ')
            require(Decimal(x)*10000==int(r['调研产量吨']) and
                    Decimal(y)*10000==int(r['下月计划吨']),'Transcription matches operator record')
        else:
            require(r['证据']==DIRECT,'Confirmed observation')
        for m,name,kind,qty in [(t,'actual','q_t','调研产量吨'),
                               (r['下月'],'plan','plan_t','下月计划吨')]:
            fresh = {kind:r[qty],name+'_time':r['发布时点'],name+'_src':r['来源']}
            if m in monthly and kind in monthly[m]:
                require(all(monthly[m][k]==value for k,value in fresh.items()),'Prior schedule '+m)
                matches[name] += 1
            else:
                monthly.setdefault(m,{}).update(fresh)
                monthly[m][name+'_basis'] = r['证据']
    execution = {v['统计月']:v for v in table('排产兑现对照') if v['品种']=='碳酸锂'}
    require(list(execution)==months('2026-02','2026-11'),'Paired months')
    for m,r in execution.items():
        a = monthly[m]
        require(a['q_t']==r['调研产量吨'] and a['plan_t']==r['排产吨'] and
                int(a['q_t'])-int(a['plan_t'])==int(r['实际减排产吨']) and
                (a['plan_time'][:7]<m)==(r['月初前已披露']=='是'),'Execution identity')
    return monthly,dict(matches)


def align_inventory(table,prior,tail):
    inventory = {}
    for m,v in prior.items():
        inventory[m] = dict(i_t=str(int(float(v['mysteel']))),i_time=v['published'],
                            i_src=v['stock_url'],i_basis='321')
    for m,v in tail.items():
        if m in inventory:
            require(inventory[m]['i_t']==v['stock'] and inventory[m]['i_src']==v['url'] and
                    inventory[m]['i_time']==v['published'],'321/330 junction')
        else:
            inventory[m] = dict(i_t=v['stock'],i_time=v['published'],i_src=v['url'],
                                i_basis='330' if v['stock'] else '330_missing')
    count = Counter()
    for r in table(STOCK):
        a = inventory[r['统计月']]
        require(a['i_src']==r['来源'] and a['i_time']==r['发布时点'],'Printed date and source')
        if a['i_t']:
            require(a['i_t']==r['数量吨'] and r['证据']==DIRECT,'Inventory overlap')
            count[a['i_basis']] += 1
        else:
            require(r['证据']==CROSS and '2026-12-22' in r['复核来源'],'Separate retrospective series')
            a.update(i_later_t=r['数量吨'],i_later_src=r['复核来源'],i_later_check='2026-12-22')
            count['secondary_only'] += 1
    return inventory,dict(count)

def build(root,steel,out):
    table,coverage = check_bundle(steel)
    previous = history(root,'forecast_extension',root.parent/'改期与市场_20261225/排产延续A/核验/monthly.csv')
    prior = history(root,'emp_market',root/'市场A/monthly.csv')
    joined = history(root,'emp216_join',root/'216联合A/calendar.csv')
    tail = history(root,'emp_validation',root/'后段核对A/inventory.csv')
    daily = history(root,'emp_validation',root/'后段核对A/calendar.csv')
    late = history(root,'emp_late',root/'工艺延后A/th_targets.csv')
    schedule,paired = compare_schedule(table,previous)
    inventory,merged = align_inventory(table,prior,tail)
    prices = table('216电池级月价')
    for p in prices:
        a = joined[p['月份']]
        require(abs(float(a['p216_lc_battery_wind_mean'])-float(p['日均价元每吨']))<=.005001
                and int(a['p216_lc_battery_wind_count'])==int(p['报价日数']),'216 monthly check')
    changes = []
    for m,r in schedule.items():
        a = dict(month=m,**r)
        a.update(inventory[m] if m in inventory else {})
        if m in prior:
            v = prior[m]
            a.update(primary_t=v['q'],stock_record=v['stock_url'])
        if m in late:
            v = late[m]
            if v['status']=='paired':
                a['primary_t'] = str(sum(int(v[c]) for c in ('sc','mica','salt')))
        if m in daily:
            v = daily[m]
            a.update(day=v['day'],contract=v['contract'],f_close=v['close'],f_settle=v['settle'],
                     before_quote=int(r['plan_time'][:10]<v['day']))
        a['pre_month'] = int(r['plan_time'][:7]<m)
        a['same_sample_warning'] = int(m=='2026-11')
        a['previous_flag'] = {'2026-02':'growth','2026-04':'plan_and_text',
                              '2026-06':'text_sign'}.get(m,'')
        if 'q_t' in r:
            a['gap_t'] = int(r['q_t'])-int(r['plan_t'])
            a['in_month_actual'] = int(r['actual_time'][:7]==m)
            a['strict_open_pair'] = int(LOGIN not in (r['plan_basis'],r['actual_basis']))
        j = max((t for t,v in inventory.items() if v['i_t'] and
                 v['i_time']<r['plan_time'] and t<m),default='')
        a['last_printed_stock_at_plan'] = j
        a['month_lag'] = len(months(j,m))-1 if j else ''
        a['opening_stock_visible'] = int(a['month_lag']==1)
        changes.append(a)
    cols = dict.fromkeys([k for r in changes for k in r],'')
    changes = [dict(cols,**r) for r in changes]
    by = mapped(changes,'month')
    require(list(by)==months('2025-08','2026-12'),'Continuous vintages')
    combined = []
    for t in months('2005-01','2026-12'):
        rec = joined[t].copy() if t in joined else dict(dict.fromkeys(joined['2026-07'],''),month=t)
        before = list(rec.values())
        rec.update({'supp_'+k:by.get(t,{}).get(k,'') for k in cols if k!='month'})
        require(list(rec.values())[:len(before)]==before,'Do not overwrite')
        combined.append(rec)
    new = [r for r in changes if '2026-07'<=r['month']<='2026-11']
    metrics = dict(pairs=len(new),pre_month=sum(r['pre_month'] for r in new),
          before_quote=sum(r['before_quote'] for r in new),negative=sum(r['gap_t']<0 for r in new),
          open_pair=sum(r['strict_open_pair'] for r in new),
          preceding_stock=sum(r['opening_stock_visible'] for r in new),
          last_month='2026-11',unmatched=['2026-12'])
    meta = dict(plan=PLAN,sha256_lf=fingerprints(FILES),coverage=coverage,
                matches=paired,stocks=merged,quote_checks=len(prices),new=metrics,
                columns=len(combined[0]),months=len(combined),joint_extension=0,
                retained=[len(joined),len(joined['2026-07'])],estimation=False)
    return finish(private_directory(out),meta,{'calendar.csv':combined,'survey.csv':changes})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and not v['estimation'] and v['joint_extension']==0 and
            v['retained']==[259,235] and v['months']==264 and v['quote_checks']==112,'Scope')
    c = v['coverage']
    require([c[k] for k in ('files','responses','surveys','values','screened')]==
            [241,211,181,335,179] and len(c['studies'])==10,'Archive')
    require(v['matches']=={'actual':6,'plan':5} and
            v['stocks']=={'321':7,'330':2,'secondary_only':3},'Previous evidence')
    require(v['new']['pairs']==5 and v['new']['open_pair']==2 and
            v['new']['pre_month']==1 and v['new']['negative']==3,'Updates')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','steel','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = validate(build(a.root,a.steel,a.out))
    if a.publish:
        write_json(OUT,v)
    else:
        require(v==read(OUT),'Reproduction')
