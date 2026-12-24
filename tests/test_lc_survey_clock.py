"""Independent checks of survey dates, matched changes and original-level exclusions."""
from copy import deepcopy
from datetime import date
from math import log
from pathlib import Path
import re
from statistics import correlation, covariance, stdev
import sys
import unittest

import numpy as np

from scripts.lc_evidence import survey_clock as sc
from scripts.lc_evidence.record import ROOT, digest, intake, months, read, require, rows


def near(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=2.e-11)


def changes(values):
    return [log(y/x) for x,y in zip(values,values[1:])]


def bounds(values):
    return [min(values),max(values)]


def pair_ranges(x,d):
    # Exclude by incidence of original endpoints. Never recalculate across a hole.
    pairs = list(zip(x,d,strict=True))
    single = [correlation(*zip(*(pairs[:i]+pairs[i+1:]))) for i in range(len(pairs))]
    endpoints = [correlation(*zip(*(r for j,r in enumerate(pairs) if i not in (j,j+1))))
                 for i in range(len(pairs)+1)]
    return bounds(single)+bounds(endpoints)


def windows(x,d,omit=None):
    # Every two-change observation has three distinct original level dates.
    points = [(a,b,c,e) for i,(a,b,c,e) in enumerate(zip(x,x[1:],d,d[1:]))
              if omit not in (i,i+1,i+2)]
    a,b,c,e = zip(*points)
    info = lambda u,v:[covariance(u,v),correlation(u,v)]
    return dict(after=info(b,c),before=info(a,e),
                accumulated=info([i+j for i,j in zip(a,b)],[i+j for i,j in zip(c,e)]),
                reversal=info([j-i for i,j in zip(a,b)],[j-i for i,j in zip(c,e)]),
                same_steel=correlation(a,c),same_smm=correlation(b,e),n=len(a))


def exclusion_bounds(x,d):
    tests = [windows(x,d,i) for i in range(len(d)+1)]
    return [bounds([v[k][1] for v in tests]) for k in ('reversal','accumulated')]+[
        bounds([v['after'][1]-v['before'][1] for v in tests])]


class SurveyClock(unittest.TestCase):
    def test_report(self):
        v = sc.validate(read(sc.OUT))
        g = {z['tag']:z for z in v['grid']}
        self.assertEqual(set(g),{'prior_month','next_month',*map(str,range(-4,5))})
        self.assertEqual(g['0']['span'],[0,0])
        self.assertEqual(g['next_month']['span'],[28,35])
        self.assertEqual(g['1']['span'],[7,14])
        near(g['next_month']['common14'],v['filters']['after'][1])
        near(g['0']['values'][0],v['filters']['concurrent'][1])
        self.assertNotAlmostEqual(g['next_month']['common14'],g['next_month']['values'][0])
        self.assertNotAlmostEqual(g['0']['common14'],g['0']['values'][0])
        self.assertNotAlmostEqual(g['4']['values'][0],g['next_month']['values'][0])
        self.assertEqual(v['remainder_months'],3)
        for edit in (lambda a:a['grid'].pop(),lambda a:a['contributions'].pop(),
                     lambda a:a['omit_common'].pop(),lambda a:a.update(calendar='0'*64)):
            t = deepcopy(v)
            edit(t)
            self.assertRaises(ValueError,sc.validate,t)

    def test_distinct_common_endpoints(self):
        x = [4.,-2.,7.,3.,1.,0.,9.]
        d = [3.,-9.,2.,4.,1.,6.,3.]
        w = windows(x,d)
        near(w['after'],sc.filtered(np.array(x),np.array(d))['after'])
        self.assertNotAlmostEqual(w['same_smm'],w['same_steel'])
        self.assertEqual([windows(x,d,i)['n'] for i in range(8)],[5,4,3,3,3,3,4,5])
        near(sc.stability(np.array(x),np.array(d)),pair_ranges(x,d))
        near(sc.cutouts(np.array(x),np.array(d)),exclusion_bounds(x,d))
        self.assertRaises(ValueError,sc.corr,np.ones(7),np.array(d))


def originals(base,v):
    """Cross-check the signed 207 table against dated weekly rows and each monthly article."""
    from bs4 import BeautifulSoup
    from openpyxl import load_workbook

    home = base/'第一阶段_产业依据与方程检验/研究复核'
    raw = intake(home,'lc_inventory.csv')
    book = base.parents[1]/'IC-DSGE/data/钴锂小金属行业周度数据库-20251016.xlsx'
    require(digest(book)==read(ROOT/'references/trade_inventory_bridge_20261210.json')[
        'source_workbook_sha256'],'Weekly archive')
    wb = load_workbook(book,read_only=True,data_only=True)
    try:
        table = list(wb['SMM碳酸锂周度产量库存&天数'].iter_rows(max_col=3,values_only=True))
        require(table[0][0]=='日期' and table[0][2]=='冶炼厂碳酸锂库存(吨)','SMM columns')
    finally:
        wb.close()
    smm = {}
    for item in raw:
        day,_,tonnes = table[int(item['source_row'])-1]
        key = day.date().isoformat()
        require(item['date']==key and float(item['smelter_t'])==tonnes and key not in smm,'SMM row')
        smm[key] = float(tonnes)
    cal = rows(base/'续期联合_20261223/市场核验B/calendar.csv',v['calendar'])
    pages = read(ROOT/'references/lc_evidence_plant_coverage_20261220.json')['monthly']
    head = {}
    for t in months('2024-05','2025-09'):
        meta = pages[t]
        path = base/'排产时点_20261220/库存口径/原件'/meta['file']
        require(digest(path)==meta['sha256'],'Original stock notice')
        page = BeautifulSoup(path.read_bytes(),'html.parser')
        article = page.select_one('#article-content').get_text('',strip=True)
        m = re.findall(r'(\d{4})年(\d{1,2})月，中国(?:冶炼)?厂家碳酸锂月度库存量为(\d+)吨',article)
        require(len(m)==1,'Unique stock period')
        yr,mo,stock = map(int,m[0])
        require(t==f'{yr}-{mo:02}' and meta['seen_label'] in page.get_text(' ',strip=True)
                and months(t,meta['seen_label'][:7])==[t,meta['seen_label'][:7]],'Period before release')
        endpoint = max(day for day in smm if day[:7]==t)
        sub = [r for r in cal if r['month']==t]
        require(len(sub)==12 and all(r['survey']==endpoint and float(r['smm'])==smm[endpoint]
                                  and float(r['mysteel'])==stock for r in sub),'207 labels / quantities')
        current, = [r for r in sub if r['slot']=='10']
        head[t] = current
    return smm,head


def moments(x,d,p,q,b):
    H = np.column_stack([np.ones(len(p)),p,q])
    U,_ = np.linalg.qr(H)
    A = np.column_stack([x,b])
    u,w = (A-U@(U.T@A)).T.tolist()
    return [correlation(x,d),correlation(x,q),correlation(x,p),correlation(u,w),
            correlation(x[:-1],q[1:]),correlation(x[1:],q[:-1])]


def local(base,folder):
    v = sc.validate(read(folder/'audit.json'))
    require(v==read(sc.OUT),'Published results')
    raw = rows(folder/'calendar.csv',v['local_sha256']['calendar.csv'])
    schedule = {(a['rule'],a['reference']):a for a in raw}
    require(len(schedule)==len(raw)==176,'Survey grid')
    smm,head = originals(base,v)
    rng = months('2024-04','2025-09')
    levels = rng[1:-1]
    days = sorted(smm)
    ends = [max(d for d in days if d[:7]==m) for m in rng]
    def values(key):
        return [float(head[t][key]) for t in levels]
    p = changes([s/c for s,c in zip(values('spot'),values('cpi'))])
    q,d = changes(values('q')),changes(values('mysteel'))
    b = [log(f/s) for f,s in zip(values('close'),values('spot'))][1:]
    near(moments(d,d,p,q,b),v['mysteel'])
    grid = {r['tag']:r for r in v['grid']}
    for tag,box in grid.items():
        shifts,stocks = [],[]
        for i,t in enumerate(levels,1):
            anchor = ends[i]
            if tag=='prior_month':
                day = ends[i-1]
            elif tag=='next_month':
                day = ends[i+1]
            else:
                day = days[days.index(anchor)+int(tag)]
            offset = (date.fromisoformat(day)-date.fromisoformat(anchor)).days
            r = schedule.pop((tag,t))
            require(day==r['date'] and int(r['days'])==offset,'Week index versus month')
            shifts.append(offset)
            stocks.append(smm[day])
        x = changes(stocks)
        near(bounds(shifts),box['span'])
        near(moments(x,d,p,q,b),box['values'])
        near(pair_ranges(x,d),box['omit'])
        near(correlation(x[:-1],d[:-1]),box['common14'])
    require(not schedule,'Spare dates')
    x = changes([smm[day] for day in ends[1:-1]])
    # Full panel and September 2024 level start, using two-change windows only within each.
    for name,start in [('filters',0),('late',levels.index('2024-09'))]:
        a,c = x[start:],d[start:]
        near([covariance(a,c),correlation(a,c)],v[name]['concurrent'])
        for k,value in windows(a,c).items():
            if k in ('after','before','reversal','accumulated'):
                near(value,v[name][k])
    # Same 14 steel changes (Jun 2024..Jul 2025), versus same 14 SMM changes (Jul 2024..Aug 2025).
    paired = windows(x,d)
    near(paired['same_steel'],grid['0']['common14'])
    near(paired['after'][1],grid['next_month']['common14'])
    # Match directly by stated calendar month independently of the paired-array offsets.
    smm_at = dict(zip(levels[1:],x,strict=True))
    steel_at = dict(zip(levels[1:],d,strict=True))
    earlier = months('2024-06','2025-07')
    later = months('2024-07','2025-08')
    require(set(earlier)|set(later)==set(steel_at)==set(smm_at) and paired['n']==14,
            'Two distinct 14-change supports')
    same = lambda dates:correlation([smm_at[t] for t in dates],[steel_at[t] for t in dates])
    near([same(earlier),same(later)],[paired['same_steel'],paired['same_smm']])
    near(correlation([smm_at[t] for t in later],[steel_at[t] for t in earlier]),paired['after'][1])
    omit = [windows(x,d,i) for i in range(16)]
    require([r['n'] for r in omit]==[13,12]+[11]*12+[12,13],'Joint physical-month exclusions')
    near([r['after'][1]-r['same_steel'] for r in omit],v['omit_common'])
    near(exclusion_bounds(x,d),v['drop_level'])

    # Partition each following calendar month into its ordered observations, allowing a fifth.
    blocks = []
    fifth = 0
    for m in levels[1:]:
        observations = [d0 for d0 in days if d0[:7]==rng[rng.index(m)+1]]
        increments = changes([smm[head[m]['survey']],*[smm[t] for t in observations]])
        require(4<=len(increments)<=5,'Four or five actual labels')
        fifth += int(len(increments)==5)
        blocks.append(increments+[0.]*(5-len(increments)))
    totals = [sum(z) for z in blocks]
    require(fifth==v['remainder_months'],'Fifth report')
    den = stdev(d)*stdev(totals)
    near([covariance(d,z)/den for z in zip(*blocks)],v['contributions'])
    near(correlation(totals,d),grid['next_month']['values'][0])
    print('Checked 176 dates, 11 rules, pair and level deletions, both cutoffs and all weekly terms.')
    print('Same 14 Mysteel: %.8f. Same 14 SMM: %.8f. Shared shifted: %.8f.' %
          (paired['same_steel'],paired['same_smm'],paired['after'][1]))


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
