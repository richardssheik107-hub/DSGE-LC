"""Independent clocks and formed-change deletions for the four-month extension.

python -B -m tests.test_lc_recent_four --local BASE NIGHT
reads the authorized workbooks, market bars and archived small tables only.
"""
import json
from datetime import datetime
from itertools import combinations, product
from math import log
from pathlib import Path
from statistics import correlation
import sys
import unittest

import numpy as np

from scripts.lc_evidence import recent_four as rf
from scripts.lc_evidence.record import VERIFY, digest, mapped, months, read, require, rows


EARLY = months('2024-05', '2026-02')
LATE = months('2026-02', '2026-06')
LABELS = 'pq pi pb qi qb ib lag_qi'.split()
CLOCKS = list(product(range(1, 11), ('close', 'settlement')))


def near(x, y):
    np.testing.assert_allclose(x, y, rtol=0., atol=2.e-11, equal_nan=False)


def public():
    v = rf.validate(read(rf.OUT))
    plan = v['plan']
    require(plan['pre']['window'] == LATE and v['calendar'] == LATE[1:] and
            plan['pre']['pair_months'] == LATE[1:] and plan['early'] == 21 and plan['post'] == 4 and
            plan['primary'] == '10_close' and plan['labels'] == LABELS and
            list(product(plan['clocks'], plan['fields'])) == CLOCKS, 'Calendar and scores')
    require(v['registered'] == '02db4ca7a3a84221ec0c2e1e159f14c2f9622906a127cc33f6f8dead8cfee78d' and
            set(v['summary']) == {'prior','followup','omit'} and
            set(v['local_sha256']) == {'clock_summary.csv'}, 'Protocol')
    for k, summary in v['summary'].items():
        lo, hi, pos = (np.asarray(summary[f]) for f in ('low','high','positive'))
        n = 80 if k == 'omit' else 20
        require(np.all((lo > 0) == (pos == n)) and np.all((hi <= 0) == (pos == 0)), 'Sign counts')
        if k == 'omit':
            require('primary' not in summary and len(lo) == 6 and pos[3]%20 == 0, 'Omit only six pairs')
        else:
            primary = np.asarray(summary['primary'])
            require(primary.shape == (7,) and np.all(lo<=primary) and np.all(primary<=hi), 'Primary')
            near(lo[[3,6]], hi[[3,6]])
    prior = read(rf.rm.OUT)['market']['full']
    require(prior['n'] == 21, 'Previous window')
    near(np.array(prior['primary'])[[0,1,6,4,5,3]], np.array(v['summary']['prior']['primary'])[[0,1,2,3,5,6]])
    return v


def statistics(panel, dropped=-1):
    # Remove a formed change, never delete the level and bridge the gap.
    sample = [row for i,row in enumerate(panel) if i != dropped]
    columns = list(zip(*sample))
    values = [correlation(x,y) for x,y in combinations(columns,2)]
    if dropped == -1:
        values.append(correlation(columns[2][:-1], columns[1][1:]))
    return values


class RecentFour(unittest.TestCase):
    def test_public(self):
        v = public()
        self.assertEqual(v['summary']['followup']['positive'], [18,0,13,20,11,6,20])
        self.assertEqual(v['summary']['omit']['positive'], [68,26,54,60,49,30])

    def test_separate_change_blocks(self):
        rng = np.random.default_rng(202612250253)
        key = '10_close'
        earlier, later = rng.normal(size=(21,4)), rng.normal(size=(4,4))
        later[1:,1] = later[:-1,2]
        old, new = {key:earlier}, {key:later}
        report, table = rf.report(old,new)
        near(report['prior']['primary'], statistics(earlier))
        near(report['followup']['primary'], statistics(later))
        near(report['followup']['primary'][-1], 1.)
        for j, u in enumerate(table[2:]):
            self.assertEqual((u['dropped'],u['lag_qi']), (j,''))
            near([u[k] for k in LABELS[:6]], statistics(later, j))
        self.assertRaises(ValueError, rf.score, np.vstack((earlier,later)))
        self.assertRaises(ValueError, rf.score, later[1:])


def archive(folder, name, certificate):
    return rows(folder/name, read(certificate)['local_sha256'][name])


def quantities(base, night):
    old = archive(base/'续期联合_20261223/市场核验B','calendar.csv',
                  VERIFY/'lc_evidence_market_joint_20261223.json')
    first = {r['month']:r for r in old if r['slot']=='10'}
    mid = mapped(archive(night/'后期核验A','levels.csv',rf.prod.F236), 'month')
    stock = mapped(archive(night/'调查扩展A/月度','articles.csv',rf.plant.se.OUT), 'month')
    q = mapped(archive(night/'产量延续A/核验','levels.csv',rf.prod.OUT), 'month')
    i = mapped(archive(night/'调查延续A/月度','late.csv',rf.plant.OUT), 'month')
    require(list(q) == list(i) == LATE and list(mid) == EARLY[-6:] and list(first) == EARLY[:17],
            'Observation months')
    for t, r in first.items():
        require(int(float(r['mysteel'])) == int(stock[t]['stock_mysteel']), 'Early survey')
    require(float(first['2025-09']['q']) == float(mid['2025-09']['q']), 'September overlap')
    feb = LATE[0]
    require(all(float(mid[feb][k]) == float(q[feb][k]) for k in ['sc','mica','salt','recycle','q']) and
            all(i[feb][k] == stock[feb][k] for k in ['month','stock_mysteel','published','source_url']) and
            i[feb]['sha256'] != stock[feb]['sha256'], 'February outputs and stock, refreshed HTML')
    prior = {t:(float((first if t in first else mid)[t]['q']), int(stock[t]['stock_mysteel'])) for t in EARLY}
    followup = {}
    for t,r in q.items():
        routes = sum(int(r[k]) for k in ('sc','mica','salt'))
        require(routes == int(r['total'])-int(r['recycle']) == int(r['q']), 'Three primary routes')
        followup[t] = (routes, int(i[t]['stock_mysteel']))
    require(prior[feb] == followup[feb] and set(prior)&set(followup) == {feb}, 'Single shared level')
    return prior, followup


def prices(base):
    from openpyxl import load_workbook

    source = rf.rm.qc.q.lo
    spec = read(source.REG)['spot']
    book = base.parents[1]/'IC-DSGE/data'/spec['filename']
    require(digest(book) == spec['sha256'], 'Archived spot source')
    wb = load_workbook(book, read_only=True, data_only=True)
    spot = {}
    try:
        stream = wb['锂'].iter_rows(min_row=3,max_col=6,values_only=True)
        require(next(stream)[5] == 'SMM电池级碳酸锂', 'Price column')
        for d,*_,price in stream:
            if isinstance(d, datetime) and price is not None and '2024-05-01' <= d.date().isoformat() <= '2026-06-12':
                date = d.date().isoformat()
                require(date not in spot, 'Unique spot')
                spot[date] = float(price)*10000
    finally:
        wb.close()
    sources = mapped(read(source.FUTURES)['files'], 'name')
    days, bars = set(), {}
    for m in months('2024-01','2026-09'):
        name = 'sina_lc'+m[2:4]+m[-2:]+'.txt'
        file = base/'第一阶段_产业依据与方程检验/研究复核/补采_期货'/name
        require(digest(file) == sources[name]['sha256'], 'Futures provenance')
        text = file.read_text(encoding='utf8')
        code = name[5:-4].upper()
        for u in json.loads(text.split('=(',1)[1].split(');',1)[0]):
            d = u['d']
            if '2024-05-01' <= d <= '2026-06-12':
                require((code,d) not in bars, 'Contract day')
                bars[code,d] = u
                days.add(d)
    calendar = {m:sorted(d for d in days if d.startswith(m))[:10] for m in months(EARLY[0], LATE[-1])}
    inflation = {u['month']:log(1+float(u['rate_pct'])/100) for u in rows(source.NBS)
                 if u['series']=='CPI' and u['measure']=='mom'}
    return calendar, bars, spot, inflation


def local(base, night):
    v = public()
    out = night/'后四月A'
    require(read(out/'audit.json') == v, 'Local report')
    saved = rows(out/'clock_summary.csv', v['local_sha256']['clock_summary.csv'])
    ledger = {(u['period'],u['clock'],int(u['dropped'])):u for u in saved}
    require(len(saved) == len(ledger) == 120, 'No missing or duplicated clocks')
    links = archive(night/'报价时点E','links.csv',rf.rm.qc.OUT)
    index = {(r['month'],int(r['key']),r['quote']):r for r in links
             if r['kind']=='rank' and int(r['key'])<=10}
    require(len(index)==500, '25 changes per clock')
    calendar,bars,spot,inflation = prices(base)
    earlier,later = quantities(base,night)
    actual = {'prior':[], 'followup':[], 'omit':[]}
    for label, levels in [('prior',earlier), ('followup',later)]:
        dates = list(levels)
        for rank,field in CLOCKS:
            name = f'{rank}_{field}'
            panel = []
            for prev,t in zip(dates, dates[1:]):
                before,day = (calendar[u][rank-1] for u in (prev,t))
                code = 'LC'+str(np.datetime64(t)+1)[2:].replace('-','')
                bar = bars[code,day]
                f = float(bar['c' if field=='close' else 's'])
                u = index[t,rank,field]
                require((before,day,code) == (u['previous'],u['current'],u['contract']), 'Clock match')
                near([log(spot[before]),log(spot[day]),log(f),inflation[t]],
                     [float(u[k]) for k in ('old_spot','spot','future','inflation')])
                if label == 'followup':
                    require(u['range_ok']=='True' and float(bar['l']) <= f <= float(bar['h']), 'Quote range')
                q0,i0 = levels[prev]
                q,i = levels[t]
                panel.append([log(spot[day]/spot[before])-inflation[t],log(q/q0),log(i/i0),log(f/spot[day])])
            require(len(panel) == (21 if label=='prior' else 4), 'Disjoint changes')
            for dropped in ([-1] if label=='prior' else [-1,0,1,2,3]):
                row = ledger.pop((label,name,dropped))
                expected = statistics(panel, dropped)
                if dropped == -1 and label == 'followup':
                    # Exactly Mar inventory -> Apr Q, Apr -> May, May -> Jun.
                    i = [later[t][1] for t in LATE]
                    q = [later[t][0] for t in LATE]
                    near(expected[-1], correlation([log(i[j]/i[j-1]) for j in (1,2,3)],
                                                   [log(q[j]/q[j-1]) for j in (2,3,4)]))
                require((row['lag_qi']=='') == (dropped>=0), 'No lag across deletion')
                near([float(row[k]) for k in LABELS[:len(expected)]], expected)
                actual[label if dropped==-1 else 'omit'].append(expected)
                if dropped == -1 and name == '10_close':
                    near(expected, v['summary'][label]['primary'])
    require(not ledger, 'Unexpected comparisons')
    for group,records in actual.items():
        s = v['summary'][group]
        near(np.min(records,0), s['low'])
        near(np.max(records,0), s['high'])
        near((np.array(records)>0).sum(0), s['positive'])
    print('Two February bridges, 20 paired clocks, 21 and 4 separate changes, 3 lag pairs, 80 omissions')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
