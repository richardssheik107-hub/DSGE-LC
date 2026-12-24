"""Public assertions and optional full price/timing reconstruction of section 242."""
from copy import deepcopy
import json
from pathlib import Path
import re
import sys
import unittest

import numpy as np

from scripts.lc_evidence import expiry_verify as ev
from scripts.lc_evidence.record import (digest, mapped, measurement, months, read, require,
                                        rows)


class ExpiryDates(unittest.TestCase):
    def test_calendar(self):
        v = ev.validate(read(ev.OUT))
        expected = {
            'LC2409': ('2024-09-12',['2024-09-13']),
            'LC2505': ('2025-05-16',['2025-05-19']),
            'LC2602': ('2026-02-09',['2026-02-10','2026-02-11','2026-02-12','2026-02-13'])}
        for code,(bar,dates) in expected.items():
            z = v['dates'][code]
            self.assertEqual((z['last_bar'],z['absent'],z['rule']),(bar,dates,dates[-1]))
            sources = [ev.PLAN['sources'][k] for k in z['notices']]
            self.assertEqual(len({s['owner'] for s in sources}),3)
            self.assertTrue(all(s['published'] is None or s['published']<z['rule'] for s in sources))
            self.assertEqual(z['prior_check'],'unresolved' if code=='LC2602' else '116_zero_volume')
        self.assertEqual(v['checked_contracts'],26)
        self.assertEqual(set(ev.PATTERNS),{k for k,a in ev.PLAN['sources'].items()
                                           if a['role']=='broker_notice'})
        for a in ev.PLAN['sources'].values():
            self.assertTrue(a['url'].startswith('https://'))
            if 'file' in a:
                self.assertRegex(a['sha256'],r'^[0-9a-f]{64}$')
            if a['role']=='exchange_blocked':
                self.assertNotIn('file',a)
                self.assertEqual(a['error'],'SSLError')

    def test_clock_differences(self):
        v = ev.validate(read(ev.OUT))
        for unit in v['gap217']['metrics'].values():
            self.assertEqual([unit[k]['flipped']['ig'] for k in ev.REPORTS],[0]*3)
            for label,b in unit['bar']['primary'].items():
                self.assertLess(abs(b['ig']-unit['rule']['primary'][label]['ig']),.01)
        for k,pair in v['windows241'].items():
            a,b = [pair[m]['late'] for m in ('bar','rule')]
            self.assertEqual(a['common'],b['common'])
            self.assertEqual(len(a['common']),6)
            r,s = [z['tenor']['24']['common']['rho'] for z in (a,b)]
            self.assertEqual(r*s<0,k=='settlement')
            self.assertTrue(a['event'][2]<0 and b['event'][2]<0)

    def test_mutations(self):
        v = read(ev.OUT)
        for edit in (lambda z:z['dates']['LC2602'].update(rule='2026-02-09'),
                     lambda z:z['dates']['LC2409'].update(notices=['xf2409']*3),
                     lambda z:z['gap217']['affected'].pop('2024-08'),
                     lambda z:z['windows241']['close']['bar']['late']['tenor']['24']['common'].update(n=10)):
            t = deepcopy(v)
            edit(t)
            self.assertRaises(ValueError,ev.validate,t)


def near(a,b):
    np.testing.assert_allclose(a,b,atol=2e-10,rtol=0)


def check_gaps(v,records,base,home,last):
    ref = read(ev.rg.OUT)
    original = rows(base/ev.PLAN['prior']['gap'],ref['local_sha256']['calendar.csv'])
    daily = mapped(measurement(home,'daily_local.csv','计算结果'),'date')
    require(len(original)==len(records['gap_links.csv'])==720, '217 links')
    for r,s in zip(original,records['gap_links.csv'],strict=True):
        require(all(r[k]==s[k] for k in r) and last[r['contract']]==s['archive'],'217 local fields')
        near(float(s['archive_spot']),float(daily[s['archive']]['P']))
    tab = {(r['label'],r['unit'],r['mode']):r for r in records['gap_stats.csv']}
    require(len(tab)==len(records['gap_stats.csv'])==288,'Full diagnostic grid')
    results = {}
    for (label,unit,mode),out in tab.items():
        X = []
        for r in original:
            if r['label']!=label:
                continue
            bar = last[r['contract']]
            if mode=='exclude_impacted_pairs' and bar!=r['expiry']:
                continue
            date = bar if mode=='bar' else r['expiry']
            t = np.log(float(daily[date]['P']))-(float(r['inflation']) if unit=='real' else 0.)
            p,f = np.log([float(r[k]) for k in ('current','future')])
            X.append([1.,float(r['p']),float(r['q']),float(r['i']),f-p,t-p,t-f])
        require(len(X)==int(out['n']), 'Rows retained')
        X = np.array(X)
        a,b = X[:,:3],X[:,3:]
        r = b-a@np.linalg.lstsq(a,b,rcond=None)[0]
        ib,ig,ie = np.corrcoef(r.T)[0,1:]
        gp,ep = (r[:,0]@r[:,2:])/(np.linalg.norm(r[:,0])*np.linalg.norm(r[:,1]))
        bg = np.corrcoef(b[:,1],b[:,2])[0,1]
        sb,sg,se,sp = X[:,[4,5,6,1]].std(axis=0,ddof=1)
        mg,me = np.sqrt((X[:,5:]**2).mean(axis=0))
        result = [ib,ig,ie,gp,ep,bg,sb,sg,se,sp,me,mg,me/mg]
        near(result,[float(out[k]) for k in ev.rg.FIELDS])
        summary = v['gap217']['metrics'][unit][mode]
        if label in summary['primary']:
            near(result,list(summary['primary'][label].values()))
        results.setdefault((unit,mode),[]).append(result)
    for (unit,mode),matrix in results.items():
        agg = v['gap217']['metrics'][unit][mode]
        near(np.percentile(matrix,[0,50,100],axis=0).T,list(agg['ranges'].values()))
        flips = np.sum(np.array(matrix)*np.array(results[unit,'rule'])<0,axis=0)
        near(flips[:3],list(agg['flipped'].values()))


def check_prices(v,records,base,book,days,bars,last):
    _,spot,cpi,_,_ = ev.cc.q.inputs(base,book)
    grid = months('2024-05','2026-07')
    rank = {t:[d for d in days if d[:7]==t][9] for t in grid}
    code = {t:'LC'+t[2:].replace('-','') for t in grid}
    event = {(r['quote'],r['mode'],r['month'],int(r['offset'])):r for r in records['events.csv']}
    tenor = {(r['quote'],r['mode'],r['month'],int(r['h'])):r for r in records['tenors.csv']}
    require(len(event)==len(records['events.csv'])==480 and
            len(tenor)==len(records['tenors.csv'])==284,'241 links')
    for q,col in [('close','c'),('settlement','s')]:
        for mode in ('bar','rule'):
            end = {t:last[code[t]] if mode=='bar' else rank[t] for t in grid}
            available = {h:{} for h in (16,20,24)}
            for p,t,u in zip(grid,grid[1:],grid[2:]):
                for h,group in available.items():
                    a,b = [days[days.index(end[m])-h] for m in (t,u)]
                    if a[:7]!=p or b[:7]!=t or b>'2026-06-12' or a not in spot or b not in spot:
                        continue
                    r = tenor.pop((q,mode,t,h))
                    require(r['contract']==code[u] and a==r['previous'] and b==r['current'],'Tenor endpoints')
                    A,B = [float(bars[code[u],d][col]) for d in (a,b)]
                    delta = np.log(cpi[t]/cpi[p])
                    near(np.log([spot[a],spot[b],A,B]),[float(r[k]) for k in
                            ('old_spot','spot','old_future','future')])
                    group[t] = (np.log(spot[b]/spot[a])-delta,np.log(B/spot[b]),np.log(B/A)-delta)
            for w,(start,stop) in ev.PLAN['windows'].items():
                dates = months(start,stop)
                record = v['windows241'][q][mode][w]
                matrix = []
                for t in dates:
                    j = grid.index(t)
                    p,u = grid[j-1],grid[j+1]
                    x = np.log((spot[rank[t]]/cpi[t])/(spot[rank[p]]/cpi[p]))
                    pos = days.index(end[t])
                    series = days[pos-3:pos+3]
                    y = np.diff(np.log([float(bars[code[u],d][col]) for d in series]))
                    for k,o in enumerate(range(-2,3)):
                        z = event.pop((q,mode,t,o))
                        require([z['start'],z['end']]==series[k:k+2] and z['centre']==end[t] and
                                z['near']==code[t] and z['contract']==code[u],'Month or contract')
                        near([float(z['x']),float(z['change'])],[x,y[k]])
                    matrix.append([x,*y])
                near(np.corrcoef(np.array(matrix).T)[0,1:],record['event'])
                common = sorted(set(dates).intersection(*available.values()))
                require(common==record['common'],'Common months')
                for h,group in available.items():
                    for kind,selection in [('available',sorted(set(dates)&group.keys())),('common',common)]:
                        z = record['tenor'][str(h)][kind]
                        x,b,r = np.array([group[t] for t in selection]).T
                        beta = np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),
                                               np.column_stack([b,r]),rcond=None)[0][1]
                        near([len(x),*np.corrcoef([x,b,r])[0,1:],*beta],
                             [z[k] for k in ('n','rho','same_rho','beta','same_beta')])
    require(not event and not tenor,'Unverified local rows')


def local(base,book,src,folder):
    v = ev.validate(read(folder/'audit.json'))
    require(v==read(ev.OUT),'Published report')
    ev.evidence(src)
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    records = {k:rows(folder/k,h) for k,h in v['local_sha256'].items()}
    days,bars,last = set(),{},{}
    for m in months('2024-01','2026-09'):
        c = 'LC'+m[2:].replace('-','')
        f = home/'补采_期货'/('sina_'+c.lower()+'.txt')
        h = mapped(read(ev.cc.q.lo.FUTURES)['files'],'name')[f.name]
        require(digest(f)==h['sha256'],'Daily archive')
        content = f.read_text(encoding='utf8')
        raw = json.loads(re.search(r'\[.*\]',content,re.S)[0])
        last[c] = max(t['d'] for t in raw)
        days.update(t['d'] for t in raw)
        bars.update({(c,t['d']):t for t in raw})
    days = sorted(days)
    tick = rows(base/ev.PLAN['prior']['tick'],read(ev.cc.q.lo.TARGET)['local_sha256']['delivery_days.csv'])
    for c,z in v['dates'].items():
        cal = [d for d in days if d[:7]==z['rule'][:7]]
        require(z['last_bar']==last[c] and z['rule']==cal[9] and
                z['absent']==cal[cal.index(last[c])+1:10],'Contract sessions')
        found = [r for r in tick if r['contract']==c and r['date'] in z['absent']]
        require(len(found)==int(c!='LC2602') and all(float(r['volume'])==0 and int(r['observations'])>0
                                                      for r in found), 'Prior coverage and volume')
    check_gaps(v,records,base,home,last)
    check_prices(v,records,base,book,days,bars,last)
    print('Verified archived evidence, 720 dated pairs, 288 gap summaries, 480 event and 284 tenor links.')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
