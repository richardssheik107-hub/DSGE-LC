"""Portable validation plus an independent local join check for bundle 216."""
import math
from pathlib import Path
import sys
import unittest

from scripts.lc_evidence import emp216 as d,emp216_join as j
from scripts.lc_evidence.record import read,require,rows


class BundleTests(unittest.TestCase):
    def test_record(self):
        v = d.validate(read(d.OUT))
        self.assertEqual(v['active'],2584)
        self.assertEqual(v['different_midpoint'],[0,2])
        self.assertEqual(sum(r['weekends'] for r in v['coverage']),172)
        self.assertEqual(len(d.SERIES),21)
        self.assertEqual(set(d.PLAN['duplicate']),{'U','V'})
        self.assertEqual(len({x['sha256'] for x in d.PLAN['files']}),11)
        for r in v['coverage']:
            self.assertEqual(r['thin']+r['at_least_10'],r['months'])
            self.assertLessEqual(r['months'],r['n'])
            self.assertEqual(r['unit'],'元' if r['column']=='L' else '元/吨')

    def test_invalid(self):
        for x in [None,True,'200',-5,0,float('inf'),float('nan')]:
            with self.assertRaises(ValueError):
                d.scale(x,'元/吨')
        with self.assertRaises(ValueError):
            d.scale(2,'千元')
        self.assertEqual(d.scale(1.23,'万元/吨'),12300)
        self.assertEqual(d.scale(6,'元'),6)

    def test_months(self):
        obs = [dict(day='2019-01-02',value='5'),dict(day='2019-01-03',value='7'),
               dict(day='2019-03-02',value='1')]
        by_m = {v['month']:v for v in d.aggregate('B',obs)}
        self.assertEqual(by_m['2019-01']['mean'],'6')
        self.assertEqual(by_m['2019-01']['last'],'7')
        self.assertEqual(by_m['2019-02']['count'],0)
        self.assertEqual(by_m['2019-02']['last'],'')
        self.assertEqual(by_m['2019-03']['thin'],1)

    def test_interval(self):
        base = {'E':'9','I':'7','P':'10','H':'8','K':'6','Q':'9'}
        z = dict(dict.fromkeys(d.SERIES,''),**base,day='2025-01-03',excel_row='8')
        t,groups = j.matches([z])
        self.assertEqual([t[0][k] for k in ('difference','low','high')],['2','-1','4'])
        self.assertEqual(len(t),1)
        self.assertEqual(len(j.matches([dict(z,I='')])[0]),0)
        with self.assertRaises(ValueError):
            j.matches([dict(z,H='18')])

    def test_join_record(self):
        v = j.validate(read(j.OUT))
        self.assertNotIn('L',j.PRODUCTS)
        self.assertEqual(v['pairs']['battery_industrial_atk']['days'],1303)
        self.assertEqual(v['pairs']['hydroxide_battery_wind']['days'],2230)
        self.assertEqual(v['pairs']['battery_cross_source']['days'],1193)
        with self.assertRaises(ValueError):
            j.validate(dict(v,changes=335))
        with self.assertRaises(ValueError):
            d.validate(dict(read(d.OUT),values_imputed=1))


def local(root,folder,out):
    from decimal import Decimal
    from collections import defaultdict
    v = j.validate(read(j.OUT))
    require(v==read(out/'audit.json'),'Actual audit')
    old = rows(root/'联合月历A/calendar.csv',v['origin'])
    new = rows(out/'calendar.csv',v['local_sha256']['calendar.csv'])
    bymonth = {r['month']:r for r in new}
    require(len(bymonth)==len(new)==259,'No duplicate months')
    for r in old:
        require(all(bymonth[r['month']][k]==value for k,value in r.items()),'Original value')
    require(sum(int(r['has_base_calendar']) for r in new)==78,'Base')
    matrix = defaultdict(dict)
    for r in rows(folder/'daily.csv',v['bundle']['daily.csv']):
        matrix[r['day']][r['column']] = Decimal(r['value'])
    for r in rows(folder/'monthly.csv',v['bundle']['monthly.csv']):
        if r['column']=='L':
            continue
        line = bymonth[r['month']]
        for k in ['mean','last','count','last_day','partial','thin']:
            require(line['p216_'+r['series']+'_'+k]==r[k],'Monthly layer')
    logs = rows(out/'clocks.csv',v['local_sha256']['clocks.csv'])
    previous = {}
    raw = j.cal.source(root,'clocks')
    for x,y in zip(raw,logs,strict=True):
        rank = int(x['rank'])
        require(all(y[k]==x[k] for k in x),'Clock replacement')
        z = matrix[x['day']]
        p = float(z['B'])
        for k in 'BDEI':
            r = y['p216_'+j.PRODUCTS[k]]
            require((r=='' and k not in z) or (r!='' and Decimal(r)==z[k]),'Exact quote')
        for label in ['close','settle']:
            err = math.log(float(x[label]))-math.log(p)-float(y['p216_basis_'+label])
            require(abs(err)<1.e-12,'Log ratio')
        if rank in previous:
            prev = previous[rank]
            change = math.log(p/float(x['cpi']))-math.log(float(matrix[prev['day']]['B'])/float(prev['cpi']))
            require(abs(float(y['p216_dp'])-change)<1.e-12,'Previous rank')
        else:
            require(y['p216_dp']=='','No future fill')
        previous[rank] = x
    matched = rows(out/'pairs.csv',v['local_sha256']['pairs.csv'])
    combos = {(x['pair'],x['day']):x for x in matched}
    require(len(combos)==len(matched),'No duplicate matched dates')
    keys = j.PLAN['pairs']
    for k,(l,r) in keys.items():
        means = defaultdict(list)
        for day,col in matrix.items():
            require(((k,day) in combos)==(l in col and r in col),'Intersection')
            if (k,day) in combos:
                x = combos[k,day]
                delta = col[l]-col[r]
                require(delta==Decimal(x['difference']),'Sign')
                if k=='battery_industrial_atk':
                    require(col['H']-col['Q']==Decimal(x['low']) and
                            col['P']-col['K']==Decimal(x['high']),'Cross bound')
                means[day[:7]].append(delta)
        for month,row in bymonth.items():
            values = means[month]
            require(len(values)==int(row['p216_'+k+'_days']),'Days')
            s = row['p216_'+k+'_difference']
            require((not values and s=='') or (values and Decimal(s)==sum(values)/len(values)),
                    'After matching')
    print('Verified',len(matched),'matched days, 348 quote rows, 259 months and all original entries')


if __name__=='__main__':
    if '--local' in sys.argv:
        local(*map(Path,sys.argv[-3:]))
    else:
        unittest.main()
