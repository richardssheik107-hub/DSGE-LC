"""Portable quote tests plus a private, independent OOXML and daily-bar verification."""
import argparse
from copy import deepcopy
from datetime import date, timedelta
from decimal import Decimal as D
import json
from pathlib import Path
import re
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from scripts.lc_evidence import emp216_clock as m
from scripts.lc_evidence.record import digest, mapped, read, require, rows


class Test216Clock(unittest.TestCase):
    def test_certificate(self):
        v = m.validate(read(m.OUT))
        pair = {(r['group'],r['field']): r for r in v['price_checks']}
        self.assertEqual((pair['tenth','wind']['close_reversed'],pair['tenth','wind']['settle_reversed']),(1,1))
        self.assertEqual([pair[f'rank_{n}','wind']['paired'] for n in range(1,15)], [26]*10+[22]*4)
        copy = deepcopy(v)
        copy['additional']['late_tenth_pairs'] = 1
        with self.assertRaises(ValueError):
            m.validate(copy)

    def test_no_match_ties_and_reversal(self):
        records = [dict(smm=100,wind=p,close=101,settle=102) for p in (None,100,102,103)]
        a = m.compare(records,'wind',True)
        self.assertEqual((a['n'],a['paired'],a['equal']),(4,3,1))
        self.assertEqual((a['close_reversed'],a['settle_reversed'],a['settle_ties']),(2,1,1))
        self.assertEqual(a['median_abs_pct'],2)
        self.assertEqual(m.compare(records[:1],'wind')['mean_abs_pct'],None)

    def test_original_denominator(self):
        r = m.compare([dict(smm=80,wind=100),dict(smm=None,wind=101)],'wind')
        self.assertEqual((r['available'],r['smm'],r['mean_abs_pct']),(2,1,25))
        self.assertEqual(m.sign(1.e-6),0)


def xml_prices(file, tab, cols, factors):
    result = {}
    with ZipFile(file) as z:
        book = ET.fromstring(z.read('xl/workbook.xml'))
        sheet, = [q for q in book.findall('.//{*}sheet') if tab is None or q.get('name') == tab]
        rel = sheet.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
        doc = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        path, = [r.get('Target') for r in doc if r.get('Id') == rel]
        tree = ET.fromstring(z.read('xl/'+path if not path.startswith('/') else path[1:]))
        for row in tree.findall('.//{*}row'):
            if int(row.get('r'))<(4 if tab else 5):
                continue
            cells = {re.sub('[0-9]','',c.get('r')):c.findtext('{*}v') for c in row.findall('{*}c')
                     if c.get('t','n')=='n'}
            if not cells.get('A'):
                continue
            d = (date(1899,12,30)+timedelta(days=int(D(cells['A'])))).isoformat()
            require(d not in result,'Duplicate date in raw XML')
            result[d] = [D(cells[k])*factor if cells.get(k) else None
                         for k,factor in zip(cols,factors,strict=True)]
    return result


def verify_summary(r,items,col):
    sample = [d for d in items if d['smm'] and d[col]]
    changes = [(D(d[col]),D(d['smm'])) for d in sample]
    eps = D('0.000001')
    err = sorted(abs(a/b-1)*100 for a,b in changes)
    n = len(err)
    require(len(items)==r['n'] and n==r['paired'] and sum(abs(a-b)<=eps for a,b in changes)==r['equal'],
            'Coverage and exact matches')
    if err:
        for key,x in [('median',(err[(n-1)//2]+err[n//2])/2),('mean',sum(err)/n),('max',err[-1])]:
            require(abs(x-D(str(r[key+'_abs_pct'])))<=D('0.00000051'),'Same-day price discrepancy')
    for key in ('close','settle'):
        if r[key+'_ties'] is None:
            continue
        flips,ties = 0,0
        for d in sample:
            low,high = sorted((D(d[col]),D(d['smm'])))
            f = D(d[key])
            ties += min(abs(f-low),abs(f-high))<=eps
            flips += low+eps<f<high-eps
        require((flips,ties)==(r[key+'_reversed'],r[key+'_ties']),'Sign counts')


def local(base,book,src,run,out):
    v = m.validate(read(m.OUT))
    require(v==read(out/'audit.json'),'Output certificate')
    files = {digest(p):p for p in src.glob('*.xlsx') if not p.name.startswith('~$')}
    quotes = [xml_prices(files[k['sha256']],None,cols,[1,10000,10000,10000])
              for k,cols in zip(m.PLAN['files'],('BEHO','BEHP'),strict=True)]
    require(quotes[0]==quotes[1] and len(quotes[0])==5305, 'Two separate exports')
    smm = xml_prices(book,'锂','F',[10000])
    daily,calendar,profile = [rows(out/k,v['local_sha256'][k]) for k in m.TABLES]
    require(len(profile)==38 and len(calendar)==814, 'Ledger lengths')
    for r in daily+calendar:
        t = r['day']
        expected = quotes[0].get(t,[None]*4)+smm.get(t,[None])
        for field,num in zip([*m.PLAN['measures'],'smm'],expected,strict=True):
            require((num is None and not r[field]) or
                    (num is not None and r[field] and abs(D(r[field])-num)<D('0.000001')),
                    'Exact workbook date and units')
    prices = {}
    for code in m.ext.OLD+m.ext.ADDED:
        if code in m.ext.OLD:
            file = base/'第一阶段_产业依据与方程检验/研究复核/补采_期货'/('sina_'+code.lower()+'.txt')
        else:
            file = run/'后段核对来源A'/('sina'+code[2:]+'.txt')
        text = file.read_text(encoding='utf8')
        bars = json.loads(text[text.index('['):text.rindex(']')+1])
        for bar in bars:
            prices.setdefault(bar['d'],{})[code] = bar
    require([r['day'] for r in calendar]==sorted(d for d in prices if d<'2026-12'), 'All session ranks')
    ranks = {}
    for r in calendar:
        t,d,c = r['month'],r['day'],r['contract']
        ranks[t] = ranks.get(t,0)+1
        require(int(r['rank'])==ranks[t],'Session index')
        if r['original']=='True' or ('2026-06-12'<d and r['wind']):
            f = prices[d][c]
            require(D(f['c'])==D(r['close']) and D(f['s'])==D(r['settle']),'Quoted contract')
    registered = [r for r in calendar if r['original']=='True']
    original = mapped(rows(run/'市场A/clocks.csv',read(m.PRIMARY)['local_sha256']['clocks.csv']),'day')
    require(set(original)=={r['day'] for r in registered},'Signed trading-day support')
    samples = dict(daily=[r for r in daily if r['smm']],
                   lc=[r for r in calendar if r['day']<='2026-06-12'],
                   registered=registered,tenth=[r for r in registered if r['rank']=='10'])
    samples['lc_321_window'] = [r for r in samples['lc'] if r['month']>='2024-05']
    for j in range(1,15):
        samples['rank_'+str(j)] = [r for r in registered if int(r['rank'])==j]
    for profile in v['price_checks']:
        verify_summary(profile,samples[profile['group']],profile['field'])
    require([r['rank'] for r in calendar if r['month']=='2026-07' and r['wind']]==['1','2','3','4'],
            'No rank 10 in July')
    print('Verified two 216 exports, Dongwu, 814 LC sessions and 38 summaries.')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--local',nargs=5,type=Path,required=True)
    local(*p.parse_args().local)
