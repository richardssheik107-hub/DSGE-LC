"""Independent reading of the 291 feed records and dated balance recomputation.

python -B -X utf8 -W error -m tests.test_lc_sc_feed --local BASE NIGHT SOURCE OUT
No networking or model solves. Physical loads, the SMM equivalents and samples remain distinct.
"""
from copy import deepcopy
from decimal import Decimal as D
from fractions import Fraction as F
from pathlib import Path
import re
import sys
import unittest

import numpy as np

from scripts.lc_evidence import sc_feed as sc
from scripts.lc_evidence.record import digest,mapped,read,require,rows
from tests.test_lc_output_scope import reconstruct
from tests.test_lc_quote_split import period,shift
from tests.test_lc_route_scale import source_rates


MONTHS = period('2024-06','2026-06')
TARGETS = period('2025-06','2026-06')
FLOW = ['conc_t','au_conc_t','br_conc_t','conc_usd_t','au_usd_t','br_usd_t']


def near(x,y):
    np.testing.assert_allclose(float(x),float(y),atol=2.e-11,rtol=0.,equal_nan=False)


def public():
    require(sc.OUT.is_file(),'Published 291 record required')
    v = sc.validate(read(sc.OUT))
    require(sc.DATES==MONTHS and sc.TIMES==TARGETS and sc.PLAN['lags']==[0,1,2,3]
            and sc.PLAN['q_half_t']==5 and len(sc.SOURCES)==38,'Calendar and sources')
    for r in sc.SOURCES.values():
        require(r['url'].startswith('https://') and r['status']==200 and len(bytes.fromhex(r['sha256']))==32
                and r['size']>1000 and r['issued']<r['time'][:10],'Release before retrieval')
    require(not set(sc.SOURCES)&set(sc.REG['not_used']) and
            all(len(bytes.fromhex(h))==32 for h in v['local_sha256'].values()),'File identities')
    for field,ab in v['matched']['all'].items():
        a = v['matched']['cross_heading'][field]
        b = v['matched']['same_heading'][field]
        require(a['n']==b['n']==5 and ab['n']==10 and ab['up']==a['up']+b['up'] and
                min(a['growth'],b['growth'])<=ab['growth']<=max(a['growth'],b['growth']),'Common dates')
    return v


def inventory(q,m,fraction):
    """Simulate the balance without a minimum imposed by future consumption."""
    balance = 0.
    levels = []
    for production,feed in zip(q,m,strict=True):
        balance += fraction*feed-production
        levels.append(balance)
    return levels


def threshold(q,m):
    low,high = 0.,max(y/x for x,y in zip(m,q,strict=True))+1.
    for _ in range(64):
        trial = (low+high)/2
        if min(inventory(q,m,trial))<0:
            low = trial
        else:
            high = trial
    return high


def check_timing(panel,v,ledger):
    records = {(int(r['lag']),r['target']):r for r in ledger}
    require(len(records)==len(ledger)==52,'13 months for each lag')
    for lag,group in enumerate(v['screen']):
        links = []
        for t in TARGETS:
            month = t
            for _ in range(lag):
                month = shift(month,-1)
            row = records.pop((lag,t))
            require(row['arrival']==month>= '2025-03','Exact link')
            q = int(float(panel[t]['sc_t']))
            m = int(float(panel[month]['smm_lce_t']))
            h = float(panel[month]['smm_lce_half_t'])
            for name,value in [('output_t',q),('lce_t',m),('lce_half_t',h)]:
                near(row[name],value)
            links.append((row,q,m,h))
        for key,sign in [('low',-1),('reported',0),('high',1)]:
            a = group[key]
            y = [q+sign*5 for _,q,_,_ in links]
            z = [m-sign*h for _,_,m,h in links]
            minimum = threshold(y,z)
            remaining = inventory(y,z,minimum)
            short = [-r for r in inventory(y,z,1.)]
            instant = [q/m for q,m in zip(y,z,strict=True)]
            near(minimum,a['carry'])
            require(min(remaining)>-1.e-7 and abs(remaining[TARGETS.index(a['carry_peak'])])<1.e-7,
                    'Nonnegative carry and binding date')
            near(max(instant),a['instant'])
            near(sum(y)/sum(z),a['horizon'])
            near(max(0.,*short),a['extra_lce_t'])
            require(a['above']==sum(j>1 for j in instant) and a['instant_peak']==TARGETS[instant.index(max(instant))],
                    'No carry totals')
            for j,(r,*_) in enumerate(links):
                near(r['instant_'+key],instant[j])
                near(r['short_'+key],max(0.,short[j]))
                near(r['prefix_'+key],sum(y[:j+1])/sum(z[:j+1]))


def coordinates(source,monthly,versions):
    """Recover the TH table cells by x/y coordinates without pdftotext layout parsing."""
    import pdfplumber
    entries = {(r['month'],r['source'],int(r['page']),r['field']):r for r in versions}
    require(len(entries)==len(versions)==760,'All versioned cells')
    final = {}
    for code in ['th2505','th2509','th2603','th0723','th0828']:
        doc = sc.SOURCES[code]
        with pdfplumber.open(source/doc['filename']) as pdf:
            for n in doc['pages']:
                page = pdf.pages[n-1]
                words = page.extract_words()
                for stamp in words:
                    m = re.fullmatch(r'(202[456])/(\d{1,2})/(\d{2})',stamp['text'])
                    if not m:
                        continue
                    month = f'{m[1]}-{int(m[2]):02d}'
                    if month not in MONTHS:
                        continue
                    line = [v for _,v in sorted((w['x0'],w['text']) for w in words
                            if abs(w['top']-stamp['top'])<1.3 and w['x0']>stamp['x0'])]
                    if n==14:
                        near(line[2],monthly[month]['sc_rate_pct'])
                        continue
                    if n==5:
                        values = {'hydroxide_supply':line[0]}
                    elif n==7:
                        values = dict(zip(FLOW,line,strict=True))
                    else:
                        values = {'domestic_sample':line[-1] if len(line)==2 else line[2]}
                        if len(line)!=2:
                            values['sample_mom_pct'] = line[3].rstrip('%')
                    for name,x in values.items():
                        item = entries.pop((month,code,n,name))
                        require(item['issued']==doc['issued'],'Edition')
                        near(item['value'],x)
                        final[month,name] = x
                page.close()
    require(not entries,'Unverified source rows')
    for (t,k),val in final.items():
        near(monthly[t][k],val)


def printed(value,half):
    """Infer the printed precision from the claimed half width, then check the actual unit."""
    d = D(half)*2
    amount = D(value)
    unit = 10000 if d>=10 else 1
    power = (d/unit).normalize().as_tuple().exponent
    require(D(10)**power==d/unit,'Printed half unit')
    return format(amount/unit,f'.{-power}f')+('万' if unit>1 else '')


def equivalence(source,monthly,blocks):
    from lxml import html
    require(len(blocks)==24,'Twenty-three monthly and one two-month value')
    body = {}
    for k,m in sc.SOURCES.items():
        if not k.startswith('smm'):
            continue
        data = (source/m['filename']).read_text('utf8')
        root = html.fromstring(data)
        text = ''.join(root.xpath('//body//text()[not(ancestor::script) and not(ancestor::style)]'))
        body[k] = re.sub(r'\s+','',text)
    require('折合LCE当量约为4.7吨' in body['smm2412'],'Typo retained separately')
    covered = []
    for b in blocks:
        dates = period(b['first'],b['last'])
        covered.extend(dates)
        key = b['source']
        lce = printed(b['lce_t'],b['lce_half_t'])+'吨'
        text = body[key]
        require(any(lce in s for s in re.findall(r'折合[^；。]{1,30}',text)),key+' stated LCE')
        if len(dates)==2:
            require(dates==['2025-01','2025-02'] and '1-2月国内锂辉石进口共计116万实物吨' in text
                    and float(b['physical_t'])==1160000 and float(b['lce_t'])==95000,'Two-month block')
        for date in dates:
            r = monthly[date]
            amount = printed(r['smm_physical_t'],r['smm_physical_half_t'])
            require('进口' in text and any(amount+x in text for x in ('吨','实物吨','。')),
                    'Printed shipment '+date)
            require(key==r['smm_source'] and r['smm_issued']==sc.SOURCES[key]['issued'] and
                    r['smm_scope']==b['scope']==('concentrate' if date<'2025-01' else 'spodumene_including_ore'),
                    'Year and mineral coverage')
            if len(dates)==2:
                require(r['smm_lce_t']==r['smm_lce_half_t']=='','No unobserved allocation')
            else:
                for k in ('physical_t','physical_half_t','lce_t','lce_half_t'):
                    near(r['smm_'+k],b['half_t' if k=='physical_half_t' else k])
    require(covered==MONTHS,'No duplicate or dropped month')


def local(base,night,source,out):
    v = public()
    require(read(out/'audit.json')==v,'Published result')
    tables = {k:rows(out/k,h) for k,h in v['local_sha256'].items()}
    files = mapped(tables['sources.csv'],'id')
    for key,r in sc.SOURCES.items():
        require(files[key]['sha256']==r['sha256']==digest(source/r['filename']),'Original '+key)
    panel = mapped(tables['monthly.csv'],'month')
    require(list(panel)==MONTHS,'Calendar')
    levels,_ = reconstruct(base,night)
    rates = source_rates(base,night,levels)
    for t,r in panel.items():
        near(r['sc_rate_pct'],rates[t][0])
        for k,x in zip(['sc_t','mica_t','salt_t','recycle_t'],levels[t][1:],strict=True):
            near(r[k],x)
    check_timing(panel,v,tables['screen.csv'])
    paired = mapped(tables['matched.csv'],'late')
    require(list(paired)==period('2025-08','2026-05'),'Same target months as 288')
    for key,months in [('all',list(paired)),('same_heading',list(paired)[5:]),
                       ('cross_heading',list(paired)[:5])]:
        for field,s in v['matched'][key].items():
            before,after = [],[]
            for date in months:
                t = str(int(date[:4])-1)+date[4:]
                row = paired[date]
                require(row['early']==t and row['new_heading']==str(t>='2025-01'),'Paired calendar')
                a,b = F(panel[t][field]),F(panel[date][field])
                near(row[field],b/a-1)
                before.append(a)
                after.append(b)
            near(sum(after)/sum(before)-1,s['growth'])
            require(s['up']==sum(b>a for a,b in zip(before,after,strict=True)),'Direction counts')
    quarters = tables['greenbushes.csv']
    require([r['calendar'] for r in quarters]==['2024Q2','2024Q3','2024Q4','2025Q1','2025Q2','2025Q3',
            '2025Q4','2026Q1','2026Q2'],'Calendar versus fiscal years')
    for r in quarters:
        near(F(r['production_t'])-F(r['sales_t']),r['production_minus_sales_t'])
    equivalence(source,panel,tables['blocks.csv'])
    coordinates(source,panel,tables['versions.csv'])
    print('38 original source identities, 760 coordinate cells, 24 SMM blocks, 25 route levels, '
          '10 annual pairs, 9 quarter labels, 52 timing links and 12 stock paths verified')


class Feed(unittest.TestCase):
    def test_public(self):
        public()

    def test_front_loading(self):
        series = {t:dict(sc_t=100,smm_lce_t=100,smm_lce_half_t=1.) for t in MONTHS}
        series[TARGETS[0]]['smm_lce_t'] = 150
        series[TARGETS[1]]['smm_lce_t'] = 50
        report,_ = sc.timing(series,0)
        self.assertEqual(report['reported']['instant'],2.)
        self.assertEqual(report['reported']['carry'],1.)
        self.assertEqual(report['reported']['extra_lce_t'],0.)
        series[TARGETS[0]]['smm_lce_t'] = 50
        series[TARGETS[1]]['smm_lce_t'] = 150
        report,_ = sc.timing(series,0)
        self.assertEqual(report['reported']['carry'],2.)
        self.assertEqual(report['reported']['extra_lce_t'],50.)
        self.assertAlmostEqual(threshold([100,100],[50,150]),2.)
        series[TARGETS[0]]['smm_lce_t'] = ''
        self.assertRaises(ValueError,sc.timing,series,1)

    def test_units_and_errors(self):
        self.assertEqual(sc.scaled('5.0','万'),(50000.,500.))
        self.assertEqual(sc.scaled('50492',''),(50492.,.5))
        self.assertEqual(printed('50000.0','500.0'),'5.0万')
        v = deepcopy(read(sc.OUT))
        v['screen'][0]['reported']['carry'] = 0.
        self.assertRaises(ValueError,sc.validate,v)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
