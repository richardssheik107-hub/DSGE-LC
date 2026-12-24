"""Fixed-maturity checks independent of the quote splitter and its demeaned slopes."""
from copy import deepcopy
from datetime import date, timedelta
import itertools
import json
from math import log, log1p
from pathlib import Path
import sys
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from scripts.lc_evidence import quote_split as qs
from scripts.lc_evidence.record import close, digest, mapped, read, require, rows


def shift(t,delta):
    d = date.fromisoformat(t+'-01')+timedelta(days=32 if delta==1 else -1)
    return d.strftime('%Y-%m')


def lc(t):
    return 'LC'+t[2:].replace('-','')


def period(first,last):
    result = []
    while first<=last:
        result.append(first)
        first = shift(first,1)
    return result


MONTHS = period('2024-05','2026-06')
WINDOWS = dict(reference=['2024-06','2025-08'],bridge=['2025-09','2025-09'],
               discovery=['2025-10','2026-02'],hold=['2026-03','2026-06'])
DESIGNS = list(itertools.product((10,5,15),('close','settlement'),(True,False)))
PARTS = ['old_basis','roll','same_return','minus_spot']
RANGES = ['correlation','beta',*PARTS]


def coverage(rank,window):
    start,end = WINDOWS[window]
    holes = {'2026-02','2026-03','2026-06'} if rank==15 else set()
    return [t for t in period(start,end) if t not in holes]


def discard(tags,kind):
    # Dropping a raw month removes both adjacent edges. No edge is reconnected.
    removed = {t:({t} if kind=='change' else {shift(t,-1),t}) for t in tags}
    for key in sorted(set().union(*removed.values())):
        remaining = [t for t in tags if key not in removed[t]]
        if len(remaining)>=3:
            yield remaining


def public(v):
    qs.validate(v)
    require(v['plan']['windows']==WINDOWS and qs.M==MONTHS and v['plan']['primary']==10 and
            v['plan']['last_spot']=='2026-06-12' and qs.KEYS==PARTS,'Design')
    require(set(v['local_sha256'])=={'links.csv'} and len(v['local_sha256']['links.csv'])==64,
            'Input tape receipt')
    for rec,(rank,quote,real) in zip(v['cases'],DESIGNS,strict=True):
        require((rec['rank'],rec['quote'],rec['real'])==(rank,quote,real),'All 12 definitions')
        for w,(start,end) in WINDOWS.items():
            group = rec[w]
            tags = coverage(rank,w)
            holes = [m for m in period(start,end) if m not in tags]
            require(group['available']==len(tags) and [r['month'] for r in group['omissions']]==holes,
                    'Calendar and missing pairs')
            full = group['full']
            if len(tags)<3:
                require(full is None,'No regression with fewer than three changes')
            else:
                require(full['n']==len(tags) and np.isfinite(list(full.values())).all() and
                        full['sd_ratio']+1.e-12>=abs(full['same_return']),'Scale and covariance bound')
                close(full['minus_spot'],-1.,1.e-12)
                close(full['beta']+1.,sum(full[k] for k in PARTS[:-1]),1.e-12)
            for cut in ('change','month'):
                n = len(list(discard(tags,cut)))
                d = group[cut]
                require(d['n']==n and set(d['ranges'])==(set(RANGES) if n else set()),'Deletion counts')
                for key,(lo,hi) in d['ranges'].items():
                    require(np.isfinite([lo,hi]).all() and lo<=hi,'Ordered finite deletion range')
                    if key=='minus_spot':
                        close(lo,-1.,1.e-12)
                        close(hi,-1.,1.e-12)


class QuoteSplitTests(unittest.TestCase):
    def test_all_windows(self):
        public(read(qs.OUT))

    def test_tamper(self):
        for kind in ('omission','identity','cut','count'):
            v = deepcopy(read(qs.OUT))
            g = v['cases'][-1]
            if kind=='omission':
                g['hold']['omissions'][0]['month'] = '2026-04'
            if kind=='identity':
                g['reference']['full']['minus_spot'] += .5
                g['reference']['full']['roll'] -= .5
            if kind=='cut':
                g['discovery']['month']['ranges']['minus_spot'] = [-1.,-.5]
            if kind=='count':
                g['reference']['month']['n'] -= 1
            with self.assertRaises(ValueError):
                public(v)

    def test_no_bridging(self):
        tags = ['2025-10','2025-11','2025-12','2026-01','2026-02']
        samples = list(discard(tags,'month'))
        self.assertEqual(len(samples),6)
        self.assertIn(['2025-10','2025-11','2026-02'],samples)
        self.assertNotIn(['2025-10','2025-11','2026-01','2026-02'],samples)
        self.assertEqual(len(list(discard(tags[:4],'month'))),2)

    def test_artificial_repricing(self):
        # A same-contract price can stay put even though the nearby contract changes.
        days = {t:[t+'-01'] for t in MONTHS}
        spot,cpi,codes,data = {},{},{},{}
        for i,t in enumerate(MONTHS):
            d = days[t][0]
            cpi[t] = 1.01**i
            codes[t] = lc(shift(t,1))
            spot[d] = 100.+i
            for lead in (1,2):
                k = lc(shift(t,1) if lead==1 else shift(shift(t,1),1))
                value = 130+i+lead
                data[k,d] = dict(o=value,h=value+1,l=value-1,c=value,p=1,v=2,s=value+1)
        for real in (False,True):
            tape = qs.series((days,spot,cpi,codes,data),1,'close',real)
            for row in tape:
                close(row['same_return'],-log(1.01) if real else 0.,1.e-12)
                self.assertGreater(row['roll'],0.)
                close(row['basis'],sum(row[k] for k in PARTS),1.e-12)


def workbook(book):
    """Use the unmodified worksheet's stored values and its date serials."""
    require(digest(book)==read(qs.lo.REG)['spot']['sha256'],'Signed spot input')
    result = {}
    with ZipFile(book) as archive:
        contents = ET.fromstring(archive.read('xl/workbook.xml'))
        key, = [v for sheet in contents.findall('.//{*}sheet') if sheet.get('name')=='锂'
                for k,v in sheet.attrib.items() if k.endswith('}id')]
        rel = ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
        path, = [item.get('Target') for item in rel if item.get('Id')==key]
        sheet = ET.fromstring(archive.read('xl/'+path))
        for row in sheet.findall('.//{*}row'):
            num = row.get('r')
            data = {c.get('r'):c.findtext('{*}v') for c in row.findall('{*}c')}
            if int(num)<4 or not data.get('A'+num) or not data.get('F'+num):
                continue
            day = (date(1899,12,30)+timedelta(days=int(float(data['A'+num])))).isoformat()
            if '2024-05-01'<=day<='2026-06-12':
                require(day not in result,'Unique spot date')
                result[day] = 10000.*float(data['F'+num])
    return result


def futures(base):
    folder = base/'第一阶段_产业依据与方程检验/研究复核/补采_期货'
    data = {}
    dates = {t:set() for t in MONTHS}
    for item in read(qs.lo.FUTURES)['files']:
        file = folder/item['name']
        if not file.name.startswith('sina_lc'):
            continue
        require(digest(file)==item['sha256'],'Signed contract bars')
        code = item['url'].split('symbol=')[-1]
        require(code.lower()==file.stem[5:],'Contract label')
        text = file.read_text(encoding='utf8')
        for record in json.loads(text[text.index('['):text.rindex(']')+1]):
            d = record['d']
            if d[:7] in dates:
                require((code,d) not in data,'Duplicate contract/date')
                data[code,d] = record
                dates[d[:7]].add(d)
    require(len(dates['2026-02'])==14 and sorted(dates['2026-06'])[14]=='2026-06-22' and
            ('LC2607','2026-06-22') in data,'June cutoff versus genuinely absent February rank')
    return data,{m:sorted(v) for m,v in dates.items()}


def regression(tape,tags):
    """Fit each component separately with an intercept; all slopes use the same spot growth."""
    x = np.array([tape[t]['spot'] for t in tags])
    y = np.array([[tape[t][k] for k in ('basis',*PARTS)] for t in tags])
    design = np.column_stack((np.ones(len(tags)),x))
    coefficients,_,rank,_ = np.linalg.lstsq(design,y,rcond=None)
    require(rank==2 and len(tags)>=3,'Full-rank regression')
    return dict(n=len(tags),correlation=np.corrcoef(x,y[:,0])[0,1],beta=coefficients[1,0],
                sd_ratio=np.std(y[:,3],ddof=1)/np.std(x,ddof=1),
                **dict(zip(PARTS,coefficients[1,1:],strict=True)))


def local(base,book,out):
    receipt = read(qs.OUT)
    public(receipt)
    require(receipt==read(out/'audit.json'),'Run and published receipt')
    raw = rows(out/'links.csv',receipt['local_sha256']['links.csv'])
    index = {(int(r['rank']),r['quote'],r['real'],r['month']):r for r in raw}
    require(len(index)==len(raw)==288,'All and only joint pairs')
    spots = workbook(book)
    bars,calendar = futures(base)
    inflation = mapped([r for r in rows(qs.lo.NBS) if r['series']=='CPI' and r['measure']=='mom'],'month')
    chain = mapped(rows(qs.lo.CHAIN),'month')
    visited,full_tests,cuts = set(),0,0
    for (rank,quote,real),case in zip(DESIGNS,receipt['cases'],strict=True):
        tape = {}
        for t in MONTHS[1:]:
            prev = shift(t,-1)
            if min(len(calendar[t]),len(calendar[prev]))<rank:
                continue
            old,day = calendar[prev][rank-1],calendar[t][rank-1]
            if max(old,day)>'2026-06-12':
                require(day=='2026-06-22' and day not in spots,'Common cutoff')
                continue
            # At the earlier date use two distinct contracts. The second must
            # be the very same delivery month as in the current observation.
            common,near = lc(shift(t,1)),lc(t)
            p0,p1 = spots[old],spots[day]
            key = (rank,quote,str(real),t)
            entry = index[key]
            require([entry[k] for k in ('prev','day','contract')]==[old,day,common],'Alignment')
            visited.add(key)
            keyprice = 's' if quote=='settlement' else 'c'
            records = [bars[near,old],bars[common,old],bars[common,day]]
            require(all(float(r['v'])>0 and float(r['p'])>0 and float(r[keyprice])>0 for r in records),
                    'Positive raw prices and active bars')
            u,v,w = [float(r[keyprice]) for r in records]
            tpi = log1p(float(inflation[t]['rate_pct'])/100.)
            close(tpi,log(float(chain[t]['cpi_chain_2020_01'])/
                          float(chain[prev]['cpi_chain_2020_01'])),1.e-9)
            adj = tpi if real else 0.
            change = log(p1)-log(p0)-adj
            delta = log(w)-log(v)-adj
            values = dict(prev_spot=p0,current_spot=p1,prev_near=u,prev_same=v,current=w,
                          inflation=adj,spot=change,basis=log(w)-log(p1),old_basis=log(u)-log(p0),
                          roll=log(v)-log(u),same_return=delta,minus_spot=-change)
            close(values['basis'],sum(values[k] for k in PARTS),1.e-12)
            for name,value in values.items():
                close(float(entry[name]),value,1.e-11)
            tape[t] = values
        for name,(start,end) in WINDOWS.items():
            tags = [m for m in tape if start<=m<=end]
            require(tags==coverage(rank,name),'All omissions and support')
            stats = case[name]
            if len(tags)<3:
                require(stats['full'] is None,'No unsupported slope')
                continue
            expected = regression(tape,tags)
            for k,v in expected.items():
                close(v,stats['full'][k],1.e-10)
            full_tests += 1
            for kind in ('change','month'):
                samples = [regression(tape,s) for s in discard(tags,kind)]
                cuts += len(samples)
                require(len(samples)==stats[kind]['n'],'Deletion count')
                for k in RANGES:
                    vals = [r[k] for r in samples]
                    close(min(vals),stats[kind]['ranges'][k][0],1.e-10)
                    close(max(vals),stats[kind]['ranges'][k][1],1.e-10)
    require(visited==set(index),'No hidden pairs or repeated rows')
    print('Verified',len(DESIGNS),'definitions,',len(visited),'monthly links,',
          full_tests,'full regressions and',cuts,'deletions.')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
