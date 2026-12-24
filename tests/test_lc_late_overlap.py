"""Portable coverage and independent, opt-in source reproduction for section 236."""
import json
import re
import sys
import unittest
from collections import defaultdict
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from scripts.lc_evidence import late_overlap as a
from scripts.lc_evidence.record import close, digest, mapped, measurement, read, require, rows


class TestLateOverlap(unittest.TestCase):
    def test_receipt(self):
        r = a.validate(read(a.OUT))
        self.assertEqual(r['quotes']['bridge']-r['quotes']['missing']-r['quotes']['equal'],8)
        self.assertEqual(r['inventory']['dates'],['2025-09-25','2025-10-30','2025-11-27',
                                                 '2025-12-31','2026-01-29','2026-02-26'])
        self.assertEqual(r['quotes']['d10'],['2025-09-12','2025-10-22','2025-11-14',
                                            '2025-12-12','2026-01-16','2026-02-13'])

    def test_reject_tamper(self):
        for name,key,val in [('quotes','equal',535),('quotes','withheld',[]),
                             ('inventory','original_missing',0),('inventory','covered',86),
                             ('inventory','grid_points',0.),('plan','reserved_from','2026-04-01')]:
            v = deepcopy(read(a.OUT))
            v[name][key] = val
            with self.assertRaises(ValueError):
                a.validate(v)

    def test_stack_edges(self):
        lo,mid,hi = a.bounds(23.4,118.68)
        self.assertLess(lo,mid)
        self.assertLess(mid,hi)
        for bottom in (-.12,.12):
            for top in (-.12,.12):
                for delta in (-.24,.24):
                    v = 160000*(23.4+bottom-top)/(118.68+delta)
                    self.assertTrue(lo-1.e-8<=v<=hi+1.e-8)
        with self.assertRaises(ValueError):
            a.bounds(.24,118.)

    def test_identification(self):
        ticks = [(date.fromisoformat(m+'-01')-date(2025,3,1)).days
                 for m in a.months('2025-03','2026-02')]
        with self.assertRaises(ValueError):
            a.dates([0,7,14],ticks,[])
        with self.assertRaises(ValueError):
            a.dates([0,7,14.5],ticks,['2025-03-20','2025-03-27','2025-04-03'])


def raw_book(book):
    """Read persisted Excel worksheet values directly from XML."""
    result = {}
    with ZipFile(book) as z:
        wb = ET.fromstring(z.read('xl/workbook.xml'))
        key, = [next(v for k,v in el.attrib.items() if k.endswith('}id'))
                for el in wb.findall('.//{*}sheet') if el.get('name')=='锂']
        path, = [r.get('Target') for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
                 if r.get('Id')==key]
        sheet = ET.fromstring(z.read('xl/'+path))
        for r in sheet.findall('.//{*}row'):
            if int(r.get('r'))<4:
                continue
            cells = {c.get('r')[:-len(r.get('r'))]:c.findtext('{*}v') for c in r.findall('{*}c')}
            if not cells.get('A'):
                continue
            day = (date(1899,12,30)+timedelta(days=int(float(cells['A'])))).isoformat()
            if day>='2026-03-01':
                break
            if cells.get('F'):
                result[day] = float(cells['F'])*10000
    return result


def geometry(page,weekly):
    """Read PDF path operands with pypdf. Start at Oct 9 and use rounded step distances."""
    shapes,ticks,axis = defaultdict(list),[],{}
    points = []

    def draw(op,args,cm,tm):
        if op in [b'm',b'l']:
            u,v = map(float,args)
            if op==b'm':
                points.clear()
            points.append((u,v))
            if (op==b'l' and len(points)==2 and u>532 and u==points[0][0] and
                    abs(points[0][1]-284.68)<.01 and abs(v-282.1)<.01):
                ticks.append(u)
        elif op==b'h' and len(points)==4:
            (x,hi),(xr,hi2),(xr2,lo),(xl,lo2) = points
            if 532<x<879 and 0<xr-x<1 and 284.67<=lo<hi<=404:
                require((xr,lo,x,hi)==(xr2,lo2,xl,hi2) and list(cm)==[1,0,0,1,0,0],'Rectangle')
                shapes[(x+xr)/2].append((lo,hi))

    def label(text,cm,tm,font,size):
        if 498<tm[4]<523 and tm[5]>280 and text.strip().isdigit():
            axis[int(text.strip())] = tm[5]

    page.extract_text(visitor_operand_before=draw,visitor_text=label)
    require(len(ticks)==12 and len(shapes)==49 and len(axis)==9,'Independent shapes')
    ysize = axis[160000]-axis[0]
    xsize = ticks[-1]-ticks[0]
    keys = sorted(shapes)
    day0 = date(2025,10,9)
    maxerr = 0.
    for j,rec in enumerate(weekly):
        u = keys[j]
        # A fill and an outline can follow the identical closed path.
        intervals = sorted(set(shapes[u]))
        require(len(intervals)==3 and intervals[0][1]==intervals[1][0]
                and intervals[1][1]==intervals[2][0],'Three separate layers')
        dx = u-keys[28]
        shift = (date.fromisoformat(rec['date'])-day0).days
        for step in (dx-.24,dx+.24):
            for w in (xsize-.24,xsize+.24):
                e = abs(337*step/w-shift)
                require(e<.5,'Unresolved day')
                maxerr = max(maxerr,e)
        for k,(bottom,top) in zip(['other','downstream','smelter'],intervals,strict=True):
            for suffix,edge in [('lo',-.24),('mid',0.),('hi',.24)]:
                close(float(rec[k+'_'+suffix]),160000*(top-bottom+edge)/(ysize-edge),1.e-7)
    return maxerr


def local(base,book,out):
    from pypdf import PdfReader
    r = a.validate(read(a.OUT))
    require(read(out/'audit.json')==r and digest(book)==a.PLAN['spot']['sha256'],'Run receipt')
    data = {k:rows(out/k,sha) for k,sha in r['local_sha256'].items()}
    h = base/'第一阶段_产业依据与方程检验/研究复核'
    p = h/'来源原件/TH2603.pdf'
    require(digest(p)==a.PLAN['production']['sha256'],'PDF')
    pdf = PdfReader(p)
    week = data['weekly_interval.csv']
    require(len(week)==48 and [w['date'] for w in week]==sorted({w['date'] for w in week}),'Week labels')
    err = geometry(pdf.pages[16],week)
    stocks = mapped(measurement(h,'stocks_local.csv','计算结果'),'date')
    for w in week[:29]:
        for col,k in [('other','other'),('down','downstream'),('producer','smelter')]:
            v = float(stocks[w['date']][col])
            require(float(w[k+'_lo'])<=v<=float(w[k+'_hi']),'Published weekly inventory')
    q = {}
    for line in pdf.pages[13].extract_text().splitlines():
        if re.match(r'20\d\d/\d+/\d+ ',line):
            fields = line.split()
            y,m,d = map(int,fields[0].split('/'))
            if (2025,9)<=(y,m)<=(2026,2):
                q[f'{y}-{m:02d}'] = [int(x) for x in [fields[1],*fields[-4:]]]
    require(len(q)==6,'Six output totals')
    prices = raw_book(book)
    bridge = data['spot_bridge.csv']
    earlier = mapped(measurement(h,'daily_local.csv','计算结果'),'date')
    for row in bridge:
        d = row['day']
        close(float(row['source']),float(earlier[d]['P']))
        if d in prices:
            close(float(row['alternative']),prices[d])
            require((row['status']=='equal')==(abs(float(row['source'])-prices[d])<1.e-6),'Price bridge')
        else:
            require(row['status']=='missing' and not row['alternative'],'No imputations')
    bycode,calendar = {},defaultdict(set)
    for m in read(a.FUTURES)['files']:
        if not m['name'].startswith('sina_lc'):
            continue
        file = h/'补采_期货'/m['name']
        require(digest(file)==m['sha256'],'Futures source')
        s = file.read_text(encoding='utf8')
        code = file.stem[-6:].upper()
        bycode[code] = {}
        for entry in json.loads(s[s.index('['):s.rindex(']')+1]):
            d = entry['d']
            calendar[d[:7]].add(d)
            bycode[code][d] = (float(entry['c']),float(entry['s'])) if d<'2026-03-01' else None
    require(len(bycode)==33 and [row['day'] for row in bridge]==
            sorted(d for m,v in calendar.items() if m<='2025-09' for d in v),'Initial days')
    for row in data['quotes.csv']+data['daily_check.csv']:
        d,code = row['day'],row['contract']
        close(float(row['spot']),prices[d])
        require((int(row['close']),int(row['settle']))==bycode[code][d] and
                (date.fromisoformat(d[:7]+'-28')+timedelta(days=4)).strftime('LC%y%m')==code,'Price day')
        if 'proxy' in row:
            require(d==sorted(calendar[d[:7]])[9] and row['last_bar']==max(bycode[code]) and
                    row['proxy']==sorted(calendar[row['last_bar'][:7]])[9],'Tenth day')
            for kind in ('proxy','last_bar'):
                if row[kind]<'2026-03-01':
                    close(prices[row[kind]],float(row[kind+'_spot']))
                else:
                    require(row[kind+'_spot']=='','No reserved target')
    require([r['day'] for r in data['daily_check.csv']]==
            sorted(d for m,v in calendar.items() if '2025-10'<=m<'2026-03' for d in v),'Later days')
    monthly = mapped(data['quotes.csv'],'month')
    chain = mapped(rows(a.CHAIN),'month')
    for j,row in enumerate(data['levels.csv']):
        t = row['month']
        require(t==a.ANCHORS[j] and all(row[k]==monthly[t][k] for k in a.SCHEMA[:6]),'Month join')
        close(float(row['cpi']),float(chain[t]['cpi_chain_2020_01']),2.e-10)
        require([int(float(row[k])) for k in ('sc','mica','salt','recycle')]==q[t][1:],'Route cells')
        close(float(row['q']),q[t][0]-q[t][-1])
        bar = [v for v in week if v['date'].startswith(t)][-1]
        require(row['chart_date']==bar['date'] and all(row['chart_'+k]==bar['smelter_'+k]
                for k in ('lo','mid','hi')),'Final weekly point')
        require((bool(row['stock_smm']),bool(row['stock_mysteel']))==(j==0,j==0),'No replacements')
    print('Source replay 33 contracts, 535 + 94 dates, 48 x 3 intervals. Largest day error',err)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
