"""Public logic tests, plus independent local PDF, geometry and distance checks for section 326."""
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import argparse
import re
import unittest

from scripts.lc_evidence import emp_late as m
from scripts.lc_evidence.record import close, mapped, months, read, require, rows


def hc_check(folder, tables):
    import pdfplumber
    meta = read(m.REG)['sources']
    result = {}
    for r in tables['hc_secondary.csv']:
        item = meta[r['report']]
        with pdfplumber.open(folder/item['file'],pages=[item['page']]) as pdf:
            cells = [a for a in pdf.pages[0].extract_words() if a['x0']>620 and
                     89<a['top']<130 and re.fullmatch('-?[0-9]+',a['text'])]
        require(len(cells)==8,'Printed quantity and increment blocks')
        records = sorted(cells,key=lambda a:(round(a['top']),a['x0']))
        t = r['month']
        for suffix,start in [('_t',0),('_reported_delta',4)]:
            vals = [int(a['text']) for a in records[start:start+4]]
            require(vals==[int(r[k+suffix]) for k in m.th.ROUTES], 'Independent Hicend extraction')
            if start==0:
                result[t] = vals
    require(list(result)==[m.BEGIN,*m.TARGET], 'Six observed Hicend levels')
    for r,(t0,t1) in zip(tables['hc_secondary.csv'][1:],zip([m.BEGIN,*m.TARGET],m.TARGET),strict=True):
        for j,k in enumerate(m.th.ROUTES):
            require(int(r[k+'_gap'])==result[t1][j]-result[t0][j]-int(r[k+'_reported_delta']),
                    'Hicend vintage break')
    return result


def th_check(folder,old,tables):
    import pdfplumber
    source = read(m.REG)['sources']
    source['th0828'] = read(m.th.REG)['sources']['th0828']
    control = {(r['report'],r['month']):r for r in tables['th_editions.csv']}
    require(len(control)==len(tables['th_editions.csv'])==87, 'Three versions')
    for k in ('th0828','th0911','th1109'):
        spec = source[k]
        p = spec['page']
        file = (old if k=='th0828' else folder)/spec['file']
        with pdfplumber.open(file,pages=[p,p+1]) as pdf:
            for page in pdf.pages:
                words = page.extract_words()
                dates = [x for x in words if re.fullmatch(r'20\d\d/\d{1,2}/\d{1,2}',x['text'])]
                require(len(dates)==29,'Calendar entries')
                for entry in dates:
                    y,mm,_ = entry['text'].split('/')
                    r = control[k,f'{y}-{int(mm):02}']
                    ordered = sorted((w['x0'],w['text']) for w in words
                                     if w['x0']>540 and abs(w['top']-entry['top'])<1.)
                    cols = [v for _,v in ordered]
                    if page.page_number==p:
                        require(cols[0]==r['total'],'Total')
                        if k=='th0828':
                            require(len(cols)==7 and cols[-4:]==[r[field] for field in m.th.ROUTES],
                                    'Actual route headings')
                        else:
                            require(len(cols)==5 and int(cols[0])==sum(map(int,cols[-2:])) and
                                    not any(r[field] for field in m.th.ROUTES),'Grade, no route')
                    else:
                        require(len(cols)==5 and cols[-3:]==[r[f] for f in m.th.RATES],
                                'Utilization')
    for r in tables['th_targets.csv']:
        if not r['report']:
            require(not any(r[k] for k in m.FIELDS), 'No fill')
        else:
            require(all(r[k]==control[r['report'],r['month']][k] for k in m.FIELDS), 'Selected fields')


def chart_check(base,folder,values,v):
    from pypdf import PdfReader
    ea = read(m.EA)['public_files']
    private = base/'供给扩张_20261225/同源口径A/原件'
    items = read(m.REG)['sources']
    all_rows = {(r['report'],r['month'],float(r['pt'])):r for r in values}
    n = 0
    for key,results in v['supplement'].items():
        f = (private/ea[key]['name']) if key in ea else (folder/items[key]['file'])
        # Parse drawing operators directly, without the production chart reader.
        operators = PdfReader(f).pages[9].get_contents().operations
        rects = [tuple(map(float,p)) for p,op in operators if op==b're' and len(p)==4]
        frame, = [b for b in rects if b[0]>500 and b[1]>325 and 200<b[2]<210 and b[3]>90]
        groups = defaultdict(list)
        for x,y,width,height in rects:
            if frame[0]<x<frame[0]+frame[2] and 2.3<width<2.5 and y>340:
                groups[x].append((y,height))
        dates = months('2024-01','2026-10' if key.startswith('EA202611') else '2026-11')
        require(len(groups)==len(dates),'Only visible columns')
        for width in [.12,.5]:
            bounds = []
            for x,t in zip(sorted(groups),dates,strict=True):
                elements = sorted(groups[x],reverse=True)
                require(len(elements)==4,'All stack layers')
                heights = [h for y,h in elements]
                heights.append(sum(elements[0])-elements[-1][0])
                r = all_rows[key,t,width]
                for name,h in zip(m.chart.KEYS,heights,strict=True):
                    for side,sgn in [('lo',-1),('hi',1)]:
                        value = float(r[name+'_'+side])
                        close(value*(frame[3]-sgn*2*width),150000*(h+sgn*2*width),1.e-6)
                n += 1
                if t in m.TARGET:
                    # Enumerate all corners to avoid imposing a simultaneous marginal endpoint.
                    from itertools import product
                    samples = []
                    for pos in product(('lo','hi'),repeat=3):
                        z = [float(r[k+'_'+b]) for k,b in zip(m.prior.ROUTES,pos,strict=True)]
                        samples.append([q/sum(z) for q in z])
                    bounds.append([(min(q),max(q)) for q in zip(*samples)])
            scores = results[str(width)]['score']
            for name,weights in v['weights'].items():
                greatest,least = [],[]
                for sample in bounds:
                    greatest.append(max(max(abs(z-w) for z in pair) for pair,w in zip(sample,weights)))
                    least.append(max(abs(w-min(max(w,lo),hi)) for (lo,hi),w in zip(sample,weights)))
                close(scores[name][0],sum(least)/len(least),1.e-12)
                close(scores[name][1],sum(greatest)/len(greatest),1.e-12)
    require(n==len(all_rows)==len(values)==346,'Five editions on both margins')


def local(base,cut,src,out):
    v = m.validate(read(m.OUT))
    require(read(out/'audit.json')==v,'Published and local certificate')
    tables = {name:rows(out/name,h) for name,h in v['local_sha256'].items()}
    hc = hc_check(src,tables)
    th_check(src,base/'改期与市场_20261225/产量延续A',tables)
    chart_check(base,src,tables['ea_bounds.csv'],v)
    history = mapped(rows(cut/'routes.csv',v['history']),'month')
    comparisons = tables['comparison.csv']
    require(len(comparisons)==30,'No missing comparisons')
    for label,window in m.RULES['weights'].items():
        values = [sum(int(history[t][k+'_t']) for t in months(*window)) for k in m.prior.ROUTES]
        w = [F(x,sum(values)) for x in values]
        require(list(map(float,w))==v['weights'][label], 'Historical shares')
        for group,dates in [('HC',m.TARGET),('HC_Aug',m.TARGET[1:]),('TH',m.TARGET[:1])]:
            scores = []
            for t in dates:
                row, = [r for r in comparisons if (r['sample'],r['reference'],r['month'])==(group,label,t)]
                q = ([int(tables['th_targets.csv'][0][k]) for k in m.prior.ROUTES] if group=='TH'
                     else hc[t][:3])
                gap = [F(x,sum(q))-z for x,z in zip(q,w,strict=True)]
                val = max(map(abs,gap))
                close(float(row['tv']),float(val),1e-12)
                close(float(row['sc_gap']),float(gap[0]),1e-12)
                scores.append(val)
            if group!='TH':
                key = 'hc' if group=='HC' else 'hc_from_aug'
                close(v['metrics'][key]['distance'][label]['mean_tv'],float(sum(scores)/len(scores)))
    print('Checked 87 Tonghui edition-months, six Hicend tables, 346 geometry bounds, 30 comparisons')


class TestLate(unittest.TestCase):
    def test_public(self):
        v = m.validate(read(m.OUT))
        self.assertEqual(v['primary']['availability']['2026-08']['complete'],[])
        self.assertEqual(v['hc_gap']['2026-07'],4)

    def test_no_grade_substitution(self):
        v = read(m.OUT)
        v['primary']['availability']['2026-08']['missing'] = []
        with self.assertRaises(ValueError):
            m.validate(v)

    def test_unchanged_weights(self):
        v = read(m.OUT)
        v['weights']['pre_joint'] = v['weights']['all'][:]
        with self.assertRaises(ValueError):
            m.validate(v)

    def test_interval_and_distance(self):
        heights = [3.,4.,6.,2.,15.]
        q = m.chart.intervals((heights,20.),.12)
        shares = m.chart.shares(q)
        lo,hi = m.chart.score(shares,[1/3]*3)
        self.assertLessEqual(lo,6/13-1/3)
        self.assertGreaterEqual(hi,6/13-1/3)

    def test_no_bridge(self):
        with self.assertRaises(ValueError):
            m.assess({},['2026-06','2026-08'],{},'mock',[])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',type=Path,nargs=4,required=True)
    local(*parser.parse_args().local)
