"""Verify monthly route quantities directly from the coordinates of public PDF tables."""
from copy import deepcopy
from datetime import datetime,timedelta
from pathlib import Path
import re
import sys
import unittest

from scripts.lc_evidence import production_followup as pf
from scripts.lc_evidence.record import digest, mapped, months, read, require, rows


class Production(unittest.TestCase):
    def test_support(self):
        v = pf.validate(read(pf.OUT))
        self.assertEqual(v['months'],months('2026-02','2026-06'))
        self.assertEqual(v['comparisons'],1084)
        self.assertEqual(v['differences'],0)
        self.assertEqual(v['issues'][3:6],['2026-06-11','2026-07-23','2026-08-28'])
        self.assertEqual(v['listed'],'2026-07-24')
        self.assertEqual(v['overlap']['192']['n'],9)
        self.assertEqual(v['overlap']['236']['n'],6)
        self.assertEqual(v['overlap']['th0828']['end'],'2026-06')
        for edit in (lambda a:a['months'].pop(),lambda a:a.update(selected='th0828'),
                     lambda a:a['overlap']['th0611']['mismatches'].update(sc=1),
                     lambda a:a['issues'].insert(4,'2026-07-03')):
            w = deepcopy(v)
            edit(w)
            self.assertRaises(ValueError,pf.validate,w)

    def test_fail_closed(self):
        text = ('碳酸锂月度产量 总产量 同比 环比 锂辉石 锂云母 盐湖 回收 碳酸锂产量（吨）\n'
                '2026/6/30  19  2.1 -3  5  6  7  1\n数据来源：SMM、iFinD、通惠期货研发部')
        self.assertEqual(pf.extract(text,'2026-07-23')['2026-06']['q'],18)
        for a,b in [('月度','月度预计'),('产量','排产'),('6/30','6/25'),('6/30','7/31'),
                    ('19','18'),('云母 盐湖','盐湖 锂云母'),('5  6','5.5  6')]:
            self.assertRaises(ValueError,pf.extract,text.replace(a,b),'2026-07-23')

    def test_vintage_difference(self):
        rows0 = []
        x = pf.compare({'2026-05':dict(sc=100)},{'2026-05':dict(sc=98)},'example',rows0)
        self.assertEqual(x['mismatches'],{'sc':1})
        self.assertEqual(rows0[0]['difference'],2)


def across(words,label):
    return [r['text'] for r in sorted(words,key=lambda t:t['x0'])
            if r['x0']>label['x0'] and abs(r['top']-label['top'])<2]


def page_table(page,columns):
    words = page.extract_words()
    dates = [w for w in words if re.fullmatch(r'20\d\d/\d{1,2}/\d{1,2}',w['text'])]
    require(len(dates)==29,'Monthly dates')
    first = min(dates,key=lambda r:r['top'])
    headings = sorted((w['x0'],w['text']) for w in words if w['x0']>first['x0'] and
                      4<first['top']-w['top']<18)
    require([text for _,text in headings]==columns,'PDF column order')
    table = {}
    for mark in dates:
        d = datetime.strptime(mark['text'],'%Y/%m/%d')
        m = d.strftime('%Y-%m')
        row = across(words,mark)
        require((d+timedelta(days=1)).day==1 and m not in table and len(row)==len(columns),
                'Full dated row')
        table[m] = dict(zip(columns,row,strict=True))
    return table


def parse_pdf(path,page):
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        qty = page_table(pdf.pages[page-1],['总产量','同比','环比','锂辉石','锂云母','盐湖','回收'])
        rates = page_table(pdf.pages[page],['碳酸锂','氢氧化锂','锂辉石','锂云母','盐湖'])
    require(sorted(qty)==sorted(rates)==months(min(qty),max(qty)),'Month join')
    data = {}
    for t,r in qty.items():
        q = int(r['总产量'])-int(r['回收'])
        require(q==sum(int(r[k]) for k in ('锂辉石','锂云母','盐湖')),'Three primary routes')
        data[t] = dict(sc=int(r['锂辉石']),mica=int(r['锂云母']),salt=int(r['盐湖']),
                       recycle=int(r['回收']),q=q,total=int(r['总产量']),
                       sc_rate=int(rates[t]['锂辉石']),mica_rate=int(rates[t]['锂云母']),
                       salt_rate=int(rates[t]['盐湖']))
    return data


def local(base,src,out):
    import pdfplumber

    v = pf.validate(read(out/'audit.json'))
    require(v==read(pf.OUT),'Public certificate')
    reg = pf.protocol()
    require(pf.archives(src,reg)==v['issues'],'Official weekly listings')
    old = base/'第一阶段_产业依据与方程检验/研究复核/来源原件/TH2603.pdf'
    require(digest(old)==reg['previous_sha256'],'March report')
    data = {'march':parse_pdf(old,14)}
    for key,p in [('th0420',14),('th0611',13),('th0723',13),('th0828',13)]:
        data[key] = parse_pdf(src/(key+'.pdf'),p)
    private = {k:rows(out/k,h) for k,h in v['local_sha256'].items()}
    versions = {(r['source'],r['month']):r for r in private['vintages.csv']}
    require(len(versions)==len(private['vintages.csv'])==145,'All vintage rows')
    for k,block in data.items():
        for t,z in block.items():
            r = versions.pop((k,t))
            require(all(float(r[a])==value for a,value in z.items()),'Vintage data')
    with pdfplumber.open(src/'hc0605.pdf') as pdf:
        words = pdf.pages[10].extract_words()
        label, = [w for w in words if w['text']=='5月产量（吨）']
        data['hc0605'] = {'2026-05':dict(zip(pf.ROUTES,map(int,across(words,label)),strict=True))}
    for key,certificate,path,cols in (
            ('192',pf.F192,base/'高库存持续降载_20261223/产线边界_对照B/survey.csv',(*pf.COLS,*pf.RATES)),
            ('236',pf.F236,src.parent/'后期核验A/levels.csv',pf.COLS)):
        old = rows(path,read(certificate)['local_sha256'][path.name])
        data[key] = {}
        for row in old:
            fields = {k:float(row[k]) for k in cols if k in row}
            if 'q' not in fields:
                fields['q'] = fields['total']-fields['recycle']
            else:
                fields['total'] = fields['q']+fields['recycle']
            data[key][row['month']] = fields
    primary = data['th0723']
    meta = reg['sources']['th0723']
    for filename,cols,page in [('levels.csv',pf.COLS,13),('rates.csv',pf.RATES,14)]:
        by = mapped(private[filename],'month')
        require(list(by)==months('2026-02','2026-06'),'Complete target')
        for t,r in by.items():
            require(all(int(r[c])==primary[t][c] for c in cols) and r['sha256']==meta['sha256']
                    and r['source_url']==meta['url'] and r['issue']=='2026-07-23' and
                    int(r['page'])==page,'Single source and edition')
    checks = {(r['source'],r['month'],r['field']):r for r in private['checks.csv']}
    require(len(checks)==len(private['checks.csv'])==v['comparisons'],'All comparisons')
    for key,tab in data.items():
        if key=='th0723':
            continue
        for t in set(primary)&set(tab):
            for k,value in tab[t].items():
                r = checks.pop((key,t,k))
                require(int(r['selected'])==primary[t][k]==value==int(r['comparison'])
                        and int(r['difference'])==0,'Agreement across editions')
    require(not checks and not versions,'No skipped or repeated checks')
    print('Verified 145 monthly rows in five vintages by PDF coordinates, 1,084 comparisons, '
          'five monthly observations and four new production months.')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
