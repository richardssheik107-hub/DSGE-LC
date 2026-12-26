"""Source receipt and independent checks, including an optional second PDF engine."""
from collections import Counter
from decimal import Decimal as D
import hashlib
import json
from pathlib import Path
import re
import sys
import unittest

from scripts.lc_evidence import delivery_firms as f
from scripts.lc_evidence.record import rows

# Independent transcription of 39 reports in hundredths of a tonne, blanks distinct from zero.
TRANSCRIPTION = 'd8e1d20b122198acb96e0fe80a80dff1ffe69a0c0e7cbf3f7f71d60786ffaf7d'


class DeliveryChecks(unittest.TestCase):
    def test_sources(self):
        receipt = f.verify()['counts']
        reports = f.P['sources']
        self.assertEqual(Counter(r['code'] for r in reports),{'000408':12,'000792':12,'600499':12,'002756':3})
        self.assertEqual(len({x['sha256'] for x in reports}),39)
        self.assertEqual(len({x['url'] for x in reports}),39)
        for x in reports:
            self.assertTrue(1<=x['page']<=x['pages'])
            self.assertTrue(x['url'].startswith('https://static.cninfo.com.cn/finalpage/'+x['disclosed']+'/'))
            self.assertRegex(x['sha256'],'^[a-f0-9]{64}$')
            self.assertTrue(x['disclosed'][:4]>=x['period'][:4])
        self.assertEqual(receipt['firms']['kd']['signs'],[5,4,2])
        self.assertEqual(receipt['firms']['zg']['signs'],[6,5,0])
        self.assertEqual([receipt[k] for k in ('opposite','opposite_4x')],[2,2])
        self.assertEqual(receipt['firms']['kd']['unmatched_ends'],1)

    def test_display(self):
        self.assertEqual(f.quantity('1.20','万吨'),(D(12000),D(50)))
        self.assertEqual(f.quantity('1,000.0','吨'),(D(1000),D('0.05')))
        self.assertEqual(f.quantity('1','万吨'),(D(10000),D(5000)))
        self.assertEqual(f.movement(100,100),'undetermined')
        with self.assertRaises(ValueError):
            f.quantity('2','元')
        with self.assertRaises(ValueError):
            f.extract(dict(id='kd26H1',unit='万吨'),'碳酸锂产量约1.00万吨、销量约1.00万吨')
        self.assertEqual(f.extract(dict(id='kd26H1',unit='万吨'),
                                   '蓝科锂业实现碳酸锂产量约1.00万吨、销量约1.00万吨。'),('1.00','1.00',''))

    def test_not_a_quarterly_stock_series(self):
        model = []
        for j,p in enumerate(f.CHRONO):
            t = int(p[-1])
            model.append(dict(id=str(j),scope='synthetic',role='primary',period=p,disclosed='',
                              q=10*t,s=8*t,q_half=1,s_half=1,i=50 if j==0 else '',
                              i_half=1 if j==0 else ''))
        end = f.quarterly(model)[-1]
        self.assertEqual((end['stock'],end['stock_check']),('','unobserved'))
        self.assertEqual((end['gap'],end['span_gap'],end['span_half']),(2,22,6))
        with self.assertRaises(ValueError):
            f.quarterly(model[1:])
        model[3]['scope']='group'
        with self.assertRaises(ValueError):
            f.quarterly(model)


def local(root):
    from pypdf import PdfReader
    check = unittest.TestCase()
    for code in 'AB':
        path = root/('企业交付'+code)
        f.verify(path)
        check.assertEqual((path/'audit.json').read_bytes(),f.OUT.read_bytes())
    a = root/'企业交付A'
    mapped = {r['id']:r for r in rows(a/'reports.csv')}
    signed = []
    for record in f.P['sources']:
        k = record['id']
        row = mapped[k]
        pdf = root/'企业交付原档'/(k+'.pdf')
        check.assertEqual(hashlib.sha256(pdf.read_bytes()).hexdigest(),record['sha256'])
        with pdf.open('rb') as h:
            pages = PdfReader(h).pages
            check.assertEqual(len(pages),record['pages'])
            text = re.sub(r'\s+','',pages[int(row['page'])-1].extract_text()).replace(',','')
        check.assertIn('碳酸锂',text)
        qty = []
        for col in 'qsi':
            token = row[col+'_raw'].replace(',','')
            if token:
                check.assertIn(token,text)
                factor = 10000 if row['unit']=='万吨' else 1
                check.assertEqual(D(token)*factor,D(row[col]))
                decimals = len(token.partition('.')[2])
                check.assertEqual(D(row[col+'_half']),D(factor)/(2*10**decimals))
            else:
                check.assertFalse(row[col] or row[col+'_half'])
            qty.append(int(D(row[col])*100) if row[col] else None)
        signed.append([k,*qty])
    check.assertEqual(hashlib.sha256(json.dumps(signed,separators=(',',':')).encode()).hexdigest(),TRANSCRIPTION)
    qtrs = rows(a/'quarters.csv')
    for key in ('zg','kd'):
        items = [r for k,r in mapped.items() if k.startswith(key)]
        prev_i = items[0]
        stock = D(prev_i['i'])
        accum = Counter()
        for idx,item in enumerate(items[1:],1):
            q = next(r for r in qtrs if r['id']==item['id'])
            cum = items[idx-1] if item['period'][-1]!='1' else None
            for name in ('q','s'):
                expected = D(item[name])-(D(cum[name]) if cum else 0)
                check.assertEqual(expected,D(q[name]))
                check.assertEqual(D(item[name+'_half'])+(D(cum[name+'_half']) if cum else 0),D(q[name+'_half']))
            delta = D(q['q'])-D(q['s'])
            stock += delta
            check.assertEqual(D(q['gap']),delta)
            check.assertEqual(D(q['no_adjustment_level']),stock)
            check.assertEqual(prev_i['id'],q['anchor'])
            accum[item['id']] += 1
            if cum:
                accum[cum['id']] -= 1
            width = sum(abs(n)*(D(mapped[id_]['q_half'])+D(mapped[id_]['s_half'])) for id_,n in accum.items())
            check.assertEqual(D(q['span_half']),width)
            check.assertEqual(q['stock'],item['i'])
            if item['i']:
                error = D(item['i'])-stock
                tol = width+D(item['i_half'])+D(prev_i['i_half'])
                check.assertEqual(D(q['adjustment_half']),tol)
                check.assertEqual(D(q['adjustment']),error)
                check.assertEqual(q['stock_check'],'fits' if abs(error)<=tol else 'fails')
                prev_i,stock = item,D(item['i'])
                accum.clear()
            else:
                check.assertFalse(q['adjustment'] or q['adjustment_half'])
    print('39 PDFs, paired copies, direct quantities and 22 stock-flow bridges independently checked')


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]))
    else:
        unittest.main()
