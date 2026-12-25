"""Portable checks plus an opt-in second PDF extractor for section 334."""
import argparse
from decimal import Decimal as D
from pathlib import Path
import re
import unittest

from scripts.lc_evidence import emp_rawstock_tq as m
from scripts.lc_evidence.record import (VERIFY, check_hashes, digest, fingerprints, mapped, read,
                                        require, rows, write_json)

FILES = [Path(__file__).resolve(),m.OUT,*m.FILES]
CHECK = VERIFY/'lc_evidence_emp_rawstock_tq_audit_20261225.json'


def local(src,out):
    import pdfplumber

    certificate = m.validate(read(m.OUT))
    require(certificate==read(out/'audit.json'),'Main result')
    tab = mapped(rows(out/'tianqi.csv',certificate['local_sha256']['tianqi.csv']),'period')
    require(list(tab)==['2007','2008','2009','2010H1'],'Period dates')
    p = {}
    for key,numbers in [('tq10',[5,23,25,53,54,125,151,237,238,267]),('tq17',[168])]:
        info = read(m.REG)['source'][key]
        doc = src/info['file']
        require(info['sha256']==digest(doc),'Issuer PDF')
        with pdfplumber.open(doc) as pdf:
            for n in numbers:
                p[n] = pdf.pages[n-1].extract_text()
    def compact(n):
        return ''.join(p[n].split())
    def nums(line):
        return [D(a.replace(',','')) for a in re.findall(r'\d{1,3}(?:,\d{3})*\.\d{2}',line)]
    def line(n,label):
        return next(l for l in p[n].splitlines() if l.startswith(label))
    port = nums(line(53,'2007-2009'))
    by_row = [nums(l)[0] for l in p[54].splitlines() if re.match(r'本公司 \d{1,3},',l)]
    require(len(port)==3 and port==by_row,'Port table vs prose')
    adjustment = nums(compact(54).split('销售给关联方')[1].split('（2）')[0])
    require(len(adjustment)==2 and sum(adjustment)==port[0],'2007 resale')
    buying = nums(line(5,'9,100'))[-2:]
    require(buying==nums(line(25,'为 9,100'))[-2:],'2008/09 operating pairs')
    raw = nums(line(237,'锂辉石'))
    require(len(raw)==8 and '采购入库时间的跨期' in compact(238) and '采购入库时间的跨期' in compact(168)
            and '低品位锂辉石' in compact(151),'Stock and separate sales')
    unit = [D(x.replace(',','')) for x in line(125,'锂辉石').split()[1:] if '%' not in x]
    require(unit==nums(line(267,'锂辉石采购单价'))[:4],'Reported prices')
    amt = nums(compact(23).split('采购金额分别为')[1].split('，占原材料')[0])
    def compatible(q,price,amount):
        # Test the product interval in yuan, without dividing by price.
        e = D('0.005')
        return (q-e)*(price-e)<=(amount+e)*10000 and (q+e)*(price+e)>=(amount-e)*10000
    same = []
    for i,r in enumerate(tab.values()):
        require(raw[6-2*i]==D(r['closing_t']) and raw[7-2*i]==D(r['closing_10k_cny']) and
                unit[3-i]==D(r['book_cny_per_t']) and amt[i]==D(r['purchase_10k_cny']),
                'Stocks, prices and accounting values')
        if i<3:
            flag = compatible(port[i],unit[3-i],amt[i])
            require(D(r['port_t'])==port[i] and str(flag)==r['port_overlap'],'Port reconciliation')
            same.append(flag)
        else:
            require(not r['port_t'] and not r['port_overlap'],'No 2010H1 port series')
        if i in (1,2):
            require(D(r['operating_procurement_t'])==buying[i-1] and
                    compatible(buying[i-1],unit[3-i],amt[i]),'Reported operating tonnes')
        else:
            require(not r['operating_procurement_t'],'Implied value cannot enter observed field')
        if i==0:
            require(D(r['port_less_specified_resale_t'])==adjustment[1] and
                    not compatible(adjustment[1],unit[3],amt[0]),'Adjustment remains incomplete')
        else:
            require(not r['port_less_specified_resale_t'],'No imputed resales')
    require(same==[False,True,False] and port[2]<port[1] and buying[1]>buying[0] and raw[2]<raw[4],
            'Only one operating change is observable')
    return dict(sha256_lf=fingerprints(FILES),pages=len(p),portal_rows=len(port),direct_pairs=len(buying),
                closing_dates=len(tab),operating_vs_ports_opposite=True,port_match_count=sum(same))


def validate(result):
    check_hashes(result,FILES)
    require(result['pages']==11 and result['portal_rows']==3 and result['direct_pairs']==2 and
            result['closing_dates']==4 and result['operating_vs_ports_opposite'] and
            result['port_match_count']==1,'Supplemental audit')
    return result


class TestSupplement(unittest.TestCase):
    def test_registered(self):
        m.validate(read(m.OUT))
        validate(read(CHECK))

    def test_precision(self):
        lim = m.implied(D(10),D(2000))
        self.assertTrue(m.intersects(D(50),lim))
        self.assertFalse(m.intersects(D(51),lim))
        self.assertTrue(m.intersects(D('0.995'),(D(1),D(2))))
        with self.assertRaises(ValueError):
            m.implied(D(10),D(0))

    def test_missing_does_not_count(self):
        v = read(m.OUT)
        v['matched_monthly_plant_receipts'] = 1
        with self.assertRaises(ValueError):
            m.validate(v)


if __name__=='__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--local',type=Path,nargs=2,required=True)
    arg.add_argument('--publish',action='store_true')
    a = arg.parse_args()
    res = validate(local(*a.local))
    if a.publish:
        write_json(CHECK,res)
    elif CHECK.exists():
        require(res==read(CHECK),'Local audit differs')
    print({k:v for k,v in res.items() if k!='sha256_lf'})
