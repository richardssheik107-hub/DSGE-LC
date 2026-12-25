"""351. Portable boundary checks and an independent local review of article texts."""
import argparse
import calendar
from datetime import date, datetime
from decimal import Decimal as D
from pathlib import Path
import re
import unittest

from scripts.lc_evidence import emp_steel_demand as m
from scripts.lc_evidence.record import (VERIFY, check_hashes, digest, fingerprints, mapped,
                                        read, require, rows, write_json)

CERT = VERIFY/'lc_evidence_emp_steel_demand_audit_20261225.json'
FILES = [Path(__file__).resolve(),m.OUT,*m.FILES]


def local(study,out):
    from bs4 import BeautifulSoup
    v = m.validate(read(m.OUT))
    require(v==read(out/'audit.json'),'Main run')
    folder = study/'钢联补充_20261225'
    idx = mapped(rows(folder/'研究表/抓取索引.csv'),'来源')
    tables = {k:rows(out/k,h) for k,h in v['local_sha256'].items()}

    def article(url):
        header = idx[url]
        f = folder/header['本地相对路径']
        require(digest(f)==header['SHA256'],'Article integrity')
        doc = BeautifulSoup(f.read_text('utf8'),'html.parser')
        txt = ''.join(''.join(p.stripped_strings) for p in doc.select('#article-content > p'))
        return doc,''.join(txt.split()),doc.find('meta',attrs={'name':'description'})['content']

    by = {}
    periods = []
    count = 0
    direct = 0
    extras = read(m.REG)
    issued_before = 0
    paired = []
    for name in ('lfp.csv','use.csv','stocks.csv'):
        for rec in tables[name]:
            doc,body,desc = article(rec['source'])
            content = body or desc
            require(bool(body)==(rec['grade']=='body') and rec['posted'] in doc.get_text(' ',strip=True),
                    'Source grade')
            direct += int(bool(body))
            day = datetime.fromisoformat(rec['posted'])
            t = rec['period']
            if name=='lfp.csv':
                q = re.findall(r'([\d.]+)万吨',content)
                require(len(q)>=2 and D(q[0])*10000==D(rec['reported_t']) and
                        D(q[1])*10000==D(rec['planned_t']),'LFP levels')
                require(day.strftime('%Y-%m')==t and day.day==calendar.monthrange(day.year,day.month)[1]
                        and day.date()<date.fromisoformat(rec['target']+'-01'),'Target month')
                if t in by:
                    old = by[t]
                    half = sum(D(5000)/D(10)**len(z.partition('.')[2]) for z in (old[0],q[0]))
                    gap = (D(q[0])-D(old[0]))*10000
                    if body and old[1]:
                        paired.append(1 if gap>half else -1 if gap < -half else 0)
                by[rec['target']] = (q[1],bool(body))
                if t=='2026-11':
                    mirror = folder/'第二轮核验'/extras['round_two']['file']
                    html = BeautifulSoup(mirror.read_text('utf8'),'html.parser')
                    require(not body and html.select_one('.summary-text').get_text(strip=True)==desc,
                            'Summary republication')
                count += 2
            elif name=='use.csv':
                amount, = re.findall(r'([\d,]+)吨',content)
                require(D(amount.replace(',',''))==D(rec['use_t']),'Use')
                if body and day.strftime('%y%m%d')==rec['source'].split('/')[-2][:6] and day.strftime('%Y-%m')>t:
                    periods.append(t)
                count += 1
            else:
                fields = [int(rec[k]) for k in ('total','refiner','trader','downstream')]
                numbers = [int(n.replace(',','')) for n in re.findall(r'([\d,]+)吨',content)]
                cursor = 0
                for val in fields:
                    cursor = numbers.index(val,cursor)+1
                require(fields[0]==sum(fields[1:]) and t.replace('-','') in doc.title.get_text(),
                        'Stock coverage and identity')
                if t=='2026-12-23':
                    d,b,s = article(extras['duplicate']['url'])
                    require(d.title.get_text()==doc.title.get_text() and not b and '代持' in body
                            and s==desc,'Duplicate, not a ninth week')
                count += 4
    for z in tables['plans.csv']:
        if z['both_body']=='True':
            issued_before += datetime.fromisoformat(z['lfp_time'])<datetime.fromisoformat(z['salt_plan_time'])
    return dict(sha256_lf=fingerprints(FILES),first_pages=30,secondary=1,level_checks=count,
                direct=direct,use_periods=periods,body_measured_high=paired.count(1),
                body_measured_low=paired.count(-1),before_salt_plan=issued_before)


def validate(v):
    check_hashes(v,FILES)
    require(v['first_pages']==30 and v['secondary']==1 and v['level_checks']==64 and v['direct']==17
            and v['use_periods']==['2025-12','2026-01','2026-02'] and v['body_measured_high']==4
            and v['body_measured_low']==3 and v['before_salt_plan']==5,'Independent demand extraction')
    return v


class Demand(unittest.TestCase):
    def test_signed(self):
        m.validate(read(m.OUT))
        validate(read(CERT))

    def test_half_displayed_unit(self):
        self.assertEqual(m.qty('1.03'),(D(10300),D(50)))
        self.assertEqual(m.qty('1.030'),(D(10300),D(5)))
        self.assertEqual(m.difference(99,100,1),'unclear')
        self.assertEqual(m.difference(98,100,1),'below')

    def test_next_month(self):
        self.assertEqual(m.next_month('2025-12'),date(2026,1,1))
        self.assertEqual(m.next_month('2024-02'),date(2024,3,1))

    def test_quantity_wording(self):
        self.assertEqual(m.article_quantity('锂盐厂库存增加12吨至99吨','锂盐厂'),99)
        self.assertEqual(m.article_quantity('贸易商（含代持）库存88吨','贸易商(?:（含代持）)?'),88)

    def test_no_false_week(self):
        d = read(m.OUT)
        d['weekly']['direct_pairs'] = 1
        with self.assertRaises(ValueError):
            m.validate(d)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--local',type=Path,nargs=2,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = validate(local(*a.local))
    if a.publish:
        write_json(CERT,v)
    elif CERT.exists():
        require(v==read(CERT),'Independent results changed')
    print({k:z for k,z in v.items() if k!='sha256_lf'})
