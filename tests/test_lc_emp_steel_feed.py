"""Portable checks and an optional second extraction of the physical-ore package."""
import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal as D
from fractions import Fraction as F
from pathlib import Path
import re
import unittest

from scripts.lc_evidence import emp_steel_feed as m
from scripts.lc_evidence.record import (VERIFY, check_hashes, digest, fingerprints, mapped, read,
                                        require, rows, write_json)

FILES = [Path(__file__).resolve(),m.OUT,*m.FILES]
CERT = VERIFY/'lc_evidence_emp_steel_feed_audit_20261225.json'


def raw(r,text):
    k = r['series']
    if k=='processor':
        if r['average']:
            vals = [('平均锂矿库存为','average')]
        elif r['part']:
            vals = [('锂矿库存为：','total'),('在厂库存','part'),('）库存为','transit')]
        else:
            vals = [('锂矿库存为','total')]
    elif k=='ship':
        vals = [('发运至中国总量','total')]
    elif k=='port':
        vals = [('镇江港库存','part')]
        if r['total']:
            vals.append(('库存为','total'))
        else:
            require(re.search(r'库存为\d+,\d+万吨',text),'Port typo preserved')
    else:
        vals = [('现货库存','total'),('可售库存','part')]
    for label,col in vals:
        tail = text.split(label,1)[1].lstrip('为')
        number = tail.split('万吨',1)[0]
        require(number==r[col],'Original value and display precision')
    if r['count']:
        require(r['count']+'家' in text,'Sample size')
    return len(vals)


def bounds(v):
    # Exact fractions at the scale of the displayed string.
    unit = F(1,2*10**len(v.partition('.')[2]))
    return max(F(0),F(v)-unit),F(v)+unit


def sign(lo,hi):
    return 1 if lo>0 else -1 if hi<0 else 0


def independently(u,v):
    k = u['series']
    if u['count']!=v['count'] or not u['total'] or not v['total']:
        return None
    if k=='processor':
        if (not u['part'])!=(not v['part']) or u['begin']=='2026-01':
            return None
        if int(v['begin'][-2:])-int(u['begin'][-2:])!=1:
            return None
    else:
        beg,cur = (date.fromisoformat(z['begin']) for z in (u,v))
        if cur-beg!=timedelta(weeks=1):
            return None
        if k=='ship' and any(date.fromisoformat(z['end'])-date.fromisoformat(z['begin'])!=timedelta(days=6)
                             for z in (u,v)):
            return None
    a,b = bounds(u['total'])
    c,d = bounds(v['total'])
    out = [sign(c-b,d-a)]
    if u['part'] and v['part']:
        e,f = bounds(u['part'])
        g,h = bounds(v['part'])
        out.append(sign(g-f,h-e))
        if k=='trader':
            # Compare cross-products of exact bounds without dividing by total.
            out.append(sign(g*a-f*d,h*b-e*c))
    return out


def local(study,out):
    from bs4 import BeautifulSoup
    report = m.validate(read(m.OUT))
    require(report==read(out/'audit.json'),'Signed output')
    tables = {k:rows(out/k,h) for k,h in report['local_sha256'].items()}
    obs = tables['offline.csv']
    grouped = defaultdict(list)
    folder = study/'钢联补充_20261225'
    idx = mapped(rows(folder/'研究表/抓取索引.csv'),'来源')
    checked = 0
    for r in obs:
        rec = idx[r['source']]
        page = folder/rec['本地相对路径']
        require(digest(page)==r['source_sha256']==rec['SHA256'],'Archived HTML integrity')
        doc = BeautifulSoup(page.read_text('utf8'),'html.parser')
        body = ''.join(''.join(p.stripped_strings) for p in doc.select('#article-content > p'))
        summary = doc.find('meta',attrs={'name':'description'})['content']
        require(bool(body)==(r['grade'] in ('body','issue')) and
                r['issued'] in doc.get_text(' ',strip=True),'Evidence and date')
        checked += raw(r,''.join((body or summary).split()))
        grouped[r['series']].append(r)
        if r['series']=='trader' and r['begin']=='2026-12-17':
            ref = m.reg()['second_round_check']
            extra = folder/'第二轮核验'/ref['file']
            require(digest(extra)==ref['sha256'],'Secondary file')
            html = BeautifulSoup(extra.read_text('utf8'),'html.parser')
            require(html.select_one('span.summary-text').get_text(strip=True)==summary and not body,
                    'Duplicate summary')
    signed = {(r['series'],r['right']):r for r in tables['pairs.csv']}
    actual = Counter()
    eligible = Counter()
    by = {}
    for key,items in grouped.items():
        for u,v in zip(items,items[1:]):
            status = signed[key,v['begin']]
            result = independently(u,v)
            require((result is None)==(status['status']!='aligned'),'Pair scope')
            if result is not None:
                actual[key] += 1
                check = [int(status[c]) for c in ('total_sign','part_sign','share_sign') if status[c]]
                require(check==result,'Bounded movement')
                if u['grade']==v['grade']=='body':
                    eligible[key] += 1
                    by[key,v['begin']] = result
    pairs = [(v,by['trader',day]) for (k,day),v in by.items() if k=='port' and ('trader',day) in by]
    return dict(sha256_lf=fingerprints(FILES),first_round=len(obs),reparsed_levels=checked,
                duplicate_summaries=1,body_only=dict(eligible),all_aligned=dict(actual),
                body_matched=len(pairs),opposite=sum(x[0]*y[0]<0 for x,y in pairs))


def validate(v):
    check_hashes(v,FILES)
    require(v['first_round']==87 and v['reparsed_levels']==148 and v['duplicate_summaries']==1 and
            v['body_only']==dict(processor=3,port=11,trader=12,ship=6) and
            v['all_aligned']==dict(processor=6,port=22,trader=23,ship=16) and
            v['body_matched']==10 and v['opposite']==4,'Secondary audit')
    return v


class OreSurvey(unittest.TestCase):
    def test_public(self):
        m.validate(read(m.OUT))
        validate(read(CERT))

    def test_precision(self):
        self.assertEqual(m.trend(m.interval(D('1.0')),m.interval(D('1.1'))),0)
        self.assertEqual(m.trend(m.interval(D('1.00')),m.interval(D('1.10'))),1)
        self.assertTrue(m.compatible(D('1.0'),D('1.2'),D('0.1')))
        self.assertFalse(m.compatible(D('1.00'),D('1.20'),D('0.10')))
        self.assertIsNone(m.sign('，环比增加减少1万吨'))

    def test_saleability(self):
        self.assertEqual(m.trend(m.share(D('5.00'),D('10.00')),m.share(D('7.00'),D('20.00'))),-1)
        with self.assertRaises(ValueError):
            m.share(D('6.0'),D('2.0'))

    def test_nonweekly(self):
        a = dict(series='ship',count='',period_days=8,total=D(1),begin='2026-07-02',end='2026-07-09')
        b = dict(a,begin='2026-07-10',period_days=7)
        self.assertEqual(m.matched(a,b),'nonweek')
        self.assertEqual(m.matched(dict(a,period_days=7,end='2026-07-08'),b),'gap')

    def test_change_of_sample(self):
        a = dict(series='trader',count='2',total=D('1.0'))
        self.assertEqual(m.matched(a,dict(a,count='3')),'membership')
        self.assertEqual(m.matched(a,dict(a,total=None)),'no_balance')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--local',type=Path,nargs=2,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    val = validate(local(*a.local))
    if a.publish:
        write_json(CERT,val)
    elif CERT.exists():
        require(val==read(CERT),'Reproduction differs')
    print({k:v for k,v in val.items() if k!='sha256_lf'})
