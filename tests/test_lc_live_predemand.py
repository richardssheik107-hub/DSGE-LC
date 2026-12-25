"""#430a. Sign isolation, publication clock and local verification with a second parser."""
import argparse
from calendar import monthrange
from copy import deepcopy
from datetime import date,datetime
from fractions import Fraction
from pathlib import Path
import re
import unittest

from scripts.lc_evidence import live_predemand as src
from scripts.lc_evidence.record import digest,mapped,months,read,require,rows


def fixture():
    return (dict(period='2026-01',target='2026-02',posted='2026-01-31 23:58',same_date=True,
                 grade='body',reported_t='100',actual_half_t='.5',planned_t='103',plan_half_t='1'),
            dict(period='2026-02',posted='2026-02-28 20:00',same_date=True,grade='body'))


class AdvanceDirections(unittest.TestCase):
    def test_mixed_rounding(self):
        self.assertEqual(src.interval('100','.5','101','1')[0],0)
        self.assertEqual(src.interval('100','.5','101.5','1')[0],0)
        self.assertEqual(src.interval('100','.5','98.5','1')[0],0)
        self.assertEqual(src.interval('100','.5','98.49','1')[0],-1)
        self.assertEqual(src.interval('100','.5','101.51','1')[0],1)
        with self.assertRaises(ValueError):
            src.interval('1','1','3','.5')

    def test_no_future_quantity_or_surprise(self):
        a,b = fixture()
        def signal(q):
            return src.select('2026-02',a,q,'2026-02-13')
        old = signal(b)
        self.assertEqual(old[0],1)
        for value in ('0','1','1000000'):
            changed = dict(b,reported_t=value,actual_half_t='5',direction='below')
            self.assertEqual(signal(changed),old)
        a['planned_t'] = '96'
        self.assertEqual(signal(b)[0],-1)

    def test_missing_does_not_become_flat(self):
        a,b = fixture()
        a['planned_t'] = '100'
        self.assertEqual(src.select('2026-02',a,b,'2026-02-13')[0],0)
        for invalid in (None,dict(a,grade='summary'),dict(a,same_date=False),
                        dict(a,posted='2026-02-01 00:00'),dict(a,period='2025-12')):
            self.assertIsNone(src.select('2026-02',invalid,b,'2026-02-13'))
        for invalid in (None,dict(b,grade='summary'),dict(b,posted='2026-02-25 12:55')):
            self.assertIsNone(src.select('2026-02',a,invalid,'2026-02-13'))
        for day in (None,'2026-01-31','2026-03-01'):
            self.assertIsNone(src.select('2026-02',a,b,day))

    def test_printed_rate_independent_of_sign(self):
        a,_ = fixture()
        clause = '预计2026年2月磷酸铁锂产量将升至1.03万吨，环比增长3.00%'
        self.assertEqual(src.crosscheck(clause,a),dict(printed_rate_ok=1,printed_direction_ok=1))
        wrong = src.crosscheck(clause.replace('3.00%','42.00%'),a)
        self.assertEqual(wrong,dict(printed_rate_ok=0,printed_direction_ok=1))

    def test_published_coverage(self):
        p = src.validate(read(src.OUT))
        self.assertEqual(p['eligible'],5)
        self.assertEqual(p['certain'],5)
        self.assertEqual(p['printed_direction_ok'],5)
        self.assertEqual(p['printed_rate_ok'],5)
        self.assertEqual(p['lfp_first'],3)
        self.assertNotIn('directions',p)
        q = deepcopy(p)
        q['future_value_in_direction'] = True
        with self.assertRaises(ValueError):
            src.validate(q)


def local(study):
    from bs4 import BeautifulSoup
    from scripts.lc_evidence import emp_steel_timing_source as timing
    cert = src.validate(read(src.OUT))
    live = study/'实据校核_20261225'
    run = study/'真实校准_20261225'
    source = study/'钢联补充_20261225'
    index = mapped(rows(source/'研究表/抓取索引.csv'),'来源')
    dates,_,_,_ = timing.market(run)
    def article(url):
        inp = source/index[url]['本地相对路径']
        require(digest(inp)==index[url]['SHA256'],'Local origin')
        html = BeautifulSoup(inp.read_text('utf8'),'html.parser')
        body = ''.join(x.get_text(strip=True) for x in html.select('#article-content > p'))
        stamp, = set(re.findall(r'2026-\d{2}-\d{2} \d{2}:\d{2}',html.get_text()))
        return ''.join(body.split()), datetime.fromisoformat(stamp)
    def measured(block):
        value = re.search(r'([0-9]+(?:\.[0-9]+)?)万吨',block)[1]
        scale = 10**len(value.partition('.')[2])
        return Fraction(value)*10000,Fraction(5000,scale)
    for version,name in (('A','B'),('B','C')):
        root = live/('下游预告'+version)
        require(read(root/'audit.json')=={k:v for k,v in cert.items() if k!='replicas'},'Local report')
        ledger = mapped(rows(root/'bridge.csv',cert['local_sha256']['bridge.csv']),'month')
        original = mapped(rows(run/('钢联需求'+name)/'lfp.csv',
                          read(src.src.OUT)['local_sha256']['lfp.csv']),'period')
        salt = mapped(rows(live/('排产'+version)/'issues.csv',
                      read(src.PLAN)['local_sha256']['issues.csv']),'target')
        observed = {}
        for t in months('2026-02','2026-06'):
            m = int(t[5:])
            a,b = original[f'2026-{m-1:02}'],original[t]
            before,stamp = article(a['source'])
            after,reported = article(b['source'])
            day = date.fromisoformat([x for x in dates if x[:7]==t][9])
            r = ledger[t]
            require(stamp.date()==date(2026,m-1,monthrange(2026,m-1)[1]) and
                    stamp.date()<date(2026,m,1)<=day<reported.date() and
                    reported.date()==date(2026,m,monthrange(2026,m)[1]),'Independent trade and survey dates')
            require(day.isoformat()==r['day'] and r['salt']==salt[t]['forecast'] and
                    datetime.fromisoformat(r['posted'])==stamp and datetime.fromisoformat(r['later_posted'])==reported
                    and r['source']==a['source'] and r['later_source']==b['source'],'Separate release clocks')
            text,plan = before.split('预计',1)
            require(f'2026年{m-1}月' in text and f'2026年{m}月' in plan and
                    f'2026年{m}月' in after and measured(after)[0]>0,'Full article pair')
            x,u = measured(text)
            y,v = measured(plan)
            require((x,u,y,v)==tuple(Fraction(r[k]) for k in ('prior_t','prior_half_t','plan_t','plan_half_t')),
                    'Printed digits and units')
            direction = (1 if y>x else -1) if abs(x-y)>u+v else 0
            require(direction==int(r['direction']) and bool(int(r['lfp_first']))==
                    (stamp<datetime.fromisoformat(salt[t]['forecast'])),'Independent interval and release timing')
            for key,num in [('lower_ratio',(y-v)/(x+u)),('upper_ratio',(y+v)/(x-u))]:
                require(abs(Fraction(r[key])-num)<Fraction(1,10**23),'Ratio endpoint')
            observed[t] = direction
        require(observed==src.inputs(study,version),'Portable interface')
        print(version,'independent HTML and trade calendar verified',len(observed))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    local(cli.parse_args().study)
