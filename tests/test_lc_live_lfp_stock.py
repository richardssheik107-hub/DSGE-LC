"""#444. Portable clock tests and a separate local HTML/calendar/permutation replay."""
import argparse
from calendar import monthrange
from collections import Counter
from copy import deepcopy
from datetime import date,datetime,timedelta
from fractions import Fraction
from itertools import permutations
from pathlib import Path
import re
import unittest

from scripts.lc_evidence import live_lfp_stock as s
from scripts.lc_evidence.record import digest,mapped,months,read,require,rows


class StockClock(unittest.TestCase):
    def test_rounding_and_calendar(self):
        self.assertEqual(s.indicators('2026-02','100','.5','98','.5'),dict(monthly=-1,per_day=1))
        self.assertEqual(s.indicators('2026-02','100','.5','99','.5')['monthly'],0)
        self.assertEqual(s.indicators('2024-03','29','.1','31','.1')['per_day'],0)
        with self.assertRaises(ValueError):
            s.indicators('2026-03',1,1,2,1)

    def test_both_publication_clocks(self):
        d = {'2025-12':dict(tonnes=90,posted='2026-01-07 18:23'),
             '2026-01':dict(tonnes=100,posted='2026-03-04 15:34'),
             '2026-02':dict(tonnes=99,posted='2026-03-04 15:58')}
        self.assertIsNone(s.visible(d,'2026-03-04 23:59'))
        self.assertEqual(s.visible(d,'2026-03-05')['direction'],0)
        d['2026-01']['posted']='2026-03-07'
        self.assertIsNone(s.visible(d,'2026-03-06'))

    def test_never_bridge_an_unprinted_month(self):
        d = {'2026-08':dict(tonnes=50,posted='2026-09-08'),
             '2026-09':dict(tonnes=None,posted='2026-10-08'),
             '2026-10':dict(tonnes=60,posted='2026-11-08')}
        self.assertIsNone(s.change(d,'2026-09'))
        self.assertIsNone(s.change(d,'2026-10'))
        self.assertIsNone(s.visible(d,'2026-12-31'))

    def test_imbalance_and_duplication(self):
        obs = [dict(monthly=1,inventory=sign,end=m) for sign,m in
               ((1,'a'),(1,'a'),(-1,'b'),(0,'c'),(None,'d'))]
        r = s.counts(obs,'monthly')
        self.assertEqual((r['same'],r['expected'],r['balance'],r['distinct']),(2,2.,0,3))
        self.assertEqual((r['n'],r['missing'],r['unclear']),(3,1,1))
        self.assertFalse(r['signal_varies'])
        self.assertTrue(r['stock_varies'])
        obs[2]['monthly']=-1
        self.assertEqual(s.counts(obs,'monthly')['balance'],1)
        self.assertEqual(s.counts(obs[3:],'monthly')['balance'],None)

    def test_public_record(self):
        original = s.validate(read(s.OUT))
        self.assertEqual(original['window'],['2026-02','2026-07'])
        self.assertEqual(sum(r['n'] for r in original['results']),24)
        for path in ['coverage','direction','hash']:
            bad = deepcopy(original)
            if path=='coverage':
                bad['coverage']['strict_prior']=1
            elif path=='direction':
                bad['results'][0]['same']+=1
            else:
                bad['sha256_lf'].popitem()
            with self.assertRaises(ValueError):
                s.validate(bad)

    def test_public_single_window_allowlist(self):
        original = s.validate(read(s.OUT))
        self.assertTrue(original['per_day_constant'])
        self.assertEqual(original['signal'],'monthly')
        self.assertEqual([r['clock'] for r in original['results']],['visible','prior','current','next'])
        for r in original['results']:
            self.assertEqual(set(r),{'clock','n','same','opposite','expected'})
        for kind in ('superset','overlap','daily','omission','daily_count','metadata'):
            bad = deepcopy(original)
            if kind=='superset':
                bad['results'].append(dict(bad['results'][0],n=7))
            elif kind=='overlap':
                bad['window'][-1]='2026-08'
            elif kind=='daily':
                bad['signal']='per_day'
            elif kind=='omission':
                bad['results'][0]['drop']={}
            elif kind=='daily_count':
                bad['daily']=[]
            else:
                bad['coverage']['same']=1
            with self.assertRaises(ValueError):
                s.validate(bad)


def independent_plans(study,ledger):
    """Second parser using exact fractions; no future survey quantity in either direction."""
    from bs4 import BeautifulSoup
    base = study/'钢联补充_20261225'
    receipt = mapped(rows(base/'研究表/抓取索引.csv'),'来源')
    data = mapped(rows(base/'研究表/磷酸铁锂产量与计划.csv'),'统计月')
    def amount(block):
        text = re.search(r'(\d+(?:\.\d+)?)万吨',block)[1]
        return Fraction(text)*10000,Fraction(5000,10**len(text.partition('.')[2]))
    releases = {}
    for j in range(1,9):
        name = f'2026-{j:02}'
        row = data[name]
        url = row['来源']
        file = base/receipt[url]['本地相对路径']
        h = digest(file)
        page = BeautifulSoup(file.read_text('utf8'),'html.parser')
        stamp, = set(re.findall(r'2026-\d\d-\d\d \d\d:\d\d',page.get_text()))
        day = datetime.fromisoformat(stamp).date()
        require(day==date(2026,j,monthrange(2026,j)[1]) and
                day.strftime('%y%m%d')==url.split('/')[-2][:6] and row['发布时点']==stamp and
                receipt[url]['SHA256']==h,'Plan timestamp or digest')
        text = ''.join(''.join(p.get_text().split()) for p in page.select('#article-content > p'))
        prev,nxt = text.split('预计',1)
        require(f'2026年{j}月' in prev and f'{j+1}月' in nxt,'Plan month')
        releases[j] = (stamp,url,h,amount(prev),amount(nxt))
    result = {}
    for j in range(2,9):
        t = f'2026-{j:02}'
        row = ledger[t]
        a,b = releases[j-1],releases[j]
        require(a[:3]==tuple(row[k] for k in ('posted','source','sha256')) and
                b[:3]==tuple(row[k] for k in ('later','later_source','later_sha256')),'Vintages')
        require((*a[3],*a[4])==tuple(Fraction(row[k]) for k in
                ('prior_t','prior_half','planned_t','plan_half')),'Displayed digits')
        def interval(x,divisor):
            return (x[0]-x[1])/divisor,(x[0]+x[1])/divisor
        def compare(d0,d1):
            left,right=interval(a[3],d0),interval(a[4],d1)
            return 1 if right[0]>left[1] else -1 if right[1]<left[0] else 0
        out = dict(monthly=compare(1,1),per_day=compare(monthrange(2026,j-1)[1],monthrange(2026,j)[1]))
        require(all(int(row[k])==x for k,x in out.items()),'Reconstructed LFP signs')
        result[t]=dict(**out,notice=a[0])
    return result


def independent_stocks(study,ledger):
    from lxml import html
    main = study/'改期与市场_20261225'
    extra = study/'真实校准_20261225/后段核对来源A'
    volumes = {}
    for period in months('2025-11','2026-09'):
        f = period.replace('-','.')+'.html'
        r = ledger[period]
        files = []
        if period<='2026-02':
            files.append(main/'调查扩展A/原件'/f)
        if '2026-02'<=period<='2026-06':
            files.append(main/'调查延续A/原件'/f)
        if period>='2026-06':
            files.append(extra/('steel'+period[-2:]+'.html'))
        yy,mm = map(int,period.split('-'))
        for j,path in enumerate(files):
            require(digest(path)==r['other_hash' if j else 'sha256'],'Survey archive digest')
            doc = html.fromstring(path.read_text('utf8'))
            dt, = set(re.findall(r'202[56]-\d\d-\d\d \d\d:\d\d',doc.text_content()))
            require(r['posted']==dt and dt[:7]>period and
                    r['source'].split('/')[-2][:6]==datetime.fromisoformat(dt).strftime('%y%m%d') and
                    period.replace('-','.') in doc.findtext('.//title'),'Inventory timestamp')
            body = doc.xpath('//*[@id="article-content"]/p')
            if not body:
                require(period=='2026-09' and not r['tonnes'],'Unobserved September')
                volumes[period]=(dt,None)
                continue
            text = ''.join(''.join(p.text_content().split()) for p in body)
            hit, = re.findall(r'(\d{4})年(\d+)月，中国冶炼厂家碳酸锂月度库存量为(\d+)吨',text)
            require(tuple(map(int,hit))==(yy,mm,int(r['tonnes'])),'Stock units or month')
            volumes[period]=(dt,int(hit[-1]))
    return volumes


def check_calendar(signals,stocks,table):
    result=[]
    periods = list(stocks)
    levels = {}
    for a,b in zip(periods,periods[1:]):
        (d0,x),(d1,y) = stocks[a],stocks[b]
        if x is None or y is None:
            continue
        require((date.fromisoformat(b+'-01')-timedelta(days=1)).isoformat()[:7]==a,'Adjacent months')
        levels[b]=(max(d0,d1),1 if y>x+1 else -1 if x>y+1 else 0)
    for t,d in signals.items():
        seen = max(m for m,(dt,_) in levels.items() if dt[:10]<d['notice'][:10])
        i = periods.index(t)
        for clock,end in [('visible',seen),('prior',periods[i-1]),('current',t),('next',periods[i+1])]:
            row = table.pop((t,clock))
            posted,y = levels.get(end,('',None))
            require((end,periods[periods.index(end)-1],posted,d['notice'])==
                    tuple(row[k] for k in ('end','begin','known','notice')) and
                    ('' if y is None else str(y))==row['inventory'] and
                    all(int(row[k])==d[k] for k in ('monthly','per_day')),'Stock clock, sign or release')
            result.append(dict(target=t,clock=clock,inventory=y,end=end,**d))
    require(not table,'All clocks accounted for')
    return result


def permute(x,kind):
    keep = [(r[kind],r['inventory']) for r in x if r['inventory'] and r[kind]]
    a,b = zip(*keep)
    n=len(keep)
    same = sum(t==u for t,u in keep)
    # Exact independent enumeration at n<=7. This expectation is descriptive only.
    counts = [sum(v==u for v,u in zip(a,order)) for order in permutations(b)]
    avg = Fraction(sum(counts),len(counts))
    missing = sum(z['inventory'] is None for z in x)
    return dict(total=len(x),distinct=len({z['end'] for z in x if z['inventory'] is not None}),
                missing=missing,unclear=len(x)-n-missing,n=n,same=same,opposite=n-same,
                signal_varies=len(set(a))>1,stock_varies=len(set(b))>1,
                expected=round(float(avg),8),balance=int(same>avg)-int(same<avg))


def local(study,a=None,b=None):
    cert = s.validate(read(s.OUT))
    root = study/'实据校核_20261225'
    left,right = a or root/'磷酸铁锂厂库公开A',b or root/'磷酸铁锂厂库公开B'
    require(left.resolve()!=right.resolve() and digest(left/'audit.json')==digest(right/'audit.json')
            and read(right/'publication.json')==cert,'Paired publications')
    for v,folder in [('A',left),('B',right)]:
        private = dict(**read(folder/'audit.json'),replicas=['A','B'])
        require(s.release(private)==cert,'Local audit')
        tables = {f:rows(folder/f,h) for f,h in cert['local_sha256'].items()}
        signs = independent_plans(study,mapped(tables['plans.csv'],'target'))
        stock = independent_stocks(study,mapped(tables['refiner.csv'],'month'))
        dates = check_calendar(signs,stock,{(r['target'],r['clock']):r for r in tables['clocks.csv']})
        remaining = {(z['group'],z['clock'],z['signal'],z['excluded']):z for z in tables['omissions.csv']}
        require(len(remaining)==len(tables['omissions.csv'])==104 and
                len(tables['clocks.csv'])==28,'No duplicate dates')
        published = []
        for row in private['results']:
            g,k,h = (row[a] for a in ('group','clock','signal'))
            sub = [z for z in dates if z['clock']==k and (g=='all' or z['target']<'2026-08')]
            result = permute(sub,h)
            require(all(row[key]==v0 for key,v0 in result.items()),'Permutation expectation')
            if g=='common' and h=='monthly':
                published.append(dict(clock=k,**{z:result[z] for z in ('n','same','opposite','expected')}))
            signs0 = Counter()
            for obs in sub:
                expected = permute([x for x in sub if x!=obs],h)
                removed = remaining.pop((g,k,h,obs['target']))
                require(all(removed[key]==str(v0) for key,v0 in expected.items()),'Single month removal')
                signs0[expected['balance']]+=1
            require([signs0[i] for i in (-1,0,1,None)]==[row['drop'][k0] for k0 in
                    ('lower','tie','higher','undefined')],'Removal balance')
        require(not remaining and published==cert['results'],'All removal and release checks')
        print(v,'Verified original articles, all 28 dates, 16 comparisons and 104 deletions')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--a',type=Path)
    p.add_argument('--b',type=Path)
    args = p.parse_args()
    local(args.study,args.a,args.b)
