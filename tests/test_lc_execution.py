"""Section 259: independent dated releases, physical ratios, deletion supports and controls."""
from copy import deepcopy
from datetime import date, timedelta
from fractions import Fraction as Fr
from itertools import combinations, product
from math import fsum, log, log1p, sqrt
from pathlib import Path
import re
import sys
import unittest

from scripts.lc_evidence import execution as ex
from scripts.lc_evidence.record import ROOT, close, digest, mapped, read, require, rows
from tests import test_lc_quote_split as quote

EARLY = quote.period('2024-07','2025-08')
PRIMARY = quote.period('2025-09','2026-06')
WINDOWS = {'early':EARLY,'primary':PRIMARY,'2025-09':PRIMARY[:6],'2026-03':PRIMARY[6:]}


def changed(t,d=-1):
    return quote.shift(t,d)


def same(a,b,eps=5.e-11):
    close(float(a),float(b),eps)


def compare(actual,want):
    require(set(actual)==set(want),'Complete score vector')
    for k,v in want.items():
        same(actual[k],v)


def moments(items,controls=()):
    """Residualize with orthogonal centered directions, independent of the fitted matrix."""
    def dot(a,b):
        return fsum(x*y for x,y in zip(a,b,strict=True))
    directions = []
    def residual(key):
        v = [float(z[key]) for z in items]
        mu = fsum(v)/len(v)
        v = [p-mu for p in v]
        for a in directions:
            coeff = dot(a,v)/dot(a,a)
            v = [u-coeff*b for u,b in zip(v,a,strict=True)]
        return v
    for k in controls:
        directions.append(residual(k))
    x,y,f = map(residual,('x','y','f'))
    e = [a-b for a,b in zip(y,f,strict=True)]
    scale = sqrt(dot(x,x)*dot(y,y))
    return dict(n=len(x),plan=dot(x,f)/scale,miss=dot(x,e)/scale,total=dot(x,y)/scale,
                corr=dot(x,e)/sqrt(dot(x,x)*dot(e,e)))


def deletions(tags,source):
    use = {t:({t,changed(t),changed(changed(t))} if source else {t}) for t in tags}
    for drop in sorted(set().union(*use.values())):
        yield drop,[t for t in tags if drop not in use[t]]


def pair_limits(items):
    # Direct endpoint enumeration, including all 16 joint corners of each pair.
    low,high = [],[]
    for a,b in combinations(items,2):
        p = [(a['x'+i]-b['x'+j])*(a['e'+k]-b['e'+l])
             for i,j,k,l in product(('lo','hi'),repeat=4)]
        low.append(min(p))
        high.append(max(p))
    return [sum(s)/len(items)**2 for s in (low,high)]


def inspect(items,report,early=False):
    tab = mapped(items,'month')
    compare(report['raw'],moments(items))
    for dst,field in [('prior','stock_earlier'),('tie','tied'),('premonth','plan_premonth')]:
        require(report[dst]==sum(x[field] for x in items),'Dated count '+dst)
    if len(items)<8:
        require(set(report)=={'raw','prior','tie','premonth'},'No residualizing short windows')
        return
    for k,b in zip(report['covariance'],pair_limits(items),strict=True):
        same(k,b,2.e-14)
    for key,controls in [('days',['days']),('close',['close_basis','price']),
                         ('settlement',['settlement_basis','price'])]:
        compare(report['controls'][key],moments(items,controls))
    for width,name in [('1','pair'),('3','raw_month')]:
        scores = {}
        for month,tags in deletions(list(tab),width=='3'):
            scores[month] = (moments([tab[t] for t in tags])['miss'],len(tags))
        n,lo,hi = report['omit'][width]
        require(n==len(scores),'All deletion supports')
        for op,label,edge in [(min,'low',lo),(max,'high',hi)]:
            k = op(scores,key=scores.get)
            same(scores[k][0],edge)
            if early:
                prior = read(ex.pe.OUT)['results']['steel'][name][label]
                require(k==prior['start'] and scores[k][1]==prior['n'],'229 deletion calendar')
                same(edge,prior['value'])


def portable(info):
    ex.validate(info)
    old = read(ex.pe.OUT)
    require(EARLY==old['plan']['steel']==ex.EARLY and PRIMARY==ex.NEW and
            set(info['local_sha256'])=={'history.csv'} and
            re.fullmatch('[0-9a-f]{64}',info['local_sha256']['history.csv']),'Support')
    for k,tags in WINDOWS.items():
        r = info['panels'][k]
        require(r['raw']['n']==len(tags) and abs(r['raw']['corr'])<=1 and
                r['premonth']==len(set(tags)&{'2026-01','2026-02','2026-04'}) and r['tie']==0,
                'Publication count')
        if len(tags)<8:
            require(set(r)=={'raw','prior','tie','premonth'},'Small splits')
            continue
        require(set(r['controls'])=={'days','close','settlement'} and
                r['covariance'][0]<=r['covariance'][1],'All controls and covariance interval')
        for z in r['controls'].values():
            require(z['n']==len(tags) and abs(z['corr'])<=1,'Conditional panels')
            same(z['plan']+z['miss'],z['total'])
        for width,(n,lo,hi) in r['omit'].items():
            require(n==len(list(deletions(tags,width=='3'))) and lo<=hi,'All sensitivity tests')
        if k=='early':
            prev = old['results']['steel']
            same(r['raw']['miss'],prev['lag'])
            same(r['raw']['corr'],prev['raw_corr'])
            require(r['prior']==len(tags)-len(old['clock']['steel_late']),'Old stock timing')
            for width,name in [('1','pair'),('3','raw_month')]:
                n,lo,hi = r['omit'][width]
                require(n==prev[name]['total'],'229 cut counts')
                same(lo,prev[name]['low']['value'])
                same(hi,prev[name]['high']['value'])
        else:
            require(r['prior']==0,'Primary stock timing')


class ExecutionTests(unittest.TestCase):
    def test_record(self):
        portable(read(ex.OUT))

    def test_mutations(self):
        info = read(ex.OUT)
        for op in ('clock','history','decomposition','bounds','counts'):
            v = deepcopy(info)
            p = v['panels']['primary']
            if op=='clock':
                p['prior'] += 1
            if op=='history':
                v['panels']['early']['raw']['corr'] += .1
            if op=='decomposition':
                p['controls']['settlement']['plan'] += .1
            if op=='bounds':
                p['covariance'].reverse()
            if op=='counts':
                p['omit']['3'][0] -= 1
            with self.subTest(op=op),self.assertRaises(ValueError):
                portable(v)

    def test_source_support(self):
        cuts = dict(deletions(PRIMARY,True))
        self.assertEqual(cuts['2025-07'],PRIMARY[1:])
        self.assertEqual(cuts['2025-12'],PRIMARY[:3]+PRIMARY[6:])
        self.assertEqual(cuts['2026-06'],PRIMARY[:-1])

    def test_triangle(self):
        series = []
        for j,t in enumerate(PRIMARY):
            x,y,f = ((j+3)**2-17)/150,((j*7)%11-4)/14,(j%4-2)/10
            e = y-f
            series.append(dict(month=t,x=x,f=f,y=y,miss=e,xlo=x-.005,xhi=x+.005,
                               elo=e-.013,ehi=e+.013,stock_earlier=j%2==0,tied=False,
                               plan_premonth=j<4,price=j/10,close_basis=(j%5)/3,
                               settlement_basis=j%3,days=(j*3)%5-1))
        inspect(series,ex.profile(series))
        for row in series:
            row['price'] = row['days']
        self.assertIsNone(ex.score(series,('price','days')))



def article(path,sha,stamp):
    from lxml import html
    require(digest(path)==sha,'Archive '+path.name)
    tree = html.fromstring(path.read_bytes())
    require(stamp in ' '.join(tree.text_content().split()),'Timestamp '+path.name)
    return tree


def production(base,night):
    old = base/'生产决策_20261220/Mysteel'
    recent = night/'排产延续A'
    ref = read(ex.fe.OLD)['private_sha256']
    dated = read(ex.fe.OUT)
    legacy = mapped(rows(old/'monthly.csv',ref['monthly.csv']),'month')
    archive = mapped(rows(old/'archive.csv',ref['archive.csv']),'code')
    add = mapped(rows(recent/'核验/monthly.csv',dated['local_sha256']['monthly.csv']),'month')
    reg = read(ex.fe.REG)['articles']
    require(sorted(set(legacy)&set(add))==['2025-08','2025-09'],'Only two shared targets')
    for t in set(legacy)&set(add):
        for k in ('actual_t','planned_t','prior_t','actual_half_t','plan_half_t'):
            require(Fr(legacy[t][k])==Fr(add[t][k]),'Old and extended quantities')
    require(legacy['2025-08']['reported']==legacy['2025-09']['plan_reported']>
            add['2025-08']['reported']==add['2025-09']['plan_reported'],'Bridge clock')
    result = {}
    for t in quote.period('2024-06','2026-06'):
        if t<'2025-08':
            chosen = legacy[t]['actual_code']
            meta = archive[chosen]
            path = old/meta['source_local']
        else:
            choices = [(v['reported'],k) for k,v in reg.items() if v['month']==t]
            chosen = min(choices)[1]
            meta = reg[chosen]
            path = (old/'原件' if meta['archive']=='cross_outlook' else recent)/meta['file']
        tree = article(path,meta['sha256'],meta['reported'])
        text = ''.join(''.join(p.text_content() for p in tree.xpath(
            '//*[@id="article-content" or @id="text"]//p')).split())
        def scan(m,what):
            y,num = map(int,m.split('-'))
            label = ('' if t=='2024-10' and m!=t else str(y)+'年')+str(num)+'月'
            pattern = (label+r'(?:产量：|排产：)?(?:(?:国内|中国)碳酸锂)?'+what+
                       r'(?:（\d+厂家，\d+基地）)?为(\d+(?:\.\d+)?)万吨')
            amount, = re.findall(pattern,text)
            return Fr(amount)*10000,Fr(5000,10**len(amount.partition('.')[2]))
        quantity = scan(t,r'(?:调研)?产量')
        plan = scan(changed(t,1),r'(?:预估产量|(?:调研)?(?:国内)?排产(?:计划)?)')
        result[t] = dict(q=quantity,p=plan,date=meta['reported'],sha=meta['sha256'])
    for t in EARLY+PRIMARY:
        m = {**legacy,**add}[t]
        a,b = result[t],result[changed(t)]
        require((a['q'],b['p'],b['q'][0])==(
            (Fr(m['actual_t']),Fr(m['actual_half_t'])),(Fr(m['planned_t']),Fr(m['plan_half_t'])),
            Fr(m['prior_t'])),'Production, prior levels and precision '+t)
        require((a['date'],b['date'],a['sha'],b['sha'])==(
            m['reported'],m['plan_reported'],m['sha256'],m['plan_sha256']),'Report provenance '+t)
    return result


def inventory(base,night):
    from lxml import etree
    result = {}
    legacy = read(ex.se.pc.REF)['monthly']
    main = read(ex.se.REG)['monthly']
    late = read(ex.sf.REG)['monthly']
    roots = [base/'排产时点_20261220/库存口径/原件',night/'调查扩展A/原件',night/'调查延续A/原件']
    feb = []
    for series,folder in zip((legacy,main,late),roots,strict=True):
        for t,m in series.items():
            if not '2024-05'<=t<='2026-05':
                continue
            h = article(folder/m['file'],m['sha256'],m['seen_label'])
            body, = h.xpath('//*[@id="article-content"]')
            text = ''.join(''.join(p.text_content() for p in body.xpath('./p')).split())
            year,num = map(int,t.split('-'))
            level, = re.findall(rf'{year}年0?{num}月，中国(?:冶炼)?厂家碳酸锂月度库存量为(\d+)吨',text)
            item = (int(level),m['seen_label'])
            if t=='2026-02':
                feb.append((etree.tostring(body,with_tail=False),item,m['url'],m['chart']['sha256']))
            result[t] = item
    require(len(result)==25 and len(feb)==2 and feb[0]==feb[1] and
            main['2026-02']['sha256']!=late['2026-02']['sha256'],'Revised wrapper, identical article')
    return result



def controls(base,plans):
    book = ROOT.parent/'IC-DSGE/data'/read(ex.qc.q.lo.REG)['spot']['filename']
    if not book.exists():
        book = ROOT/'data'/book.name
    spot = quote.workbook(book)
    bars,calendar = quote.futures(base)
    cpi = mapped([r for r in rows(ex.qc.q.lo.NBS)
                  if r['series']=='CPI' and r['measure']=='mom'],'month')
    result,timing = {},{}
    for t in EARLY+PRIMARY:
        u = changed(t)
        old,day = calendar[changed(u)][9],calendar[u][9]
        require(old<day<plans[u]['date'][:10],'Prior rank-10 prices')
        code = 'LC'+t[2:].replace('-','')
        bar = bars[code,day]
        require(float(bar['v'])>0 and float(bar['p'])>0,'Active contract')
        inflation = cpi[u]
        timing[t] = inflation['release_date']
        result[t] = dict(close_date=day,settlement_date=day,close_basis=log(float(bar['c'])/spot[day]),
                         settlement_basis=log(float(bar['s'])/spot[day]),
                         price=log(spot[day]/spot[old])-log1p(float(inflation['rate_pct'])/100))
    # The quotation existed; the CPI deflator need not have been available then.
    for tags,expected in ((EARLY,[6,2,6]),(PRIMARY,[0,0,10])):
        stamps = [(timing[t],plans[changed(t)]['date'][:10]) for t in tags]
        require([sum(a<b for a,b in stamps),sum(a==b for a,b in stamps),
                 sum(a>b for a,b in stamps)]==expected,'Retrospective real spot control')
    return result


def observation(t,plans,stocks,prices):
    u,w = changed(t),changed(changed(t))
    (i,ri),(j,rj) = stocks[u],stocks[w]
    (q,dq),(f,df),(b,db) = plans[t]['q'],plans[u]['p'],plans[u]['q']
    x,y,g = Fr(i-j,j),(q-b)/b,(f-b)/b
    stock_bounds = [Fr(2*i+a,2*j+c)-1 for a,c in product((-1,1),repeat=2)]
    miss_bounds = [((q+a*dq)/(b+c*db)-(f+d*df)/(b+c*db))
                   for a,c,d in product((-1,1),repeat=3)]
    s,p,r = max(ri,rj),plans[u]['date'],plans[t]['date']
    require(p<r and ri>rj,'Availability order')
    def days(m):
        return (date.fromisoformat(changed(m,1)+'-01')-date.fromisoformat(m+'-01')).days
    return dict(month=t,inventory_release=s,plan_release=p,actual_release=r,
                stock_earlier=s<p,tied=s==p,plan_premonth=p[:7]<t,x=x,y=y,f=g,miss=y-g,
                xlo=min(stock_bounds),xhi=max(stock_bounds),days=days(t)-days(u),
                elo=min(miss_bounds),ehi=max(miss_bounds),**prices[t])


def local(base,night,out):
    info = read(ex.OUT)
    portable(info)
    require(info==read(out/'audit.json'),'Published and archived record')
    table = rows(out/'history.csv',info['local_sha256']['history.csv'])
    require([r['month'] for r in table]==EARLY+PRIMARY,'Entire joined history')
    plans = production(base,night)
    stocks = inventory(base,night)
    prices = controls(base,plans)
    data = {t:observation(t,plans,stocks,prices) for t in EARLY+PRIMARY}
    for actual in table:
        expected = data[actual['month']]
        require(expected.keys()==actual.keys(),'History schema')
        for k,v in expected.items():
            if isinstance(v,(str,bool)):
                require(str(v)==actual[k],'Ordering and dates '+k)
            else:
                same(v,actual[k],5.e-13)
    source = base/'履约与排产_20261224/预告偏差B/pairs.csv'
    previous = rows(source,read(ex.pe.OUT)['local_sha256']['pairs.csv'])
    panel = [r for r in previous if r['case']=='steel']
    require([r['month'] for r in panel]==EARLY and
            [t for t in EARLY if not data[t]['stock_earlier']]==read(ex.pe.OUT)['clock']['steel_late'],
            'Section 229 availability')
    for r in panel:
        for old,k in [('prior','x'),('q','y'),('f','f')]:
            same(r[old],data[r['month']][k],5.e-13)
    for key,tags in WINDOWS.items():
        inspect([data[t] for t in tags],info['panels'][key],key=='early')
    print('Checked 24 rows, 4 panels, 52 deletions, 2 exact-rational covariance enclosures, '
          '6 controls, two production bridges, two February captures and all 14 historical matches.')
    print('CPI strictly before / same date / after plan: 6/2/6 early, 0/0/10 extension.')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
