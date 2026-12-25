"""Independent fixed-expiry and bridge accounting plus public #454 checks."""
import argparse
from copy import deepcopy
from datetime import date,timedelta
from itertools import product
from math import fsum,log,sqrt
from pathlib import Path
from statistics import correlation, covariance, variance
import unittest

from scripts.lc_evidence import live_curve_bridge as s
from scripts.lc_evidence.record import digest,months,read,require,rows


def synthetic(bar):
    def tick(v):
        return {'price':v,'missing':v is None}
    point=dict(month='2025-12',quote='close',d0='a',b='b',d='d',forecast='c',
               same=log(105/95),next=log(110/100),same_ok=True,next_ok=True,same_low=False,next_low=False)
    for name,c,levels in [('same','LC2512',[95,105]),('next','LC2601',[100,110])]:
        for code,date0,value in zip(('d0','b'),('a','b'),levels,strict=True):
            point[name+'_'+code]=dict(day=date0,code=c,**tick(value))
    tape = dict(day='d',code0='LC2512',code1='LC2601',close1=115,vol1=400,interest1=300)
    for k,c in [('close0','c'),('vol0','v'),('interest0','p')]:
        tape[k] = '' if bar is None else str(bar[c])
    raw = {'LC2512':{} if bar is None else {'d':bar},
           'LC2601':{'d':dict(c=115,h=116,l=110,v=400,p=300)}}
    terminal=s.delivery(point,tape,raw)
    old = dict(spot=94,cpi=1.)
    new = dict(spot=111,cpi=1.05)
    prev = dict(d0='a',b_day='b',d='d',basis=log(115/111),prior_basis=log(95/94),
        same_ok='True',next_ok='True',same_low='False',next_low='False',same_remainder=log(111/105/1.05),
        primary='True',clean='True',p=log(111/94/1.05),q=.2,u=.1,plan=.25)
    return s.observed(s.before(point),point,terminal,old,new,'spot',prev)


class TestCalendarSpread(unittest.TestCase):
    def test_absent_expiry(self):
        no=synthetic(None)
        self.assertTrue(no['ok'])
        self.assertFalse(no['printed'])
        self.assertIsNone(no['expiry'])
        self.assertAlmostEqual(no['spread_b']+no['deferred']+no['spot_gap'],no['target'])
        self.assertAlmostEqual(no['spread_d0'],log(100/95))
        self.assertAlmostEqual(no['spread_b'],log(110/105))

    def test_not_a_trading_proxy(self):
        base=synthetic(None)
        for p,v,out,ok in [(0,50,114,False),(22,200,150,False),(25,0,112,False),(50,102,113,True)]:
            r = synthetic(dict(p=p,v=v,c=out,h=115,l=109))
            self.assertTrue(r['printed'])
            self.assertEqual(r['d_ok'],ok)
            self.assertAlmostEqual(r['target'],r['expiry']+r['change']+r['spread_b'])
            for k in ('ok','previous','target','spread_d0','spread_b','deferred','spot_gap'):
                self.assertEqual(r[k],base[k])

    def test_decompose_opposing_legs(self):
        seq=[dict(ok=True,target=x+y+h,spread_b=h,deferred=x,spot_gap=y)
             for x,y,h in [(2.,-1.,.1),(1.,-2.,.3),(3.,-2.,.2),(-3.,1.,.1)]]
        r=s.components(seq,'observable')
        self.assertLess(r['twice'],0.)
        self.assertAlmostEqual(r['first']+r['second']+r['twice'],r['error'])
        self.assertAlmostEqual(sum(r['cov'+str(i)] for i in range(3)),1.)

    def test_disclosure(self):
        r = s.validate(read(s.OUT))
        self.assertEqual(r['replicas'],['A','B'])
        for name,t in r['cases'].items():
            self.assertEqual(set(t['decomposition']),{'observable','printed'})
            self.assertEqual(t['decomposition']['observable']['n']-t['decomposition']['printed']['n'],3)
            self.assertEqual(r['quality'][name.split('_')[1]]['full']['d_ok'],0)
        r = deepcopy(r)
        r['cases']['spot_close']['scores']['early']['spread_b']['cross'] += .1
        with self.assertRaises(ValueError):
            s.validate(r)


def same(a,b,tol=1.e-10):
    require(abs(float(a)-float(b))<=tol,'Archive arithmetic')


def fresh(study,version,archive):
    """Read daily raw files; intentionally avoid spread and quotation helpers."""
    from tests.test_lc_emp_steel_timing import reconstruct
    from tests.test_lc_live_prequote import reconstruct as previous
    root = study/'真实校准_20261225'
    raw,calendar = reconstruct(root)
    old = previous(study,version,archive)
    by_month = {r['target']:r for r in rows(study/'实据校核_20261225'/('排产'+version)/'issues.csv')}
    wind = {z['day']:float(z['wind']) for z in rows(root/'216时点C/same_date.csv') if z['wind']}
    physical = {z['day']:float(z['spot']) for z in rows(root/'市场A/clocks.csv')}
    data = {}
    for quote,spot in product(('close','settle'),('spot','wind')):
        leg = quote[0]
        price = wind if spot=='wind' else physical
        prior = iter([u for u in old if u['spot']==spot and u['quote']==quote])
        for t in months('2024-08','2026-06'):
            first = date.fromisoformat(t+'-01')
            prev = (first-timedelta(days=1)).strftime('%Y-%m')
            F,H = ['LC'+a.strftime('%y%m') for a in (first,first+timedelta(days=32))]
            D0,D = ([a for a in calendar if a[:7]==d][9] for d in (prev,t))
            event = by_month[t]['forecast'][:10]
            if event==D:
                require(t=='2025-04','Date exclusion')
                continue
            B = max(k for k in calendar if k<event)
            observed = next(prior)
            def lc(c,day):
                return float(raw[c][day][leg])
            h,f = lc(H,D),lc(F,B)
            b = log(h)-log(price[D])
            slope = log(lc(H,B))-log(f)
            row = dict(target=b,zero=0.,spread_b=slope,spread_d0=log(lc(H,D0))-log(lc(F,D0)),
                previous=log(lc(F,D0))-log(price[D0]),deferred=log(h)-log(lc(H,B)),
                spot_gap=log(f)-log(price[D]),valid=observed['valid'],common=observed['valid'],nonthin=observed['nonthin'],
                p=observed['outcomes'][0],p_error=observed['outcomes'][0]-log(f/price[D0]),
                q=observed['outcomes'][1],u=observed['outcomes'][2],plan=observed['plan'],
                q_error=observed['outcomes'][1]-observed['plan'],clean=observed['clean'],
                early=True,initial=t<='2025-09',extension=t>'2025-09',printed=D in raw[F])
            if row['printed']:
                delivery = raw[F][D]
                terminal = lc(F,D)
                row.update(d_front=terminal,slope_d=log(h/terminal),change=log(h*f/(terminal*lc(H,B))),
                        expiry=log(terminal/price[D]),d_thin=0<float(delivery['v'])<100,
                        d_volume=float(delivery['v'])>0,d_oi=float(delivery['p'])>0,
                        d_range=float(delivery['l'])<=terminal<=float(delivery['h']))
            else:
                row.update(d_thin=False,d_volume=False,d_oi=False,d_range=False)
            row['d_ok']=row['d_range'] and row['d_volume'] and row['d_oi']
            data[quote,spot,t]=row
        require(next(prior,None) is None,'All #449 observations')
    return data


def verify_score(sample,method):
    def square(x):
        return fsum(t*t for t in x)
    def vec(k):
        return [z[k] for z in sample]
    def relative(u,v):
        return square(u)/square(v)
    target = vec('target')
    error = [z['target']-z[method] for z in sample]
    ratio = relative(error,target)
    joint = (ratio+relative(vec('p_error'),vec('p'))+relative(vec('q_error'),vec('q'))+1.)/4.
    fit = relative(vec(method),target)
    return dict(relative=sqrt(ratio),joint=sqrt(joint),fit_square=fit,cross=ratio-1.-fit)


def verify_terms(sample,method):
    current = [row['target'] for row in sample]
    keys = ['spread_b']+(['deferred','spot_gap'] if method=='observable' else ['change','expiry'])
    h,j,k = [[r[key] for r in sample] for key in keys]
    def scaled(x,y):
        return fsum(a*b for a,b in zip(x,y,strict=True))/fsum(c*c for c in current)
    val = [b-a for b,a in zip(current,h,strict=True)]
    ans = dict(first=scaled(j,j),second=scaled(k,k),twice=2.*scaled(j,k),
               error=scaled(val,val),corr=correlation(j,k))
    for i,x in enumerate([h,j,k]):
        ans['share'+str(i)]=scaled(current,x)
        ans['cov'+str(i)]=covariance(current,x)/variance(current)
    return ans


def audit(study,version,folder,archive):
    cert = s.validate(read(folder/'audit.json'))
    if s.OUT.exists():
        require(read(s.OUT)==dict(cert,replicas=['A','B']),'Same publication')
    a = {k:rows(folder/k,h) for k,h in cert['local_sha256'].items()}
    archive_doc = s.pre.validate(read(s.pre.OUT))
    require(all(digest(archive/k)==h for k,h in archive_doc['local_sha256'].items()),'Inputs')
    data = fresh(study,version,archive)
    require(len(data)==len(a['bridges.csv'])==88,'Dual spots and prices')
    for row in a['bridges.csv']:
        r = data[row['quote'],row['spot'],row['month']]
        for name in ('printed','d_range','d_volume','d_oi','d_thin','d_ok'):
            require(str(r[name])==row[name],'Original expiry flags')
        require(str(r['valid'])==row['ok'] and str(r['nonthin'])==
                str(row['ok']=='True' and row['low']=='False'),'Eligibility')
        if not r['printed']:
            require(all(row[k]=='' for k in ('d_front','expiry','slope_d','change')),'Missing remains blank')
        for k,v in r.items():
            if type(v)!=bool:
                same(v,row[k])
    for record in a['scores.csv']+a['components.csv']:
        q,p,win,key = [record[k] for k in ('quote','spot','window','method')]
        valid = record.get('sample','valid')
        sample = [r for (field,source,_),r in data.items() if q==field and p==source and r[valid]
                   and r[win] and (key!='printed' or r['printed']) and (key!='strict' or r['d_ok'])]
        pub = cert['cases'][p+'_'+q]
        if 'sample' in record:
            expected = verify_score(sample,key)
            check = pub['scores'][win][key] if valid=='common' else None
        else:
            expected = verify_terms(sample,key)
            check = pub['decomposition'].get(key) if win=='early' else None
            same(record['n'],len(sample))
        for field,result in expected.items():
            same(record[field],result)
            if check is not None:
                same(check[field],result,5.01e-4)
    require(len(a['scores.csv'])==128 and len(a['components.csv'])==32,'All checks')
    print('Independent raw calendar and bridge audit passed',version,len(data),128,32)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--archive',type=Path)
    args=parser.parse_args()
    audit(args.study,args.version,args.folder,args.archive or args.study/'实据校核_20261225'/('公告前更新'+args.version))
