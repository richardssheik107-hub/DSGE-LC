"""LC 234. Independent stock and production date joins, covariance and partial correlations."""
from datetime import date, timedelta
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import week_dispatch as wd
from scripts.lc_evidence.record import close, intake, mapped, read, require, rows


def direct(panel,strict):
    def v(k):
        return np.array([float(r[k]) for r in panel])
    def corr(x,y):
        return np.corrcoef(x,y)[0,1]
    def score(x,y):
        return np.cov(x,y)[0,1]/(np.std(stock,ddof=1)*np.std(actual,ddof=1))
    stock,actual,plan,s,d,o=map(v,('smelter','actual','forecast','s','d','o'))
    error=actual-plan
    output=[score(stock,plan),corr(stock,actual),score(stock,error),corr(stock,error),
            corr(s,d+o),corr(s,d),corr(s,o),corr(v('total'),error),corr(v('down'),error),
            corr(v('rest'),error),corr(v('outside'),error),corr(stock,v('total')),corr(s,error)]
    if strict:
        q,p,b=map(v,('q','old','outside'))
        output.extend((corr(q,stock),corr(q,plan),corr(q,actual),corr(q,error),corr(v('net_proxy'),error)))
        output.extend(score(v(k),error) for k in ('carry','production','dispatch'))
        for terms in [[q],[p],[b],[q,p,b]]:
            design=np.column_stack([np.ones(len(panel)),*terms])
            raw=np.column_stack((stock,error))
            residual=raw-design@np.linalg.lstsq(design,raw,rcond=None)[0]
            output.append(corr(*residual.T))
    return np.array(output)


class TestWeekDispatch(unittest.TestCase):
    def test_timing_and_next_tag(self):
        stock={}
        production={}
        last=date(2024,6,27)
        for i in [-2,-1,0,1]:
            d=last+timedelta(days=7*i)
            stock[d]=dict(smelter_t=100+3*i*i,downstream_t=75,other_t=35,stock_t=210+3*i*i)
            production[d]=dict(total_t=80+2*i)
        def run():
            return wd.intervals('2024-07',stock,production,'2024-07-10 10:20')
        v=run()
        self.assertTrue(v['strict'])
        self.assertAlmostEqual(v['dispatch'],v['smelter']-v['carry']-v['production'])
        production[last+timedelta(days=7)]['total_t']*=100
        self.assertEqual(v,run())
        with self.assertRaises(ValueError):
            wd.intervals('2024-07',stock,production,'2024-06-27 20:00')
        production.pop(last-timedelta(days=14))
        self.assertFalse(run()['strict'])
        self.assertIsNone(run()['dispatch'])

    def test_partial_formula(self):
        rng=np.random.default_rng(234)
        rows1=[]
        for _ in range(16):
            d={k:rng.normal() for k in ['smelter','forecast','actual','s','d','o','q','old','outside',
                                       'down','rest','total','net_proxy','production','carry']}
            d['dispatch']=d['smelter']-d['production']-d['carry']
            rows1.append(d)
        np.testing.assert_allclose(direct(rows1,True),list(wd.compare(rows1,True).values()),atol=1.e-12)

    def test_public(self):
        a=wd.validate(read(wd.OUT))
        self.assertEqual(a['results']['steel']['excluded'],['2025-05'])
        self.assertEqual(a['results']['smm']['excluded'],wd.pe.FULL[:5]+['2024-03'])
        self.assertEqual(a['results']['smm']['before_month'],3)
        self.assertEqual(a['results']['steel']['before_month'],0)
        for k in ['opposite','n','nonzero_gap']:
            self.assertEqual(a['results']['smm']['joint'][k],a['results']['steel']['joint'][k])
        for k in ('other_tonnes','down_tonnes','rest_tonnes','q_stock'):
            self.assertEqual(a['results']['smm']['joint']['metrics'][k],
                             a['results']['steel']['joint']['metrics'][k])


def local(base,out):
    v=wd.validate(read(out/'audit.json'))
    require(v==read(wd.OUT),'Public result changed')
    local_rows=rows(out/'weeks.csv',v['local_sha256']['weeks.csv'])
    home=base/'第一阶段_产业依据与方程检验/研究复核'
    w=mapped(intake(home,'lc_inventory.csv'),'date')
    q=mapped(intake(home,'weekly_production.csv'),'date')
    def days(t,n):
        return (date.fromisoformat(t)-timedelta(days=n)).isoformat()
    def level(t,k='smelter_t'):
        return float(w[t][k])
    require(len(local_rows)==34,'Incomplete panel')
    for line in local_rows:
        prior=str(np.datetime64(line['month'],'M')-1)
        dates=sorted(d for d in w if d[:7]==prior)
        c,b,a=dates[-3:]
        require(a<line['issue'][:10] and a==line['end'] and b==line['start'] and c==line['prior'],
                'Wrong original stock month')
        aligned=all(days(a,j) in w and days(a,j) in q for j in [0,7,14])
        require(str(aligned)==line['strict'],'Calendar mismatch')
        s,d,o=[level(a,k)-level(b,k) for k in ('smelter_t','downstream_t','other_t')]
        for key,amount in [('s',s),('d',d),('o',o),('smelter',s/level(b)),
                           ('down',d/level(b,'downstream_t')),('rest',o/level(b,'other_t')),
                           ('outside',(d+o)/(level(b,'downstream_t')+level(b,'other_t'))),
                           ('total',(s+d+o)/(level(b)+level(b,'downstream_t')+level(b,'other_t')))]:
            close(float(line[key]),amount,1.e-12)
        if aligned:
            curr,prev=[float(q[t]['total_t']) for t in (a,b)]
            n1=level(b)+curr-level(a)
            n0=level(c)+prev-level(b)
            for k,x in [('q',(curr-prev)/prev),('old',(level(b)-level(c))/level(c)),
                        ('net_proxy',(n1-n0)/n0),('carry',1-level(c)/level(b)),
                        ('production',(curr-prev)/level(b)),('dispatch',(n0-n1)/level(b))]:
                close(float(line[k]),x,1.e-12)
        else:
            require(not any(line[k] for k in ('q','old','net_proxy','carry','production','dispatch')),
                    'No substituted production values')
    for source,details in v['results'].items():
        all_rows=[r for r in local_rows if r['source']==source]
        require([r['month'] for r in all_rows]==wd.CASES[source],'Wrong targets')
        for label in ('all','matched','joint'):
            panel=[r for r in all_rows if label=='all' or label=='matched' and r['strict']=='True'
                   or label=='joint' and r['month'] in wd.pe.SHARED]
            stats=details[label]
            np.testing.assert_allclose(direct(panel,label!='all'),list(stats['metrics'].values()),
                                       rtol=0,atol=1.e-12)
            deleted=[direct(panel[:i]+panel[i+1:],label!='all') for i in range(len(panel))]
            np.testing.assert_allclose(np.percentile(deleted,[0,100],axis=0).T,list(stats['leave'].values()),
                                       rtol=0,atol=1.e-12)
    print('Checked 34 source-month pairs, calendar, net-flow identities, all six panels and omissions.')


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        unittest.main()
