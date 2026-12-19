"""Portable tests. No licensed files needed."""
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import grade_match as g, grade_match_bounds as gb
from scripts.lc_evidence.record import read


def cross(a,b):
    """Loop-based check of the two raw statistics, independent of DP states."""
    u=a-sum(a)/len(a)
    v=b-sum(b)/len(b)
    return np.array([sum(x*y for x,y in zip(u,v,strict=True)),
                     sum(u[i]*v[i+1]-v[i]*u[i+1] for i in range(len(a)-1))])


class GradeCheck(unittest.TestCase):
    def test_certificate(self):
        r=read(g.OUT)
        result=g.validate(r)
        w=result['windows']
        self.assertEqual([w[k]['n']for k in ['late','front','back']],[34,16,16])
        data=w['late']['metrics']
        for y in ('battery','industrial','national','first_rate','later'):
            self.assertGreater(data[y]['calendar']['arithmetic_lower'][0],0.)
        self.assertLess(w['early']['metrics']['national']['log_mix']['max_corr'],0)
        pairs={(t['prices'],t['quantities']):t for t in w['late']['stress']}
        self.assertGreater(pairs['monthly','releases']['same_lower'],0.)
        self.assertLess(pairs['monthly','releases']['order_lower'],0.)
        self.assertLess(pairs['all_dates','national']['same_lower'],0.)
        w['late']['split']['same'][1][0]+=.1
        with self.assertRaises(ValueError):
            g.validate(r)

    def test_mixture_interior(self):
        p=np.array([[.1,.1],[.2,.4],[-.1,.2],[.1,-.2],[.3,.3]])
        q=p@np.array([.3,.7])
        for sign,side in ((1,'max'),(-1,'min')):
            d=gb.mixture(p,sign*q)
            self.assertAlmostEqual(d[side+'_corr'],sign)
            self.assertAlmostEqual(d['arg'+side],.3)
        same=np.column_stack([q,q])
        self.assertAlmostEqual(gb.mixture(same,q)['min_corr'],1.)
        with self.assertRaises(ValueError):
            gb.mixture(np.column_stack([q,-q]),q)

    def test_schedules(self):
        rng=np.random.default_rng(48612)
        levels=rng.normal(size=(8,6))
        q=rng.normal(size=7)
        bounds=gb.pooled(levels,q,2.3)
        for weight in rng.dirichlet(np.ones(6),size=75):
            for prices,lower,upper in [(levels@weight,'log_min','log_max'),
                    (np.log(np.exp(levels)@weight),'arithmetic_lower','arithmetic_upper')]:
                stat=cross(np.diff(prices),q)/2.3
                self.assertTrue(np.all(stat>=np.array(bounds[lower])-1e-12))
                self.assertTrue(np.all(stat<=np.array(bounds[upper])+1e-12))
        scores=np.array([cross(np.diff(x),q)/2.3 for x in levels.T])
        np.testing.assert_allclose(bounds['log_min'],scores.min(axis=0))
        np.testing.assert_allclose(bounds['log_max'],scores.max(axis=0))

    def test_dynamic_box_vs_exhaustion(self):
        rng=np.random.default_rng(920)
        for rate,n in product([True,False],[3,5]):
            p=np.sort(rng.normal(size=(n+1,2)),axis=1)
            q=np.sort(rng.normal(size=(n+1-rate,2)),axis=1)
            q[1,1]=q[1,0]
            paths=gb.box(p,q,rate)
            truth=np.array([cross(np.diff(a),np.array(b)if rate else np.diff(b))
                    for a in product(*p) for b in product(*q)])
            self.assertEqual(len(paths),4)
            for path in paths:
                k=path['stat']
                extreme=max if path['side']=='upper' else min
                self.assertAlmostEqual(path['value'],extreme(truth[:,k]),places=10)
                x,y=map(np.array,[path['prices'],path['quantities']])
                for actual,allowed in [(x,p),(y,q)]:
                    self.assertTrue(np.any(actual[:,None]==allowed,axis=1).all())
                self.assertAlmostEqual(cross(np.diff(x),y if rate else np.diff(y))[k],
                                       path['value'],places=10)

    def test_grade_ledger(self):
        flows=np.array([[8,4,12],[7,5,12],[9,6,14],[11,4,16],[10,4,14]],float)
        log_prices=np.array([[2.,1.],[2.4,1.7],[1.,1.2],[1.1,1.1],[.9,.4]])
        y=g.decompose(log_prices,flows)
        p=np.diff(log_prices[:,0])
        q=np.diff(np.log(flows[:,2]))
        np.testing.assert_allclose(y['total'],cross(p,q)/np.sqrt(cross(p,p)[0]*cross(q,q)[0]))
        self.assertGreater(abs(np.array(y['same'])[:,2]).sum(),1e-5)
        self.assertAlmostEqual(np.sum(y['same']),np.corrcoef(p,q)[0,1])

    def test_dated_amounts(self):
        z=dict(month='2024-06',book_t='100',case_t='101',later_t='101',
            later_report='2024-09-04',first_t='97',level_half_t='2',
            paired_report_t='',dated_tables='a:2024-06-30:5|b:2024-09-04:101',
            wk_t='103',wk_key='WK_2410')
        self.assertEqual(g.report_sets(z),[95.,103.])
        z.update(first_t='',level_half_t='',wk_t='')
        self.assertEqual(g.report_sets(z),[100.,101.])
        z.update(later_report='2024-06-30',later_t='5')
        with self.assertRaises(ValueError):
            g.report_sets(z)


if __name__=='__main__':
    unittest.main()
