"""Independent checks of the input calendar and market decomposition."""
import unittest
import numpy as np

from scripts.lc_evidence import cost_review as r

cc = r.cc


class Calendar(unittest.TestCase):
    def test_order(self):
        a = list(cc.designs())
        self.assertEqual(len(a),2304)
        for i in range(1152):
            self.assertEqual(dict(a[i],material='sum'),a[i+1152])
            self.assertEqual(a[i]['organize'],r.PLAN['organize'][i//288])

    def test_arrivals(self):
        for demand in ['current','three']:
            case = next(x for x in cc.designs() if x['schedule']==demand)
            m = cc.sc.Planned(case)
            for rule in ['instant','sum','energy']:
                q = cc.queue(m,dict(case,material=rule))
                self.assertEqual(len(q['weights'][0]),1 if demand=='current' else 3)
                count = 1 if rule=='instant' else 3
                value = 1/(count if rule=='sum' else np.sqrt(count))
                np.testing.assert_allclose(q['weights'][1],np.full(count,value))

    def test_same_period_integrals(self):
        z = np.random.default_rng(416).normal(size=(3,6,2,3))
        stats = r.contributions(z)
        v = z-z.mean(1,keepdims=True)
        for j,label in [(0,'current'),(1,'lag')]:
            xy = sum(stats[label+'_'+k] for k in ['demand','cost','build'])
            u,w = v[j].ravel(),v[2].ravel()
            self.assertAlmostEqual(xy,u@w/(np.linalg.norm(u)*np.linalg.norm(w)))
        for k,j in [('p',0),('q',2)]:
            self.assertAlmostEqual(stats['sd_'+k],np.linalg.norm(v[j])/np.sqrt(5))
            for mask in range(64):
                signs = np.array([1 if mask&(1<<h) else -1 for h in range(6)])
                seq = z[j].reshape(6,-1)@signs
                self.assertLessEqual(np.std(seq,ddof=1),stats['bound_'+k]+1.e-10)

    def test_failed_and_tied(self):
        self.assertEqual(r.score({'error':'retained'},None,True),(None,'retained'))
        t,lim = r.targets()
        self.assertEqual(r.summarize([],t,lim),{'n':0})
        v = {k:t[k][0] for k in r.p.DIFF['joint']}
        u = dict(v,P=v['P']-.1)
        z = r.contrast([v,v,None],[u,v,u],t)
        self.assertEqual(z['n'],2)
        self.assertEqual(z['price'],{'weak':1,'unchanged':1})
        self.assertEqual(z['diff']['P']['improve'],1)

    def test_summary(self):
        v = r.validate(r.read(r.OUT))
        for s in v['summary'].values():
            self.assertEqual(len(s['strength']),4)
            self.assertEqual(len(s['demand']),2)
            self.assertLessEqual(s['nonlinear_fail'],s['nonlinear_checked'])
            self.assertGreaterEqual(s['nonlinear_checked'],s['total']['n']*16)
            self.assertEqual(sum(x.get('both',0) for x in s['demand']),s['total']['both'])
            self.assertLessEqual(s['total']['joint'],s['total']['marginal_ops'])
