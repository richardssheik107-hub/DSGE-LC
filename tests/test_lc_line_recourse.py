"""Rebuild the shared production slacks from a stacked system without the recourse LP code."""
import unittest
from itertools import product

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import line_recourse as lr
from scripts.lc_evidence.record import read
from tests.test_lc_feed_routing import physical

rt = lr.rt


class Checks(unittest.TestCase):
    def test_recourse(self):
        # Exact exhaustive history check for variable spare capacity.
        d = np.array([.3,-.12,.02,-.5])
        e = np.array([-.05,.1,-.3,.05])
        expected = max(max(0.,-(.8+d@x))/(2.+e@x) for x in product([-1,1],repeat=4))
        self.assertAlmostEqual(lr.needed((.8,d),(2.,e)),expected)

    def test_shared_lines(self):
        rec = lr.validate(read(lr.OUT))
        width, scale, stage = map(read, (lr.fw.OUT,lr.sc.OUT,rt.st.OUT))
        market,src,caps = lr.ff.sources()
        old = read(lr.ff.OUT)
        for name,result in rec['cases'].items():
            key,w,label = name.split('/')
            a = rt.fr.fa.Access(*rt.fr.CASES[key])
            s,e = physical(a,np.delete(rt.fr.forcing(),3,axis=1),rt.fr.derivatives(a),rt.fr.decode,True)
            k,_ = physical(a,rt.st.calendar(),rt.st.derivatives(a),rt.st.decode,False)
            n = lr.sc.qa.PERIODS[w][1]
            g,t = lr.sc.data(key,w,stage,market,src)
            norm = np.sqrt(scale['price_variance'][w]/g[:,0])
            def pair(tag):
                z = np.column_stack([s[tag],k[tag]])[:n]
                return z.real[0,0], z.imag/e*norm
            def combo(route, gamma):
                v,x = pair('own_'+route)
                u,y = pair('toll_'+route)
                i,h = pair('idle_'+route)
                amt = a.m.usable*a.m.shares[lr.ROUTES.index(route)]*gamma
                return v+u+i*amt, x+y+h*amt
            J,K = old['cases'][key],stage['cases'][key]
            C,r = lr.ff.compile_window(dict(H=np.c_[J['H'],K['H']],r=J['r']+K['r']),g)
            A,b,E,z = lr.sc.constraints(g,t,float(label))
            for mode,example in result['examples'].items():
                saved = width['cases'][name]
                shares = lr.PLAN['line_columns'] if mode=='shared' else saved[mode]['witness']
                x = lr.fw.dense(shares,len(g))
                self.assertLessEqual(max(A@x-b),1.e-8)
                self.assertAlmostEqual(abs(C@x).max()/(r@x),example['position'])
                for route in lr.ROUTES:
                    amt = example['shared_extra'][route]
                    v,h = combo(route, amt)
                    gap = v-abs(h*np.sqrt(x)).sum()
                    self.assertGreaterEqual(gap,-1.e-11)
                    if amt>0.:
                        self.assertAlmostEqual(gap,0.,places=10)
            # Independent primal-only chord tightening, using actual LP maxima.
            M = np.vstack([A,C-caps['median']*r,-C-caps['median']*r])
            h = np.r_[b,np.zeros(6)]
            rows = [pair('inventory'),*[combo(route,.009) for route in lr.ROUTES]]
            D = np.stack([abs(v).sum(0)/u for u,v in rows])
            U = np.ones(99)
            for step in range(7):
                upper = [linprog(-v,M,h,E,z,method='highs-ds',
                                 options={'primal_feasibility_tolerance':1.e-9,
                                          'dual_feasibility_tolerance':1.e-9}) for v in np.eye(99)]
                self.assertTrue(all(p.success for p in upper))
                U = np.minimum(U,np.array([-p.fun for p in upper])+1.e-10)
                M = np.vstack([M,D/np.sqrt(U)])
                h = np.r_[h,np.ones(4)]
                status = linprog(np.zeros(99),M,h,E,z).status
                if status==2:
                    break
                self.assertEqual(status,0)
            self.assertEqual(status,2)
            self.assertGreater(result['extra'][-1],1.053)


if __name__=='__main__':
    unittest.main()
