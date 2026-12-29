"""#899. Synthetic endpoints and public checks. No private archive or solve required."""
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_hours_faces as f


class TestFiniteHours(unittest.TestCase):
    def test_pulse_order_and_persistence(self):
        block = np.eye(24)[:,None,:]
        for rho in f.PERS:
            common = f.schedule(None,rho)
            self.assertTrue(np.array_equal(common,sum(f.schedule(i,rho) for i in range(8))))
            choice = f.combine(block,f.schedule(6,rho))[0]
            self.assertEqual(np.flatnonzero(choice).tolist(),[6,14,22] if rho else [6])
            self.assertTrue(np.array_equal(.05*choice.reshape(3,8), f.H.h.exposure(.05*np.eye(8)[6],rho)))
        with self.assertRaises(ValueError):
            f.schedule(8,0)

    def test_componentwise_before_peak(self):
        def vector(a,b):
            return {name:[np.array([[a],[b]])] for name in f.UNITS}
        result = f.compare(vector(4,1),vector(1,2),vector(6,0),.5)
        for key in f.UNITS:
            self.assertEqual(result[key]['level'],[4.,0,0,0])
            self.assertEqual(result[key]['change'],[3.,0,0,0])
            self.assertEqual(result[key]['remainder'],[1.,0,1,0])

    def test_switches_include_terminal_and_reversals(self):
        a = [dict(stock=np.zeros(3),flex=np.ones(3)) for _ in range(5)]
        b = [dict(stock=np.zeros(3),flex=np.ones(3)) for _ in range(5)]
        b[3]['flex'][2]=0
        b[4]['stock'][1:]=1
        self.assertEqual(f.switched(a,b),[[3,'flex',1,2,1,0],[4,'stock',2,1,0,1]])

    def test_distinct_gate_counts_and_union(self):
        entries = []
        for rho,child,d in product(f.PERS,f.PAIRS,f.SCALES):
            def metric(over):
                return dict(level=[f.TOL*(1+int(over))],remainder=[0.])
            entries.append(dict(rho=rho,child=child,scale=d,linear=0.,
                                domain=dict(gaps=dict(stock=f.TOL),minimum=1.,failed=[]),
                                switches=[[4,'stock',1,0,0,1]] if child is None else [],
                                residuals=dict(raw=metric(False),scaled=metric(child==1),
                                               transition=metric(child in (1,2)))))
        for r in f.summarize([dict(results=entries)]):
            self.assertEqual((r['own'],r['common'],r['outside'],r['over'],r['over_same_face']),
                             (0,2,0,4,4))
            self.assertEqual([r['residuals'][k]['over'] for k in f.UNITS],[0,2,4])
        with self.assertRaises(ValueError):
            f.summarize([dict(results=entries[:-1])])
        entries[0]['error']='nonfinite'
        with self.assertRaises(ValueError):
            f.summarize([dict(results=entries)])

    def test_signed_aggregate(self):
        body = f.read(f.PUBLIC)
        self.assertEqual(f.verify(body)['switched'],[5,7,85,170])
        r = body['aggregate'][1]
        self.assertEqual([r['residuals'][u]['over'] for u in f.UNITS],[7,288,2])
        r['node']=0
        body['aggregate_sha256'] = f.canonical(body['aggregate'])
        with self.assertRaises(ValueError):
            f.verify(body)


if __name__=='__main__':
    unittest.main()
