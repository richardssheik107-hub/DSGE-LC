"""Sharp permission intervals and inherited performance obligations."""
import unittest
from copy import deepcopy
import numpy as np

from scripts.lc_evidence import dispatch_dual_permission as m


class Access(unittest.TestCase):
    def test_carry_relaxes_same_month_dedication(self):
        flows = np.ones((m.N,2))
        use = flows.copy()
        use[0,0] = .5
        use[1:9,0] += .495
        end = np.zeros(m.N)
        end[0] = .5
        b = m.rights(flows,use,end,.99)['all']
        np.testing.assert_allclose(b['permission'],0.,atol=m.E)
        np.testing.assert_allclose(b['simple'],[.5,0.])
        np.testing.assert_allclose(b['dedicated_max'],[.5,0.])

    def test_incompatible_sibling_stocks_cannot_be_pooled(self):
        flows = np.ones((m.N,2))
        use = flows.copy()
        use[0,0] = .5
        use[1:9,0] += .495
        use[3,:] = [1.,1.495]
        end = np.zeros(m.N)
        end[0] = .5
        b = m.rights(flows,use,end,.99)['all']
        self.assertAlmostEqual(b['permission'][0],.495/1.99)
        self.assertAlmostEqual(b['permission'][1],0.)
        use[1,0] += 1.e-4
        with self.assertRaises(ValueError):
            m.rights(flows,use,end,.99)

    def test_terminal_only_permission_and_direction(self):
        x = np.ones((m.N,2))
        d = x.copy()
        d[-1] = [.75,1.25]
        b = m.rights(x,d,np.zeros(m.N),.99)
        np.testing.assert_allclose(b['dynamic']['permission'],0.)
        np.testing.assert_allclose(b['all']['permission'],[.25,0.])
        self.assertEqual(b['all']['level'][0],4)

    def test_qualified_credit_depends_on_timing(self):
        q = np.ones(m.N)
        e = q.copy()
        e[0] += .2
        e[1:9] -= .2
        a = m.performance(q,e,q)
        self.assertEqual(a['month']['hits'],0)
        self.assertEqual(a['early']['hits'],4096)
        a = m.performance(e,q,q)
        self.assertEqual(a['early']['hits'],0)
        self.assertEqual(a['end']['hits'],4096)

    def test_terminal_is_not_the_same_as_automatic_usage(self):
        q = np.ones(m.N)
        a = m.performance(q,q+1.,q)
        self.assertEqual(a['month']['hits'],4096)
        self.assertEqual(a['end_if_automatic'],0)

    def test_aggregated_results(self):
        a = m.read(m.PUBLIC)
        self.assertTrue(m.verify(a))
        s = list(a['cases'].values())
        self.assertEqual(sum(v['finance']['held'] for v in s),689)
        self.assertEqual(sum(v['duration']['premium'] for v in s),9)
        for field in ('range','asset_up','asset_max_error'):
            z = deepcopy(a)
            z['cases']['2026-01']['finance'][field] = [-1.,0.] if field=='range' else -1.
            with self.assertRaises(ValueError):
                m.verify(z)


if __name__=='__main__':
    unittest.main()
