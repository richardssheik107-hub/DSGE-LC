"""#970. Synthetic exact bounds and a closed gate on missing or partial signatures."""
from fractions import Fraction as Q
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_support_bonds as m


def example(cost=Q(1),price=Q(1),**options):
    return m.support(cost,Q(1),Q(2),Q(1),Q(1),price,Q(1),Q(2,5),Q(99,100),**options)


class Support(TestCase):
    def test_registered(self):
        self.assertEqual(m.registration()['id'],970)

    def test_touch_both_directions(self):
        # F(q) = (2-q)^2-q is zero at 1. Exact equality is not separation.
        def at(lo,hi):
            return m.endpoints(lo,hi,Q(2),Q(1),Q(1),Q(0),Q(0),Q(0),Q(1))
        for lo,hi in [(Q(1),Q(1)),(Q(1,2),Q(1)),(Q(1),Q(3,2))]:
            self.assertEqual(at(lo,hi)['side'],'overlap')
            self.assertTrue(at(lo,hi)['fixed'])
        tiny = Q(1,10**40)
        self.assertEqual(at(Q(1,2),1-tiny)['side'],'finance_above')
        self.assertEqual(at(1+tiny,Q(3,2))['side'],'finance_below')

    def test_guarded_both_directions(self):
        self.assertEqual(example(Q(99,100))['side'],'finance_above')
        self.assertEqual(example(Q(101,100))['side'],'finance_below')
        self.assertTrue(example()['fixed'])
        wrong = example(price=Q(99,100))
        self.assertEqual(wrong['side'],'overlap')
        self.assertFalse(wrong['fixed'])
        self.assertEqual(m.decisions(dict(joint=wrong,unguarded=wrong)),'fixed_price_excluded')

    def test_negative_cash_is_not_squared(self):
        self.assertEqual(example(Q(6))['side'],'finance_below')

    def test_scaling_of_both_conditions(self):
        # At the same W,B, joint scaling narrows E16 by .6*tol and E35 by .01*tol.
        raw,joint = example(joint=False),example()
        self.assertEqual(raw['hi']-joint['hi'],Q(61,100)*m.TOL)
        self.assertEqual(joint['lo']-raw['lo'],Q(61,100)*m.TOL)
        # G=1, W=2, B=1 implies financial lower price 1-tol at raw tolerance.
        cost = 1-Q(27,10)*m.TOL
        self.assertEqual(example(cost,joint=False)['side'],'overlap')
        self.assertEqual(example(cost)['side'],'finance_above')

    def test_protection_and_sensitivity(self):
        cost = 1-Q(239,100)*m.TOL
        a,b = example(cost),example(cost,protected=False)
        self.assertEqual(a['hi']-b['hi'],m.DJ+3*m.GUARD)
        self.assertEqual(a['side'],'overlap')
        self.assertEqual(b['side'],'finance_above')
        self.assertEqual(m.decisions(dict(joint=a,unguarded=b)),'guard_sensitive')

    def test_invalid_domain(self):
        with self.assertRaises(ValueError):
            m.endpoints(Q(1),Q(2),Q(2),Q(1),Q(1),Q(0),Q(0),Q(1),Q(1))

    def test_signed_rows(self):
        x,y = np.zeros((1,27)),np.zeros((16,27))
        x[0,11],y[:,11],y[:,8] = -2.,-1.,1.
        z = dict(j=np.ones(1),next_bonds=y[:,11:14],bond_price=np.ones(1),
                 consumption=np.ones((1,4)))
        p = SimpleNamespace(gamma=(1,2,2,2),pj_bar=.5,beta=.5,congestion=0.,chi_j=.5)
        model = SimpleNamespace(p=p,change=0.,prob=np.full(16,1./16))
        def allocation(states,w):
            a = np.ones((16,3))
            a[:,2] = 2.+w[:,0]
            return dict(consumption=np.ones((16,4)),shadow=a)
        def residual(parent,v,w,scaled):
            r = np.zeros((1,32))
            r[0,[4,7,9]] = [-.5*w[:,0].mean(),.5,.5]
            return 2*r if scaled else r
        t = SimpleNamespace(m=model,allocation=allocation,residual=residual)
        w = np.zeros((8,32))
        w[0,0] = 2.
        out = m.audit(t,(x,z,y),None,w)
        self.assertEqual(out['rows']['raw'],[-.125,.5,.5])
        self.assertEqual(out['rows']['scaled'],[-.25,1.,1.])
        self.assertEqual(out['wedge'],-1.25)
        self.assertEqual(out['side'],'finance_above')

    def test_missing_receipt(self):
        with patch.object(Path,'is_file',return_value=False),patch.object(m,'reviews') as read_private:
            with self.assertRaisesRegex(ValueError,'Await public'):
                m.replay(None)
            read_private.assert_not_called()

    def test_partial_or_unsigned(self):
        r = dict(n=8,passed=7,parent=[])
        for state in ('unverified','parent_failure'):
            with patch.object(m,'registration'),patch.object(Path,'is_file',return_value=True), \
                    patch.object(m,'read',return_value=r),patch.object(m.cont,'verify',return_value=state), \
                    patch.object(m,'reviews') as read_private:
                with self.assertRaisesRegex(ValueError,'Require signed'):
                    m.replay(None)
                read_private.assert_not_called()

    def test_mismatched_review_batch(self):
        with patch.object(m,'gate',return_value=dict(records='bad')), \
                patch.object(m.cont,'folder',return_value=Path('.')),patch.object(m,'read',return_value={}), \
                patch.object(m.cont,'case') as opened,patch.object(m,'controls') as loaded:
            with self.assertRaisesRegex(ValueError,'Signed ordered'):
                m.replay(None)
            opened.assert_not_called()
            loaded.assert_not_called()

