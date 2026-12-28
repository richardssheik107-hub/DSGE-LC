from unittest import TestCase
from scripts.lc_evidence import dispatch_linked_release as rel


def panel(x,y):
    return {k:dict(mean0=x,mean1=y,abs0=abs(x),abs1=abs(y),abs_sum=abs(x+y),reverse=float(x*y<0.))
            for k in rel.FIELDS}


class LinkedWindow(TestCase):
    def test_pool_before_ratio(self):
        v=rel.pool([panel(2.,-2.),panel(1.,1.)])
        self.assertAlmostEqual(v['q']['cancel'],2./3.)
        self.assertEqual(v['q']['reverse'],.5)
        self.assertIsNone(rel.pool([panel(0.,0.)])['q']['cancel'])

    def test_check_dates(self):
        v=rel.pool([panel(0.,0.)])
        v['basis']=v['spot']=dict(mean0=0.,mean1=0.,abs0=0.,abs1=0.)
        rel.accounts(v)
        v['orders']=rel.pool([panel(.1,.2)])['orders']
        with self.assertRaisesRegex(ValueError,'Carry'):
            rel.accounts(v)
