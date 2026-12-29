import unittest

from scripts.lc_evidence import dispatch_parent_pickup as p


def example(j=1,free=.2):
    """Steady unit orders. All current unassigned output ships, old free decays."""
    a,r,h,q = .99,.25/.99,.09375,2.
    b = .75+r
    return dict(lag=j,a=a,root_held=h,root_reserve=r,root_free=free,root_stock=free+h+r,
                held0=h,reserve0=r,free0=a**(j-1)*free,S0=a**(j-1)*free+h+r,Q0=q,
                flex_prior=q-b if j==2 else 0.,held=h,reserve=r,free=a**j*free,
                S=a**j*free+h+r,Q=q,batch=b,picked=1.-h+a*h,flex=q-b)


class TestParentPickup(unittest.TestCase):
    def test_closed_intersection_and_holes(self):
        self.assertEqual(p.inverse([.1,.8],-.5,.1),[-1.,-.2])
        self.assertEqual(p.inverse([0.,0.],0.,.1),[-1.,.1])
        self.assertIsNone(p.inverse([.01,.1],0.,1.))
        self.assertIsNone(p.inverse([.4,.5],1.,.3))
        self.assertEqual(p.common([[[-1.,.2]],[[.2,1.]], [None]]),
                         dict(windows=2,parents=2))
        self.assertEqual(p.common([[[-1.,-.3],[.3,1.]], [[-.1,.1]]]),
                         dict(windows=1,parents=1))
        self.assertEqual(p.common([[[-1.,-.5]]*3, [[.5,1.]], [[.6,.8]]]),
                         dict(windows=2,parents=3))

    def test_old_and_new_retention_do_not_stack(self):
        z = example()
        steps,cap = p.path(z)
        self.assertEqual(cap,1.)
        self.assertAlmostEqual(p.replay(z,steps,1.,[1.]),.01*z['held'])
        self.assertAlmostEqual(p.replay(z,steps,0.,[1.]),z['held'])
        lo = (z['S']+.05)/z['Q']
        self.assertEqual(p.node(z,[lo,lo+.1])['hits'],[False,False,True,True])
        self.assertRaises(ValueError,p.replay,z,steps,0.,[1.01])

    def test_intervening_hold_cancels(self):
        z = example(2)
        steps,_ = p.path(z)
        for mid in (-1.,.1,1.):
            self.assertAlmostEqual(p.replay(z,steps,-1.,[mid,1.]),(1.+.99**2)*z['held'])
        z['flex_prior'] += .01
        self.assertRaises(ValueError,p.node,z,[.1,.7])

    def test_nonnegative_free_at_each_month(self):
        z = example(2,.5*p.R)
        steps,cap = p.path(z)
        self.assertAlmostEqual(cap,.5)
        self.assertRaises(ValueError,p.replay,z,steps,.6,[0.,0.])
        z = example(2)
        shift = z['free0']
        z['flex_prior'] += shift
        z['free0'] -= shift
        z['S0'] -= shift
        z['flex'] -= .99*shift
        steps,cap = p.path(z)
        self.assertEqual(cap,0.)
        p.replay(z,steps,0.,[0.,0.])
        self.assertRaises(ValueError,p.replay,z,steps,.1,[0.,0.])

    def test_no_duplicate_title_or_batch(self):
        for key in ('root_stock','S','held0','picked','batch','reserve'):
            with self.subTest(key=key):
                z = example()
                z[key] += z['reserve']/2
                self.assertRaises(ValueError,p.node,z,[.1,.7])
        z = example()
        z['Q'],z['flex'] = .9,0.
        self.assertRaises(ValueError,p.node,z,[.1,.7])

    def test_calendar_and_public(self):
        groups = p.groups()
        self.assertEqual((len(groups['scored_clean']),len(groups['history_clean'])),(16,15))
        self.assertIn('2024-12',groups['scored_clean'])
        self.assertNotIn('2024-12',groups['history_clean'])
        body = p.read(p.PUBLIC)
        p.verify(body)
        self.assertEqual(body['groups']['all']['counts'],[100,106,192,208])
        self.assertEqual(body['rows']['2025-05']['counts'],[0]*4)
        self.assertEqual(body['january_differences'],dict(Q=8,flex=8,S=8))
        body['groups']['all']['common']['through']['parents'] -= 1
        self.assertRaises(ValueError,p.verify,body)


if __name__=='__main__':
    unittest.main()
