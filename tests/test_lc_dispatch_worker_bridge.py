import unittest
import numpy as np
from scripts.lc_evidence.dispatch_worker_bridge import bridge


def sample(wage=1.,hours=1.,price=1.,consumption=1.,initial=0.):
    x=np.empty((7,2,6))
    b=initial
    for j in range(7):
        end=(b+wage*hours-consumption)/price
        x[j]=b,wage,hours,consumption,price,end
        b=end
    return x


class BridgeTest(unittest.TestCase):
    def test_consumption(self):
        s=bridge(sample(),sample(consumption=1.125))
        self.assertEqual(s['terminal'],[-.75,-.125,0.])
        self.assertEqual(s['negative'],[2,2,0])
        self.assertEqual(s['n'],2)
        self.assertEqual(s['gap'],-.875)

    def test_debt_price_effect(self):
        a=sample(initial=-.5)
        b=sample(price=1.1,initial=-.5)
        s=bridge(a,b)
        self.assertGreater(s['terminal'][2],0.)
        self.assertAlmostEqual(s['gap'],-.5/(1.1**7)+.5)

    def test_all_flows_and_midpoints(self):
        a=sample(wage=1.2,hours=.8,price=.95,initial=.1)
        b=sample(wage=1.05,hours=.96,price=.91,initial=.1,consumption=1.04)
        s=bridge(a,b)
        first=s['sources'][0]
        self.assertAlmostEqual(first[0],-.15*.88/(.93**7))
        self.assertAlmostEqual(first[1],.16*1.125/(.93**7))
        self.assertAlmostEqual(first[2],-.04/(.93**7))
        self.assertAlmostEqual(np.sum(s['sources']),s['gap'])
        self.assertLess(s['identity'],1.e-12)

    def test_wrong_balance_and_initial_debt(self):
        bad=sample()
        bad[3,0,5]+=.1
        for x in (bad,sample(initial=.01),sample()[:-1]):
            with self.assertRaises(ValueError):
                bridge(sample(),x)
