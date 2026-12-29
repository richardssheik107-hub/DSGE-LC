"""#921. Small synthetic checks. Never allocate the shared sweep or read controls."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_recipe_feedback as rf


def row(edition,sign):
    def one(value,gap):
        return dict(raw=dict(peak=value,row=7,E35=value),scaled=dict(peak=value,row=23,E35=value/2),
                    passed=False,valid=True,separated=gap>0.,excess=gap,minimum=.1,
                    ledgers=dict(bounds=0.),error=1.e-14,failed=['raw'],bad=[])
    return dict(ed=edition,sign=sign,single=one(.1,.01),mixed=one(.05,-.01),linear=one(.06,-.01),
                change=dict(producer_change=.05,producer_needed=.1,payoff_needed=.01),
                switches={key:{} for key in rf.CASES},from_origin={key:{} for key in rf.CASES},
                shift=.01,single_error=.001,raw_error=.0001,scaled_error=.0001,
                raw_bond_error=.00001,scaled_bond_error=.00001)


class Feedback(unittest.TestCase):
    def test_only_seven_new_conditional_responses(self):
        H = np.zeros((8,32,27))
        H[:,6,17] = 1+np.arange(8)
        shift = np.zeros((8,27))
        shift[:,17] = .5
        prior = np.full((8,32),1.)
        reference = np.zeros_like(prior)
        child = np.full((1,32),2.)
        result = rf.candidates(H,prior,shift,reference,child)
        np.testing.assert_array_equal(result['linear'][:,6],1+.5*(1+np.arange(8)))
        np.testing.assert_array_equal(result['single'][3],child[0])
        np.testing.assert_array_equal(result['mixed'][3],child[0])
        np.testing.assert_array_equal(result['mixed'][list(rf.NEW)],result['linear'][list(rf.NEW)])
        np.testing.assert_array_equal(reference,np.zeros_like(reference))
        shift[0,17] = 0.
        with self.assertRaises(ValueError):
            rf.candidates(H,prior,shift,reference,child)

    def test_root_is_detached(self):
        block = np.ones((1,32,27))
        owned = rf.slope(block)
        block[:] = 0
        self.assertEqual(owned.sum(),864)
        for bad in (block[0],block.astype('f'),np.full_like(block,np.nan)):
            with self.assertRaises(ValueError):
                rf.slope(bad)

    def test_single_arena(self):
        arena = dict(name='unit',shared=rf.tr.SHARED,free=rf.tr.MEMORY)
        rf.check_release(arena,dict(name='unit',released=True))
        for r in [dict(name='unit',released=False),dict(name='other',released=True)]:
            with self.assertRaises(ValueError):
                rf.check_release(arena,r)
        with patch.object(rf.shared_memory,'SharedMemory',side_effect=FileNotFoundError):
            self.assertTrue(rf.released('unit'))

    def test_mass_and_payoff_attribution(self):
        def item(mass,finance):
            return dict(raw={'rows':[0.]*7+[1.-.125-mass]},producer_seven=mass,
                        finance_seven=finance,payoff=finance-.25,physical=np.zeros((8,4)))
        a,b = item(.8,.2),item(.85,.225)
        b['physical'][4,3] = 1.
        out = rf.contrast(a,b)
        self.assertAlmostEqual(out['producer_change'],.05)
        self.assertAlmostEqual(out['payoff_change'],.025)
        self.assertEqual(out['output'],1.)
        b['physical'][3,3] = 1.
        with self.assertRaises(ValueError):
            rf.contrast(a,b)
        b = item(.85,.225)
        b['producer_seven'] *= 8/7
        with self.assertRaises(ValueError):
            rf.contrast(a,b)

    def test_no_optimistic_restart(self):
        a = row('A',9)
        self.assertTrue(rf.eligible(a))
        a['mixed']['separated'] = True
        self.assertFalse(rf.eligible(a))
        a['mixed']['separated'] = False
        a['mixed']['valid'] = False
        self.assertFalse(rf.eligible(a))
        a['mixed']['valid'] = True
        a['change']['producer_change'] = -.1
        self.assertFalse(rf.eligible(a))
        a['change']['producer_change'] = .1
        a['switches']['mixed']['debt_D'] = 1
        self.assertFalse(rf.eligible(a))
        a['switches']['mixed'].clear()
        a['mixed']['raw']['peak'] = a['single']['raw']['peak']
        self.assertFalse(rf.eligible(a))

    def test_published_directions(self):
        # Only public aggregates, no derivative cache or tree.
        data = rf.read(rf.PUBLIC)['aggregate']
        rf.validate(data)
        rf.conclusion(data)
        for key in ('producer_change','payoff_change'):
            bad = dict(data,ranges={**data['ranges'],key:[0.,0.]})
            with self.assertRaises(ValueError):
                rf.conclusion(bad)
        bad = dict(data,decision='review_only',consider=4)
        with self.assertRaises(ValueError):
            rf.validate(bad)

    def test_receipts_and_sign_order(self):
        data = [row(*k) for k in rf.ORDERS]
        a = rf.summary(data)
        rf.validate(a)
        self.assertEqual(a['decision'],'review_only')
        with self.assertRaises(ValueError):
            rf.validate(dict(a,parity=12))
        with self.assertRaises(ValueError):
            rf.summary(data[:3]+data[2:3])
        data[0]['switches']['mixed']['stock'] = 1
        self.assertEqual(rf.summary(data)['decision'],'stop')
        data[0]['mixed']['scaled']['peak'] = .4
        with self.assertRaises(ValueError):
            rf.summary(data)


if __name__=='__main__':
    unittest.main()
