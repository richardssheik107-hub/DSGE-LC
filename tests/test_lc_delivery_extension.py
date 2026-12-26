"""Small shipment and dual examples, plus optional licensed replay of every extension."""
import argparse
from pathlib import Path
import unittest
from tests.lc_live_highs import setUpModule  # Isolate SciPy's process-wide HiGHS scheduler.

import numpy as np

from scripts.lc_evidence import delivery_extension as e, delivery_extension_check as check


def sample(stock=(70., 15.), line='joint', direction='free', proxy=None):
    q = np.array([10.,10.,10.])
    f = np.zeros((5,4))
    z = np.zeros(3)
    h = e.history.Sample(z,z,q,q,f,f,np.array([1,2,4]),2).validate()
    return e.Task(h,(0.,0.),line,direction,np.array(stock),np.array([100.,100.]),
                  np.array([100.,100.]),proxy)


class ExtensionTests(unittest.TestCase):
    def test_scalar_construction(self):
        for route,direction in [('joint','free'),('mica','up'),('recycle','down')]:
            p = sample(line=route,direction=direction,proxy=np.array([.1,.2,.3,.4]))
            box = np.vstack([np.arange(8)/20., .6+np.arange(8)/20.])
            for a,b in zip(p.outer(box),check.rebuild(p,box),strict=True):
                np.testing.assert_allclose(a,b,atol=1.e-12)

    def test_one_lot_two_ages(self):
        rates = np.zeros((2,4,2))
        rates[1,0] = [.7,.15]
        proof = dict(rates=rates.tolist(),weights=[[1.,0.,0.,0.],[0.,1.,0.,0.]])
        self.assertTrue(check.witness(sample(),proof,False))
        self.assertFalse(check.witness(sample(stock=(70.,0.)),proof,False))
        self.assertFalse(check.witness(sample(proxy=np.full(4,.25)),proof,False))
        self.assertFalse(check.witness(sample(line='mica',direction='down'),proof,False))

    def test_early_stock_is_not_reset(self):
        p = sample(stock=(20.,0.))
        p.panel.low_flow[-1,1] = 100.
        proof = dict(rates=np.zeros((2,4,2)).tolist(),weights=[[1.,0.,0.,0.],[1.,0.,0.,0.]])
        proof['rates'][1][1] = [.2,.2]
        # Before July, the same June lot leaves 20 in observed June inventory.
        self.assertFalse(check.witness(p,proof,False))
        p.panel.hi[-1] = 20.
        self.assertTrue(check.witness(p,proof,False))

    def test_dual_rejection(self):
        p = sample(stock=(120.,50.))
        state,proof,_ = e.search(p)
        self.assertEqual(state,'excluded')
        self.assertAlmostEqual(check.review(p,state,proof)['smallest'],.2,places=8)
        proof['lower'] += .1
        with self.assertRaises(ValueError):
            check.review(p,state,proof)

    def test_one_witness_and_simplex(self):
        p = sample()
        state,proof,_ = e.search(p)
        self.assertEqual(state,'possible')
        check.review(p,state,proof)
        proof['weights'][0][2] += .01
        with self.assertRaises(ValueError):
            check.review(p,state,proof)

    def test_public(self):
        result = e.validate(e.read(e.OUT))
        self.assertEqual(result['attempted'],680)
        self.assertTrue(all(z['outcomes'][2]==z['outcomes'][4]==0 for z in result['cases']))
        result['cases'][0]['outcomes'][3] += 1
        with self.assertRaises(ValueError):
            e.validate(result)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('study','a','b'):
        cli.add_argument('--'+k,type=Path,required=True)
    args = cli.parse_args()
    print(e.audit(args.study,(args.a,args.b)))
