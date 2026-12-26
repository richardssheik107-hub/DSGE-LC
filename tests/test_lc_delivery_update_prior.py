"""Synthetic seams only. No #544 or #550 observations or witnesses."""
from itertools import product
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_update_prior as prior


def transition(t,state,z):
    out = np.zeros((len(state),16,27))
    out[:,:,4] = z['q'][:,None]
    out[:,:,17] = z['planned'][:,None]
    return out


def setup(j=1,ratio=1.,near=False):
    eps = np.asarray(list(product((-1.,1.),repeat=4)))
    p = SimpleNamespace(beta=.9,gamma=[1.]*4,shock_scales=[.1]*4)
    m = SimpleNamespace(p=p,link=0.,k=1.,c0=SimpleNamespace(q=1.,spot=1.),qref=1.,
                        eps=eps,prob=np.ones(16)/16)
    t = SimpleNamespace(m=m,mode='near' if near else 'free',ix=1,extra=False,volume=.1,unit=1.,
                        prob=np.ones(8)/8)
    m.successors = lambda state,z:transition(t,state,z)

    def allocation(x,v):
        n = len(x)
        h = np.zeros((n,3))
        c = np.ones((n,4))
        c[:,1] += v[:,2]
        return dict(q=1.+v[:,0],consumption=c,spot=1.+v[:,1],h=h,forward=np.ones(n),
                    planned=np.ones(n),submitted=x[:,17],exposure=v[:,3])

    def equations(x,z,f,scaled):
        rows = np.zeros((len(x),32))
        c = f['consumption'][:,1].reshape(-1,8)
        q = f['q'].reshape(-1,8)
        rows[:,18] = p.beta*((z['planned'][:,None]-q)/c).mean(1)
        rows[:,10] = f['spot'].reshape(-1,8).mean(1)-1.
        # A test of actual child states supplied to the equations.
        rows[:,5] = ((f['submitted']-1.)*f['exposure']).reshape(-1,8).mean(1)
        return rows

    t.allocation,t.equations = allocation,equations
    x = [np.zeros((8**k,27)) for k in range(5)]
    v = [np.zeros((8**k,32)) for k in range(5)]
    x[0][0,:4] = eps[1]*.1
    for layer in x:
        layer[:,[4,17]] = 1.
    X,V = [[layer.copy() for layer in a[j:]] for a in (x,v)]
    X[0][:,17] = ratio
    return t,x,v,X,V,j,ratio


def inspect(args):
    with patch.object(prior.ck.timed,'transition',transition), patch.object(
            prior.ck,'parent',return_value=({'raw':0.},{'slack':1.})):
        return prior.inspect(*args)


class PriorTests(unittest.TestCase):
    def test_original_and_updated_schedule(self):
        data = setup(ratio=1.2)
        result = inspect(data)
        json.dumps(result,allow_nan=False)
        self.assertFalse(any(v['failed'] for v in result['control']['metrics'].values()))
        out = result['updated']['metrics']
        self.assertFalse(out['old_plan']['failed'])
        self.assertEqual(out['inheritance']['failed'],1)
        self.assertEqual(out['new_plan']['failed'],1)
        self.assertEqual(out['without_inheritance']['failed'],0)
        data[4][0][:,0] = .2
        out = inspect(data)['updated']['metrics']
        self.assertEqual(out['old_plan']['failed'],1)
        self.assertEqual(out['new_plan']['failed'],0)
        self.assertEqual(out['replacement']['failed'],0)
        self.assertEqual(out['seam']['failed'],1)

    def test_discounting_and_other_rows_see_actual_child_state(self):
        data = setup(2,1.1)
        v = data[4][0]
        v[:4,0],v[:4,2] = .3,1.
        v[8:16,3] = .7
        row = inspect(data)
        self.assertEqual(row['parents'],8)
        out = row['updated']
        self.assertAlmostEqual(out['target'][0],1.1)
        self.assertEqual(out['metrics']['other_equations']['failed'],1)
        self.assertEqual(out['metrics']['old_plan']['failed'],1)
        self.assertEqual(out['metrics']['new_plan']['failed'],7)
        self.assertEqual(out['metrics']['orders']['failed'],1)

    def test_quota_and_changed_valuation(self):
        h = np.array([[.1,-.1,0.]])
        premium = np.array([[.04,-.11,.02]])
        np.testing.assert_allclose(prior.criterion(h,premium,.1),[[0.,0.,.02]])
        np.testing.assert_allclose(prior.criterion(h,-premium,.1),abs(premium))
        data = setup(near=True)
        data[4][0][:,1] = .04
        report = inspect(data)['updated']['metrics']
        self.assertEqual(report['portfolio']['failed'],1)
        self.assertEqual(report['owner_F']['failed'],1)
        self.assertEqual(report['inheritance']['failed'],0)

    def test_only_plan_changed_and_old_solution_accepted(self):
        data = setup()
        data[3][0][3,5] = .1
        with self.assertRaises(ValueError):
            inspect(data)
        data = setup()
        data[2][1][0,0] = .7
        with self.assertRaises(ValueError):
            inspect(data)
        data = setup()
        data[1][0][0,3] *= -1
        with self.assertRaises(ValueError):
            inspect(data)

    def test_complete_counts_and_suppression(self):
        rows = [inspect(setup(j,1.2)) for j in (1,2)]
        data = {day:[dict(rows[int(day==prior.vintage.DELAYED)],pair=k) for k in range(8)]
                for day in prior.DATES}
        out = prior.summary(data)
        self.assertEqual((out['parents'],out['pairs'],out['complete']),(232,176,22))
        self.assertEqual(out['updated']['inheritance']['parents'],232)
        self.assertEqual(out['updated']['portfolio']['months'],0)
        data[prior.DATES[0]].pop()
        self.assertNotIn('updated',prior.summary(data))
        data[prior.DATES[0]] = None
        self.assertEqual(prior.summary(data)['suppressed'],1)


if __name__=='__main__':
    unittest.main()
