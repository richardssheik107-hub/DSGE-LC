"""One delayed signal, unchanged future innovations."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_timing_signal as m


class Signal(unittest.TestCase):
    def sample(self):
        x = [np.zeros((8**j,27)) for j in range(5)]
        v = [np.zeros((8**j,32)) for j in range(5)]
        x[1][:,0] = .2*m.old.basis()[:,1]
        return x,v

    def test_sign(self):
        x,v = self.sample()
        d,a = m.direct(x,v)
        np.testing.assert_allclose(d.transition[0][:,0],x[1][:,0])
        np.testing.assert_allclose(a.transition[0],-d.transition[0])
        np.testing.assert_allclose(-d.transition[1][:,23],x[1][:,0].repeat(8))
        np.testing.assert_allclose(d.transition[1][:,23],d.transition[1][:,0])

    def test_inherited(self):
        x,v = self.sample()
        x[1][0,24] = .01
        with self.assertRaises(ValueError):
            m.direct(x,v)

    def test_conservation(self):
        x,v = self.sample()
        for j,c in enumerate(m.direct(x,v)):
            dx = [np.zeros_like(x[0])]
            for a in c.transition:
                y = -a
                y[:,[0,23]] += .8*dx[-1][:,:1].repeat(8,axis=0)
                dx.append(y)
            m.check_transition(x,dx,j)
            dx[3][:,0] += .01
            with self.assertRaises(ValueError):
                m.check_transition(x,dx,j)

    def test_gap(self):
        z = np.zeros((8,len(m.OBS)))
        y = np.ones(6)
        self.assertAlmostEqual(m.deficits(z,z,z,y)[0],.99)
        free = m.deficits(z,z+1,z-.5,y)
        self.assertAlmostEqual(free[1],-.01)
        self.assertAlmostEqual(free[2],-.51)

    def test_stop(self):
        x = {day:dict(marks={k:dict(D=[1,1,1],delay=[0,0,0]) for k in m.marks.MARKS}) for day in m.ref.NEW}
        self.assertTrue(m.decide(x)['expand'])
        x[m.ref.NEW[0]]['marks']['close']['delay'][2] = 1
        self.assertFalse(m.decide(x)['expand'])

    def test_receipt(self):
        m.verify(m.read(m.PUBLIC))
