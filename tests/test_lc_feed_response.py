"""Micro checks for on-site input reserves, conditional on total output and production for clients."""
import unittest

import numpy as np

from scripts.lc_evidence import feed_response as fr


def point(carry):
    m = fr.fa.Materials('214_buffer_peak_4','joint',carry)
    x = m.center[None].copy()
    if carry:
        x[0,-2:] = [.003,-.001]
    x[0,1] = .002
    y = m.positive_anchor[None].copy()
    y[0,[0,19,20,21]] *= [1.002,.999,1.01,.998]
    return m,x,y,np.array([[.02,.01]])


class Input(unittest.TestCase):
    def test_direct_dispatch_primal(self):
        # Independent constrained quadratic minimization over own volumes.
        m,x,y,loss = point(False)
        z = m.recover(x,y,np.zeros((1,3)),loss)
        cap = m.other*y[0,19:22]
        k = m.slopes/cap
        cost = m.expo*(z['m'][0]-m.p.m_bar)-m.slopes*m.r0
        k[:2] += m.kR/m.feed0
        cost[:2] += m.kR*(loss[0]-1.)
        matrix = np.block([[np.diag(k),-np.ones((3,1))],[np.ones((1,3)),np.zeros((1,1))]])
        optimum = np.linalg.solve(matrix,np.r_[-cost,z['q']-z['toll']])
        y[0,-2:] = np.exp(optimum[:2]/m.feed0-1+loss[0])
        z = m.recover(x,y,np.zeros((1,3)),loss)
        q = [z['q_'+i][0]-z['toll_'+i][0] for i in fr.on.ROUTES]
        np.testing.assert_allclose(q,optimum[:3],atol=1.e-12)
        np.testing.assert_allclose(z['raw_buy'],z['raw_use'])
        future = {k:r[:,None] for k,r in z.items()}
        np.testing.assert_allclose(m.conditions(x,z,future,False,np.ones(1))[-2:],0.,atol=1.e-12)

    def test_access_cost_and_ownership(self):
        m,x,y,loss = point(True)
        y[0,-2:] = np.exp([.005,.002])
        z = m.recover(x,y,np.zeros((1,3)),loss)
        native = m.base_model.recover(x[:,:25],y[:,:22],np.zeros((1,3)))
        for k in ('toll','client','earmarked','physical','inv','capacity'):
            np.testing.assert_allclose(z[k],native[k],atol=1.e-13)
        np.testing.assert_allclose(z['raw_start']+z['raw_buy'],z['raw_end']+z['raw_use'])
        np.testing.assert_allclose(z['raw_end'],m.successors(x,z)[:,15,-2:])
        self.assertGreater(float(z['raw_cost'][0]),0.)
        self.assertGreater(float(z['raw_dispatch'][0]),0.)
        np.testing.assert_allclose(z['cq']-native['cq'],z['raw_cost']+z['raw_dispatch'])
        np.testing.assert_allclose(z['next_bonds'].sum(1),native['next_bonds'].sum(1),atol=1.e-13)
        # Opportunity charge is a derivative. Only actual ancillary costs are paid.
        np.testing.assert_allclose(z['fee']-native['fee'],-z['raw_raise'])
        np.testing.assert_allclose(z['point_price']-native['point_price'],-z['raw_raise']*m.tau)

    def test_stock_euler(self):
        m,x,y,loss = point(True)
        y[0,-2:] = np.exp([.005,.002])
        z = m.recover(x,y,np.zeros((1,3)),loss)
        f = {k:np.repeat(r[:,None],16,axis=1) for k,r in z.items()}
        f['raw_rho'][0,:,0] *= np.linspace(.7,1.6,16)
        f['consumption'][0,:,1] *= np.linspace(.999,1.002,16)
        e = m.conditions(x,z,f,False)[-2:]
        expected = m.p.beta*np.average((f['consumption'][0,:,1,None]/z['consumption'][0,1])**
                      -m.p.gamma[1]*f['raw_rho'][0],axis=0,weights=m.prob)
        np.testing.assert_allclose(e,z['raw_rho'][0]+m.kB*z['raw_end'][0]-expected,atol=1.e-13)

    def test_dates(self):
        d = fr.forcing()
        self.assertEqual(d.shape,(69,84,5))
        self.assertFalse(d[:,:4].any())
        self.assertFalse(d[:,4:52,3:].any())
        self.assertFalse(d[:,52:,:3].any())
        for col,(name,start,span) in enumerate(fr.SC,52):
            i = fr.fa.ROUTES.index(name)+3
            self.assertEqual(np.count_nonzero(d[:,col,:]),span)
            np.testing.assert_array_equal(np.where(d[:,col,i])[0],np.arange(start,start+span))

    def test_summary_and_perturbed_witness(self):
        data = fr.validate(fr.read(fr.OUT))
        first = next(iter(data['cases'].values()))
        item = first['windows']['short']['certificates']['both']['common_last_routes']
        item['bounds'][0] -= .1
        with self.assertRaises(ValueError):
            fr.validate(data)


if __name__=='__main__':
    unittest.main()
