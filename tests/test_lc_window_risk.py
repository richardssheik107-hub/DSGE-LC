"""Sampling checks for matched nested short histories and rare usable-capacity news."""
import unittest

import numpy as np

from scripts.lc_evidence import window_risk as w


class PairedWindow(unittest.TestCase):
    def test_same_variance_different_higher_moments(self):
        law = w.equipment(np.arange(256,dtype=np.uint8))
        for values in law:
            self.assertAlmostEqual(float(values.mean()),0.)
            self.assertAlmostEqual(float(values@values/256),1./16)
        self.assertEqual(sum(law[0]>0),128)
        self.assertEqual(sum(law[1]>0),1)
        self.assertGreater(float((law[1]**4).mean()),100*(law[0]**4).mean())

    def test_short_prefix_and_convolution(self):
        w.check_plan()
        rng = np.random.default_rng(58281)
        g = rng.normal(size=(69,13,51))*.001
        a = w.exposure(g)
        self.assertLess(w.geometry(g,a)['error'],1.e-12)
        native = np.concatenate((g[:,:,:3],np.zeros((69,13,1))),axis=2)
        x,y = next(w.tape(27,12,12))
        replay = w.jd.simulate(native,np.concatenate((x,np.zeros((12,69,1))),axis=2))
        sim = w.simulation(a,27,12)
        for j,label in enumerate(w.DATES[:2]):
            np.testing.assert_allclose(sim['native'][:,j],replay[label],atol=1.e-12)
        for law,z in zip(w.LAW[1:],w.equipment(y),strict=True):
            standard = np.concatenate((x,z),axis=2)
            paths = np.array([np.einsum('hij,nhj->ni',g[:k+1],standard[:,k::-1]) for k in range(69)])
            p,q,s,f,sc,mi = [paths[:,:,j].T for j in (0,1,2,4,10,11)]
            c = np.stack([np.diff(p)[:,52:67],np.diff(q)[:,52:67],np.diff(s)[:,52:67],
                          (f-p)[:,53:68],np.diff(p)[:,53:68],np.diff(p)[:,51:66],
                          np.diff(mi-sc)[:,52:67]],axis=1)
            for j,length in enumerate([11,15]):
                np.testing.assert_allclose(w.jd.features(c[:,:,:length]),sim[law][:,j],atol=1.e-12)

    def test_do_not_recombine_histories(self):
        obs = np.zeros((4,2,12))
        obs[:2,0,8] = np.log(3.)
        obs[[1,2],0,10] = np.log(2.)
        obs[:,:,0] = .1
        obs[1,1,0] = -.1
        obs[:,:,1],obs[:,:,2] = -.2,.3
        self.assertEqual(w.frequency(obs,[1.6,1.5]),[2,2,1,0,3,0])
        obs[1,1,0] = .1
        self.assertEqual(w.frequency(obs,[1.6,1.5]),[2,2,1,1,4,1])

    def test_short_distance_reproduces_independent_scoring(self):
        rng = np.random.default_rng(113)
        m = rng.normal(size=(240,12))
        samples = [rng.normal(size=(100,12)) for _ in range(2)]
        obs = m.mean(0)+.3
        a = w.tail(m,samples,obs)
        for j,s in enumerate(samples):
            ref = w.jd.score(m,s,obs)['groups']['joint']['ridges'][0]
            self.assertAlmostEqual(ref['value'],a[0]['distance'])
            self.assertEqual(ref['count'],a[0]['counts'][j])

    def test_archived(self):
        w.validate(w.read(w.OUT))


if __name__=='__main__':
    unittest.main()
