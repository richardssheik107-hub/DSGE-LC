"""Gate the paired releases and stratified inventory continuation."""
import unittest

import numpy as np

from scripts.lc_evidence import release_paths as rp, release_audit as ra, carry_screen
from scripts.lc_evidence.record import read


class TestMatchedRelease(unittest.TestCase):
    def test_calendar(self):
        data = np.random.default_rng(1911).normal(size=(2, 4, 34))
        summary, _ = carry_screen.screen(*data,'test')
        self.assertEqual(len(summary['ranges']),15)

    def test_release_draws(self):
        jobs = list(rp.jobs())
        self.assertEqual(len(jobs), 2112)
        self.assertEqual(sum(t[-1].size for t in jobs),1148928)
        for i in range(0,len(jobs),16):
            self.assertTrue(all(np.array_equal(jobs[i][-1], b[-1]) for b in jobs[i:i+16]))
        self.assertEqual(set(a[1] for a in jobs),set(range(16)))
        stress = np.vstack([t[-1] for t in jobs if t[0]=='stress' and t[1]==0])
        self.assertTrue(np.array_equal(stress[:16], np.repeat(np.arange(16)[:,None],68,axis=1)))
        self.assertTrue(np.array_equal(stress[16:,:34]+stress[16:,34:], np.full((16,34),15)))

    def test_covariance_identity(self):
        a, b = np.random.default_rng(777).normal(scale=.01,size=(2,2,14,69))
        base = dict(P=np.exp(a[0]), Q=np.exp(a[1]))
        other = dict(P=np.exp(b[0]), Q=np.exp(b[1]))
        for w in ra.WINDOWS:
            v = ra.moments(base,other,w,14)
            self.assertLess(v['identity'],1.e-15)
            x,y = ra.changes(other,w)
            self.assertAlmostEqual(v['median1'], np.median([np.corrcoef(px,py)[0,1] for px,py in zip(x,y)]))

    def test_suffix_strata(self):
        from scripts.lc_evidence import carry_suffix as m, carry_suffix_check as replay
        rules = [dict(arm=0,eligible=True),dict(arm=1,eligible=False),dict(arm=2,eligible=True)]
        tasks = list(m.jobs(rules))
        self.assertEqual(len(tasks),2*(16+2*256))
        self.assertEqual(sum(r[-1].size for r in tasks),2*3104*66)
        for v,w in zip(tasks[::2],tasks[1::2],strict=True):
            self.assertEqual((v[1],w[1]),(0,2))
            self.assertTrue(np.array_equal(v[-1], w[-1]))
            if v[0]=='stress':
                self.assertTrue(np.all(v[-1][0]==v[2]))
                self.assertTrue(np.all(v[-1][1,:32]==v[2]))
                self.assertTrue(np.all(v[-1][1,32:]==15-v[2]))
        a = np.random.default_rng(115).normal(size=(12,256,8))
        mean,se = replay.panel_mean(a)
        np.testing.assert_allclose(mean,a.mean(axis=(0,1)),atol=1e-13)
        np.testing.assert_allclose(se,np.std(a.mean(axis=1),axis=0,ddof=1)/np.sqrt(12),atol=1e-13)



    def test_complete_random_ledgers(self):
        from scripts.lc_evidence import carry_suffix_check as suffix
        result = ra.validate(read(ra.OUT))
        self.assertEqual(result['n'],1148928)
        table = suffix.validate(read(suffix.OUT))
        for r in table['main']:
            if r['random']:
                self.assertTrue(all(v['n']==3072 for v in r['windows']))
            else:
                self.assertNotIn('windows',r)
        self.assertEqual(table['n'],sum(v['eligible'] for v in table['main'])*3104*66)


if __name__=='__main__':
    unittest.main()
