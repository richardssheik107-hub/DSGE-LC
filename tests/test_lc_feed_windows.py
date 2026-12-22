"""Small-window checks on synthetic examples, archived totals and optional complete local logs."""
import csv
import sys
import unittest
from pathlib import Path

import numpy as np

from scripts.lc_evidence import feed_window_read as w
from scripts.lc_evidence.record import digest, read

fw = w.fw


def direct(b,e):
    def calc(t):
        c = np.cov(b[:t], e[:t])
        return (t-1)*c[0,0], (1-t)*c[1,0], t*c[1,1]
    x, y = map(np.array, (calc(11), calc(15)))
    return np.r_[x,y-x]


class Checks(unittest.TestCase):
    def test_blocks(self):
        b,e = np.random.default_rng(3215).normal(size=(2,103,15))
        z = fw.blocks(b,e)
        np.testing.assert_allclose(z, [direct(*pair) for pair in zip(b,e,strict=True)], atol=3.e-14)
        x,y = fw.ratios(z)
        for i,(bi,ei) in enumerate(zip(b,e,strict=True)):
            self.assertAlmostEqual(x[i],-np.corrcoef(bi[:11],ei[:11])[0,1])
            t,g,v,dt,dg,dv = z[i]
            self.assertAlmostEqual(y[i],dg / np.sqrt(dt*(4*v/165+dv/60)))
        self.assertTrue((z[:,5] <= 0.).any())
        with self.assertRaises(ValueError):
            fw.ratios(np.zeros(6))

    def test_original(self):
        old = fw.validate(read(fw.OUT))
        for (k,z), u in zip(old['cases'].items(), [41,40,46,44], strict=True):
            self.assertEqual(z['forward']['all']['size'],u,k)
            self.assertEqual(z['forecast']['all']['size'],u,k)
        ref = fw.threshold()
        self.assertTrue(ref['G'][0]>0 and ref['G'][1]<0)
        np.testing.assert_allclose(fw.ratios(np.ravel(np.array([ref[k] for k in ['T','G','V']]).T)),
                                   np.array([1.,-1.])*ref['ratio'])

    def test_extra(self):
        x = w.wr.tape()
        self.assertEqual(len(np.unique(x.reshape(-1,69),axis=0)),256)
        v = w.validate(read(w.OUT))
        self.assertEqual(sum(a['total'] for a in v['cases'].values()),70656)


def independent(root):
    """Recompute the signed first and second scores directly from nominal price levels."""
    z = read(w.OUT)
    ref = fw.threshold()
    for k,v in z['cases'].items():
        path = root/k/'rows.csv'
        assert digest(path)==v['rows'] and v['valid']
        by = {}
        with path.open(encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                assert float(r['floor'])>0 and float(r['ledger'])<=1.e-8
                by.setdefault(int(r['path']),{})[int(r['t'])] = [float(r[n]) for n in
                    ('spot','forward','q','physical')]
        assert len(by)==256
        a = np.array([[h[t] for t in range(69)] for h in by.values()])
        p = a[:,53:68,0]
        for j,q in enumerate(['forward'],1):
            f = a[:,53:68,j]
            obs = np.array([direct(b,e) for b,e in zip(f/p-1.,(a[:,54:69,0]-f)/p,strict=True)])
            t,g,u,dt,dg,du = obs.T
            x = g/np.sqrt(t*u*10/11)
            y = dg/np.sqrt(dt*(4*u/165+du/60))
            left = x>=ref['ratio'][0]
            right = y<=-ref['ratio'][1]
            rec = v['economics']['quotes'][q]
            np.testing.assert_allclose(obs.sum(0),rec['sums'],atol=1.e-13)
            assert [int(sum(b)) for b in (left,right,left & right & (du>0))] == [
                rec[s] for s in ('short','signed','both')]
        joint = np.ones(256, dtype=bool)
        for name,r in [('short',11),('extended',15)]:
            ok = []
            for u in np.log(a):
                cur,fu,qty,stock = u.T
                p,q,s = [np.diff(x[52:53+r]) for x in (cur,qty,stock)]
                b = (fu-cur)[53:53+r]
                c = np.corrcoef([p,q,s,b,np.diff(cur[53:54+r])])
                ok.append(c[0,1]>0 and c[0,2]<0 and c[0,3]>max(0.,c[3,4]))
            joint &= ok
            assert sum(ok)==v['economics']['windows'][name]['hits']
        assert sum(joint)==v['economics']['both_windows']
    print('Independent replay OK')


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--local':
        independent(Path(sys.argv[2]))
    else:
        unittest.main()
