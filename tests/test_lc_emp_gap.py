import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import emp_retained as dr
from scripts.lc_evidence.record import rows,read

m = dr.gap


def exact_width(t,x):
    # A zero-mass, zero-first-moment signed measure on three points.
    i,j,k = np.array(list(itertools.combinations(range(len(x)),3))).T
    q = (t[j]-t[i])/(t[k]-t[i])
    return np.max(abs(x[j]-(1.-q)*x[i]-q*x[k]))*.5


class Envelope(unittest.TestCase):
    def test_minimax(self):
        rng = np.random.default_rng(61321)
        for n in [6,13,21,25]:
            t = np.sort(rng.choice(70,n,replace=False))
            a = rng.normal(size=n)
            self.assertAlmostEqual(m.affine(a,t),exact_width(t,a),places=9)
            self.assertAlmostEqual(m.affine(a+15.+2.*t,t),exact_width(t,a),places=9)

    def test_pairing(self):
        r = m.validate(read(m.OUT))
        self.assertEqual(r[dr.REVISION],dr.digest(dr.__file__,lf=True))
        self.assertEqual([a['failures'] for a in r['policies']],[0,0,5])
        self.assertEqual(sum(a['branches'] for a in r['policies']),92160)
        self.assertLess(r['branch'],r['peak'])
        self.assertEqual([p['outside'] for p in r['profiles'] if p['rank']==10 and
              p['unit']=='real' and p['quote']=='close'],[17,21])


def local(run):
    r = m.validate(read(m.OUT))
    pairs = rows(run/'误差B/pairs.csv',r['local_sha256']['pairs.csv'])
    check = unittest.TestCase()
    for item in r['profiles']:
        select = [a for a in pairs if all(a[k]==str(item[k]) for k in
                      ['origin','rank','terminal','quote','unit']) and a['gap']]
        check.assertEqual(len(select),item['n'])
        t = np.array([int(a['j']) for a in select])
        x = np.array([float(a['gap']) for a in select])
        check.assertAlmostEqual(exact_width(t,x),item['widths']['drift'],places=8)
        if item['leave_one']:
            check.assertAlmostEqual(min(exact_width(t[t!=j],x[t!=j]) for j in t),
                                    item['leave_one']['drift'],places=8)
    for item in r['policies']:
        path = run/'报价分支A'/item['case']/'prices.npz'
        check.assertEqual(dr.digest(path),item['artifact'])
        with np.load(path,allow_pickle=False) as z:
            p = z['prices']
            idx = np.arange(16)[:,None],np.arange(119),z['signs'][:,1:].astype(int)
            np.testing.assert_allclose(p[idx],z['now'][:,1:],atol=1.e-12,rtol=0)
            u = np.log(p)-np.log(z['forward'])[:,:,None]
            check.assertAlmostEqual(abs(u).max(),item['peak'])
            np.testing.assert_allclose(p.sum(2)/16,z['forecast'],atol=1.e-12,rtol=0)
    print('120 profiles and 92160 downstream prices reconciled')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(Path(sys.argv[2]))
    else:
        unittest.main()
