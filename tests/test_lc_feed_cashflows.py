"""Cash-flow signs, discrete delivery grid and portable nested checks."""
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import feed_cashflows as cf
from scripts.lc_evidence.record import read

close = np.testing.assert_allclose


class Cashflows(TestCase):
    def test_margin_conversion_and_adjustment(self):
        F,S,Z,D,V,R,A = np.array([[81.,80.,82.,83.,85.,.98,-2.],
                                  [93.,94.,90.,89.,87.,1.01,3.]]).T
        ledger = cf.cash(F,S,Z,D,V,R,A)
        for deposit in (0., 11., 25.):
            # Deposit at the start of the delivery month, offset against invoice.
            receipt = R*(V-deposit-(D+A-deposit))
            daily = np.diff(np.stack([F,S,S+1.,Z,Z-1.,D]),axis=0)
            marks = daily[:3].sum(0)+R*daily[3:].sum(0)
            close(ledger['net_proxy'], receipt+marks, atol=1.e-12)
            close(ledger['nominal'], daily.sum(0), atol=1.e-12)
        alt = cf.cash(F,S,Z,D+10.,V,R,A)
        close(alt['net_proxy'], ledger['net_proxy'], atol=1.e-12)
        close(alt['marked']-ledger['marked'], 10.*R, atol=1.e-12)
        close(ledger['cross_gap'], (R-1)*Z, atol=1.e-12)
        close(ledger['terminal_gap'], (R-1)*(Z-F), atol=1.e-12)

    def test_nested_increment(self):
        rng = np.random.default_rng(17)
        b = rng.normal(size=15)
        x = rng.normal(size=(8,15))
        for row, result in zip(x, cf.score(b,x), strict=True):
            first, total = [np.cov([b[:j],row[:j]]) for j in (11,15)]
            delta = 14*total-10*first
            v, w = 11*first[1,1], 15*total[1,1]
            jmax = sum(t/(i*(i-1)) for i,t in enumerate([v,w,w,w],12))
            close(result, abs(delta[0,1])/np.sqrt(delta[0,0]*jmax), atol=1.e-11)
            close(cf.cross(b,row), delta[0,1], atol=1.e-12)

    def test_release(self):
        z = cf.validate(read(cf.OUT))
        reference = read(cf.pr.OUT)['evidence']
        for quote, table in z['scores'].items():
            for mode, unit in [('nominal','nominal'),('cross','real')]:
                for target in ('expiry_spot','vwap'):
                    a,b = [reference['/'.join([k,unit,quote,target])] for k in ('short','extended')]
                    g,t = [14*b[k]-10*a[k] for k in ('be','bb')]
                    j = 11*a['ee']*(1/11-1/15)+(15*b['ee']-11*a['ee'])*(1/12-1/15)
                    close(table[mode]['ratios'][target], abs(g)/np.sqrt(t*j), atol=1.e-11)
            for row in table.values():
                self.assertLess(row['tick_range'][1], 1.)
        for w,c in z['cash'].items():
            self.assertGreater(c['measures']['cross_gap']['mae'], c['measures']['terminal_gap']['mae'])
