"""#760. Synthetic D ledger and signed input contract checks."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_carry_cap_inputs as src


def example(n=8):
    r = {name:np.ones(n) for name in src.FIELDS}
    r.update({name:np.ones((n,8)) for name in src.CHILDREN})
    for name,value in dict(free0=.1,free=.1,free2=.1,S0=.3,S=.3,S2=.3,reserve=.15,
                           reserve2=.15,held=.05,held2=.05,batch=.25,batch2=.25,picked=.248,
                           picked2=.248,flex=.749,a=.99,share=.25,u=1.5,k=.5,
                           storage_linear=.01,storage_quadratic=.2,tol=1.e-8,itol=1.e-8,gtol=1.e-8,
                           bond=.98,mass=.98,position=-1,side=-1,kkt=0.,interval=0.,regret=0.,
                           wedge=-.03,g=0.).items():
        r[name].fill(value)
    r['P2'][:] = 1.+np.arange(8)*.01
    r['Q2'][:] = 1.+np.arange(8)*.02
    r['flex2'][:] = r['Q2']-.251
    r['M'][:] = .98*np.arange(1,9)/4.5
    r['w'][:] = np.arange(1,9)/36.
    for suffix in ('','2'):
        r['U'+suffix][:] = 1.5*(.25*(r['Q'+suffix]-.25)-.75*.99*.1)
    r['planned'] = (r['w']*r['Q2']).sum(1)
    r['value'] = (r['w']*r['P2']).sum(1)
    r['F'] = r['value']+.03
    discounted = (r['M']*.99*(r['P2']+.75*r['U2'])).mean(1)
    r['P'] = discounted+.25*r['U']-.03
    return r


class CarryInputs(unittest.TestCase):
    def test_signed_roster(self):
        self.assertEqual(len(src.signature()),64)
        self.assertEqual(sum(map(src.size,src.DAYS)),1856)
        self.assertEqual(src.size('2026-03'),512)
        self.assertNotIn('2025-04',src.DAYS)
        self.assertEqual(set(src.DAYS)-set(src.pair.DAYS),{'2025-03','2026-06'})

    def test_both_layouts_and_short_at_limit(self):
        for n in (64,512):
            r = example(n)
            self.assertIs(src.validate(r,n),r)
            self.assertTrue((r['wedge']<0.).all())
            self.assertTrue((r['planned']>r['Q2'].mean(1)).all())
            self.assertTrue((r['value']>r['P2'].mean(1)).all())

    def test_inventory_uses_mass_and_inherited_stock(self):
        r = example()
        initial = src.gradient(r)
        r['M'] /= r['mass'][:,None]
        self.assertTrue((src.gradient(r)<initial).all())
        r = example()
        r['free'] += .02
        change = .02*(.2+.5*(1.+.98))
        np.testing.assert_allclose(src.gradient(r)-initial,change,atol=1.e-12)

    def test_side_is_not_a_strict_inequality(self):
        r = example()
        r['F'][:] = r['value']
        r['wedge'][:] = 0.
        src.validate(r,8)
        r['side'][:] = 0.
        with self.assertRaises(AssertionError):
            src.validate(r,8)

    def test_reject_reordered_and_inconsistent_descendants(self):
        for k in ('P2','Q2','M','w','U2'):
            r = example()
            r[k][0] = r[k][0,::-1]
            with self.subTest(field=k),self.assertRaises(AssertionError):
                src.validate(r,8)
        for k in ('bond','g','kkt','regret','reserve2','free0','held','batch2','planned','U','S0'):
            r = example()
            r[k].flat[0] += .01
            with self.subTest(field=k),self.assertRaises((AssertionError,ValueError)):
                src.validate(r,8)

    def test_calendar_and_manifest_reject_incomplete_files(self):
        hashes = {day:'1'*64 for day in src.DAYS}
        ready = src.summary('source',hashes)
        hashes['2026-03'] = '2'*64
        self.assertNotEqual(ready['fingerprint'],src.summary('source',hashes)['fingerprint'])
        hashes.pop('2025-03')
        with self.assertRaises(ValueError):
            src.summary('source',hashes)
        with self.assertRaises(ValueError):
            src.directory(src.ROOT,'A')


if __name__ == '__main__':
    unittest.main()
