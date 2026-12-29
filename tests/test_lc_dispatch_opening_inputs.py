"""#764. Synthetic earlier-issue, inventory and producer-finance checks."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_opening_inputs as o


def example(day='2024-08'):
    n,j = o.size(day),o.lag(day)
    r = {k:np.ones(n) for k in o.FIELDS}
    r.update({k:np.ones((n,8)) for k in o.CHILDREN})
    c,i = .4,.1
    a,e,p = .99,.25,.09375
    held,reserve = p*c,e*c/a
    stock,batch,picked = i+held+reserve,(1.-e)*c+reserve,c-held+a*held
    flex = 1.-batch-(1.-a)*i
    levels = o.bounds(10000.,10000.*stock,10000.,500.,.5,50.)
    for k,v in dict(**levels,lag=j,root_free=i,root_stock=stock,root_held=held,root_reserve=reserve,
                    flex_prior=flex if j==2 else 0.,a=a,share=.25,u=1.5,k=.5,storage_linear=.01,
                    storage_quadratic=.2,tol=o.TOL,itol=o.TOL,gtol=o.TOL,bond=.98,mass=.98,
                    position=-1.,side=-1.,kkt=0.,interval=0.,regret=0.,wedge=-.03,g=0.,
                    free_floor2=i,free_floor=i,root_free_floor=i).items():
        r[k].fill(v)
    for suffix in ('0','','2'):
        for k,v in dict(held=held,reserve=reserve,free=i,S=stock).items():
            r[k+suffix].fill(v)
        if suffix!='0':
            r['picked'+suffix].fill(picked)
            r['batch'+suffix].fill(batch)
    r['pair'][:] = np.repeat(np.arange(8),n//8)
    r['parent'][:] = np.tile(np.arange(n//8),8)
    r['P2'][:] = 1.+np.arange(8)*.01
    r['Q2'][:] = 1.+np.arange(8)*.02
    r['M'][:] = .98*np.arange(1,9)/4.5
    r['w'][:] = np.arange(1,9)/36.
    for suffix in ('','2'):
        r['flex'+suffix][:] = r['Q'+suffix]-1.+flex
        r['U'+suffix][:] = 1.5*(.25*(r['Q'+suffix]-reserve-i)-.75*a*i)
    r['planned'] = (r['w']*r['Q2']).sum(1)
    r['value'] = (r['w']*r['P2']).sum(1)
    r['F'] = r['value']+.03
    discounted = (r['M']*a*(r['P2']+.75*r['U2'])).mean(1)
    r['P'] = discounted+.25*r['U']-.03
    return r


class OpeningInputs(unittest.TestCase):
    def test_registered_clocks(self):
        self.assertEqual(len(o.signature()),64)
        self.assertEqual(sum(map(o.size,o.DAYS)),232)
        self.assertEqual(o.month('2024-08'),'2024-06')
        self.assertEqual(o.month('2026-02'),o.month('2026-03'))
        self.assertEqual(o.month('2026-03'),'2025-12')
        self.assertEqual(o.size('2026-03'),64)
        self.assertEqual(len(set(map(o.month,o.DAYS))),21)
        with self.assertRaises(ValueError):
            o.month('2025-04')

    def test_printed_denominator(self):
        b = o.bounds(100.,50.,200.,10.,.5,2.)
        self.assertAlmostEqual(b['cover_lo'],49.5/101.)
        self.assertAlmostEqual(b['cover_hi'],50.5/99.)
        self.assertAlmostEqual(b['cover_raw_lo'],49.5/110.)
        self.assertAlmostEqual(b['cover_raw_hi'],50.5/90.)
        b = o.bounds(100.,50.,200.,1.,.5,30.)
        self.assertEqual(b['cover_hi'],b['cover_raw_hi'])
        for bad in (0.,np.nan,100.):
            with self.assertRaises(ValueError):
                o.bounds(100.,50.,200.,bad,.5,2.)

    def test_intermediate_month_and_common_floor(self):
        for day in ('2024-08','2026-03'):
            r = example(day)
            self.assertIs(o.validate(r,day),r)
            r['free_floor2'][2,-1] = .003
            r['free_floor'][2] = .003/.99
            with self.assertRaises(AssertionError):
                o.validate(r,day)
            r['root_free_floor'][:] = .003/.99**(1+o.lag(day))
            o.validate(r,day)
        r['free0'][0] = .001
        self.assertAlmostEqual(o.floor(r,2),.001/.99)
        r['root_free'][0] = .0001
        self.assertAlmostEqual(o.floor(r,2),.0001)

    def test_address_title_and_release_errors(self):
        for day in ('2024-08','2026-03'):
            for k in ('pair','parent','lag','root_free','root_held','root_reserve','Q0','S0','held0',
                      'reserve0','H1','flex_prior','cover','cover_hi','cover_raw_lo','ratio','half_s',
                      'held','reserve','picked','batch2','flex2','S2','free_floor2'):
                with self.subTest(day=day,k=k):
                    r = example(day)
                    r[k].flat[-1] += .01
                    with self.assertRaises((ValueError,AssertionError)):
                        o.validate(r,day)

    def test_signed_position_and_euler(self):
        day = '2024-08'
        r = example(day)
        for name in ('M','w','P2','Q2','free2','U2','bond','g','position','kkt','side','planned'):
            with self.subTest(name=name):
                altered = {k:v.copy() for k,v in r.items()}
                altered[name].flat[-1] += .01
                with self.assertRaises((ValueError,AssertionError)):
                    o.validate(altered,day)
        r['position'] *= -1.
        r['side'] *= -1.
        r['wedge'] *= -1.
        r['F'] = r['value']-.03
        o.validate(r,day)

    def test_exact_target_order(self):
        day = '2024-08'
        r = example(day)
        ref = dict(day=np.full(8,day),pair=r['pair'],parent=r['parent'],w=r['w'],
                   q_base=r['Q2'],h_base=r['planned'])
        target = {k[:-1]:r[k].flatten() for k in o.src.CHILDREN if k.endswith('2')}
        target.update({k+'0':np.repeat(r[k],8) for k in ('P','Q','S','free')})
        target['H1'] = np.repeat(r['planned'],8)
        o.link(r,target,ref,day)
        target['Q'] = target['Q'][::-1]
        with self.assertRaises(AssertionError):
            o.link(r,target,ref,day)

    def test_no_missing_manifest_or_public_output(self):
        with self.assertRaises(ValueError):
            o.summary('0'*64,{d:'0'*64 for d in o.DAYS[:-1]})
        with self.assertRaises(ValueError):
            o.directory(o.ROOT,'A')


if __name__ == '__main__':
    unittest.main()
