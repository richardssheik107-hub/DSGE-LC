"""Small endpoint tests with no market or model archive."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_industry_external_terminal as src


class ExternalTerminalTests(unittest.TestCase):
    def test_final_move_can_fit_after_wrong_two_month_level(self):
        p0 = np.array([1.,1.,1.])
        p2 = np.exp([.02,.12,.12])
        p3 = p2[:,None]*np.exp(np.array([[.09]*8,[.2]*4+[0.]*4,[.09]*8]))
        mask = np.array([True,True,False])
        selected = {'close':{'joint':mask}}
        got = src.compare(p0,p2,p3,np.array([.10,.13]),{'spot':np.array([.085,.105])},selected)
        self.assertEqual(got['prefix']['addresses'],2)
        spot = got['terminal']['spot']
        self.assertEqual(spot['final']['addresses'],2)
        self.assertEqual(spot['cumulative']['addresses'],1)
        self.assertEqual(spot['cumulative']['hull'],2)
        self.assertEqual(spot['both_addresses'],1)
        self.assertEqual(spot['final_only_addresses'],1)
        self.assertEqual(spot['cumulative']['overlap']['close']['joint'],0)
        self.assertEqual(spot['cumulative']['overlap_hull']['close']['joint'],1)

    def test_missing_is_not_zero_and_does_not_delete_prefix(self):
        levels = np.ones(2)
        got = src.compare(levels,levels,np.ones((2,8)),np.array([-.01,.01]),
                          {'spot':None,'tape':None},{})
        self.assertEqual(got['branches'],16)
        self.assertEqual(got['prefix']['addresses'],2)
        self.assertEqual(got['terminal'],{'spot':None,'tape':None})

    def test_cumulative_gap_uses_one_path_and_signed_final_offset(self):
        a = np.ones(2)
        b = np.exp([.15,.25])
        c = b[:,None]*np.exp(np.array([[.3]*8,[.1]*8]))
        got = src.compare(a,b,c,np.array([.4,.5]),{'spot':np.array([.2,.25])},{})['terminal']['spot']
        self.assertEqual(got['closest_components']['side'],'below')
        self.assertAlmostEqual(got['closest_components']['prefix'],.25)
        self.assertAlmostEqual(got['closest_components']['final'],-.10)
        self.assertAlmostEqual(got['cumulative']['minimum'],.15)

    def test_cpi_and_vwap_use_same_third_date_and_different_bands(self):
        contracts = {}
        for day,m,a,b,cpi in (('2025-11','2025-12',90.,100.,.01),('2025-12','2026-01',100.,120.,.02),
                               ('2026-01','2026-02',120.,122.,.015)):
            contracts[day] = dict(issue_spot=a,next_spot_same_source=b,log_cpi_change=cpi,
                                  terminal_month=m,official_delivery=None,tier='dual',same_contract='test',
                                  expiry_session_10=m+'-14',scheduled_delivery_session_13=m+'-17',
                                  daily_outside=2,five_outside=0,F_close=a*1.1,F_same_day_settle=a*1.05,
                                  delivery_vwap_tape=121.,delivery_vwap_strict=121.,delivery_vwap_clean=None)
        market = {}
        for d,o in contracts.items():
            market[o['terminal_month']] = {'actual':mkt(src._bar(o))}
        got = src.benchmarks('2025-12',contracts,market,True)
        actual = float(np.log(122/120)-.015)
        proxy = float(np.log(121/120)-.015)
        self.assertGreater(got['bands']['spot'][0],0.)
        assert_allclose(got['bands']['tape'],[proxy-.01,proxy+.01])
        assert_allclose(got['bands']['strict'],got['bands']['tape'])
        self.assertIsNone(got['bands']['clean'])
        self.assertAlmostEqual(got['quote_less_terminal']['close']['spot'],np.log(1.1)-actual)
        self.assertFalse(got['observed']['official_delivery'])


def mkt(change):
    return {'close':[change,0.,0.,np.log(1.1)],'settle':[change,0.,0.,np.log(1.05)]}


if __name__ == '__main__':
    unittest.main()
