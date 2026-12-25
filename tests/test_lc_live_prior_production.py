import unittest

import numpy as np

from scripts.lc_evidence import live_prior_production as t


class PriorProduction(unittest.TestCase):
    def test_survival_equals_lifetime(self):
        x = np.arange(1.,29.).reshape(7,4)
        pos = np.array([0,1,4,6])
        for mode in t.prior.MODES:
            for h in [1,2,6,7]:
                lag = t.lagged(x,pos,h,mode)
                masses = t.prior.lots(x,pos,h,mode)
                rates = np.tile(np.linspace(.9,.2,h),(lag.shape[1]//h,1))
                rates[:,0] += np.arange(len(rates))*.01
                drops = -np.diff(rates,axis=1,append=0.)
                np.testing.assert_allclose(lag@rates.ravel(),masses@drops.ravel())
                self.assertEqual(lag[0].sum(),x[0].sum())

    def test_older_vintages_expire_by_age_not_measurement_number(self):
        flows = np.ones((42,4))
        stock = np.full(4,10.)
        data = stock,stock,stock,flows,flows,np.array([19,21,22,41])
        for h,n in [(20,0),(21,1),(23,2),(24,3),(42,3)]:
            self.assertEqual(t.design(data,.2,h,'routes',True)[-1],n)
            self.assertEqual(t.design(data,.2,h,'routes',False)[-1],0)

    def test_public_totals(self):
        report = t.validate(t.read(t.OUT))
        for k in report['cases']:
            self.assertEqual(k['status'][:10],['excluded']*10)
            self.assertEqual(k['omissions'],{'20':[22,0,0],'42':[22,0,0]})
            self.assertEqual(k['status'][10],'excluded')
            self.assertEqual(k['status'][11:],['possible' if k['mode']=='routes' else 'excluded']*3)
        report['cases'][0]['floor_days30'][0] = -1.
        with self.assertRaises(ValueError):
            t.validate(report)
