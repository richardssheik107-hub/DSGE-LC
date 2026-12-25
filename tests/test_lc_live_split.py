"""Public protocol, algebra and counterexample tests, without access to the licensed data."""
import copy
import unittest

import numpy as np

from scripts.lc_evidence import live_split as main, live_split_audit as audit
from scripts.lc_evidence.record import read


class Split(unittest.TestCase):
    def test_fixed_previous_share(self):
        a = dict(q=10., U=6., D=4.)
        z = main.split(a, dict(U=9., D=6.))
        self.assertAlmostEqual(z['X'], 0.)
        self.assertAlmostEqual(z['C'], .3)
        self.assertAlmostEqual(z['B'], .2)
        z = main.split(a, dict(U=8., D=2.))
        self.assertAlmostEqual(z['dT'], 0.)
        self.assertAlmostEqual(z['X'], .2)
        self.assertAlmostEqual(z['dD'], -.2)
        with self.assertRaises(ValueError):
            main.split(dict(a, q=0.), dict(U=6., D=1.))

    def test_untouched_adjacency(self):
        refs = [dict(prev=a, month=b) for a, b in zip(main.MONTHS, main.MONTHS[1:])]
        cases = {(kind, date): z for kind, date, z in main.cuts(refs)}
        self.assertEqual(len(cases), 49)
        self.assertEqual(len(cases['drop1', '2024-05']), 15)
        self.assertEqual(len(cases['drop1', '2025-09']), 15)
        kept = cases['drop3', '2024-08']
        self.assertEqual(len(kept), 12)
        self.assertEqual(kept, refs[:2]+refs[6:])
        for (kind, day), actual in cases.items():
            self.assertEqual(actual, audit.recalc(refs, dict(family=kind, drop=day)))

    def test_price_and_stage_identities(self):
        rng = np.random.default_rng(364)
        panel = []
        for t in main.MONTHS:
            u, d, o, q, p, wind, i, a, b, f1, f2 = rng.uniform(1., 20., 11)
            panel.append(dict(month=t, rank=10, day='', label='', U=u, D=d, O=o, T=u+d, A=u+d+o, I=i,
                              R=u/d, W=u/(u+d), V=u/(u+d+o), q=q, spot=p, wind=wind, cpi=1.,
                              code1=main.stock.shifted(t, 1), code2=main.stock.shifted(t, 2),
                              close1=a, close2=b, settle1=f1, settle2=f2, in_range1=1, in_range2=1))
        for price, quote, mode in [('spot', 'close', 'real'), ('wind', 'settle', 'fixed'), ('spot', 'settle', 'raw')]:
            x = main.links(panel, price, quote)
            y = audit.reconstruct_links(panel, price, quote)
            for u, v in zip(x, y, strict=True):
                audit.compare(u, v)
            audit.compare(dict(n=len(x), **main.stats(x, mode)), audit.alternate(y, mode))
        with self.assertRaises(ValueError):
            main.links(panel[:3]+panel[4:])
        with self.assertRaises(ValueError):
            main.stats(x[:7])
        with self.assertRaises(ValueError):
            main.stats([dict(r, qg=1.) for r in x])

    def test_signed_certificates(self):
        result = read(main.OUT)
        check = read(audit.OUT)
        self.assertTrue(main.verify(result))
        self.assertTrue(audit.verify(check))
        self.assertEqual(result['counts'], check['records'])
        self.assertEqual(check['fields'], [4250, 18560, 202704])
        changed = copy.deepcopy(result)
        changed['main']['10.spot.close.real.full']['levelU_scale_s'] += .01
        with self.assertRaises(ValueError):
            main.verify(changed)

    def test_direction_and_exceptions(self):
        report = read(main.OUT)['sensitivity']
        check = read(audit.OUT)['exceptions']
        for name, item in check.items():
            cohort = report[name]
            values = cohort['metrics']
            self.assertLess(values['D']['s'][1], 0.)
            self.assertEqual(values['D']['negative'][1], cohort['cases'])
            for key, failed in item.items():
                field = 'positive_negative' if key == 'D' else 'negative_positive'
                self.assertEqual(values[key][field]+failed, cohort['cases'])
        self.assertEqual(check['full']['D'], 2)
        self.assertGreater(check['drop1']['X'], 0)
        self.assertGreater(report['drop3']['metrics']['U']['positive_negative'], 0)


if __name__ == '__main__':
    unittest.main()
