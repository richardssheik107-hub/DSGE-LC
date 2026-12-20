from itertools import product
import unittest

from scripts.lc_evidence import line_factorial as f
from scripts.lc_evidence import separated_check as sep


class Factors(unittest.TestCase):
    def test_three_factor_complementarity(self):
        v = {''.join(map(str,(a,b,c))):a+4*b+6*a*b+3*a*b*c for a,b,c in product([0,1],repeat=3)}
        ans = f.contributions(v)
        for name,target in zip(f.PLAN['factors'],[5.,8.,1.]):
            self.assertAlmostEqual(ans[name]['average'],target)
            self.assertEqual(len(ans[name]['pairs']),4)

    def test_design(self):
        self.assertEqual(f.make('110'),list(f.sr.designs())[114])
        self.assertEqual(f.make('111'),list(f.sr.designs())[116])
        self.assertEqual(f.make('000')['project'],0)
        self.assertEqual(f.make('000')['friction'],0)
        for name in ['100','010']:
            self.assertEqual(sep.sep.engine(name).CASE,f.make(name))
        with self.assertRaises(ValueError):
            sep.sep.engine('110')

    def test_public(self):
        x = f.validate(f.read(f.OUT))
        self.assertEqual(x['designs']['000']['via'],'R26 direct spot and output')
        for r in x['designs'].values():
            self.assertEqual(r['raw']['failed'],16)
            self.assertEqual(r['case']['schedule'],'current')
            for z in r['stats'].values():
                self.assertAlmostEqual(z['now_Q'],z['now_K']+z['now_R'])
                self.assertAlmostEqual(z['lag_Q'],z['lag_demand']+z['lag_material']+z['lag_investment'])
        for w,effects in x['effects'].items():
            for k,z in effects.items():
                self.assertAlmostEqual(sum(v['average'] for v in z.values()),
                    x['designs']['111']['stats'][w][k]-x['designs']['000']['stats'][w][k])

    def test_independent_freezes(self):
        result = sep.validate(sep.read(sep.OUT))
        self.assertNotEqual(result['cases']['100']['policy'],result['cases']['010']['policy'])
        for z in result['cases'].values():
            if 'windows' in z:
                self.assertEqual(z['fresh']['passed'],2208)
                self.assertEqual(z['impact']['passed'],16)
