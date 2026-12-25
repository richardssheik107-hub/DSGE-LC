import unittest
from scripts.lc_evidence import live_gates as gates


class Conditional(unittest.TestCase):
    def test_economic_and_numerical(self):
        for k in (372,373,375,378,380):
            result = gates.validate(gates.read(gates.report(k)))
            for a in result['rows']:
                if 'artifact' not in a:
                    self.assertFalse(a['passed'])
                    continue
                self.assertEqual(a['expanded'],16*sum(8**j for j in range(a['depth'])))
                self.assertEqual(a['passed'],a['numeric'] and a['feasible'] and a['lam']==1.)
                if a['passed']:
                    self.assertLessEqual(a['levels']['settlement'],1.e-12)
                    self.assertLessEqual(a['levels']['peak'],1.e-8)
                    self.assertLess(a['replay'],1.e-11)
                    self.assertGreater(a['collateral'],0.)

    def test_different_constraints(self):
        def find(k,case,depth):
            return next(a for a in gates.read(gates.report(k))['rows']
                        if (a['case'],a['closure'],a['depth'],a['lam'])==(case,'worker',depth,1.))
        x = find(372,16,3)
        self.assertTrue(x['passed'])
        self.assertGreater(x['upper_leaf'],0)
        y = find(372,6,4)
        self.assertTrue(y['numeric'])
        self.assertFalse(y['feasible'])
        self.assertLess(y['levels']['first']['margins']['inv'],0)
        z = find(375,6,4)
        self.assertTrue(z['passed'])
        self.assertEqual(z['zero_pre'],0)
        self.assertEqual(z['zero_leaf'],32)

    def test_dynamic_inventory(self):
        for k,kind,n in [(375,'',32),(380,'near',176)]:
            for name in ('worker','shared'):
                x = next(a for a in gates.read(gates.report(k))['rows'] if
                         (a['case'],a['closure'],a['kind'],a['depth'])==(6,name,kind,5))
                self.assertTrue(x['passed'])
                self.assertEqual(x['levels']['zero'][4],n)
                self.assertLessEqual(max(x['levels']['errors']),1.e-8)
                self.assertGreater(x['levels']['dual_max'][4],0.)

    def test_no_relabeling(self):
        for part in (373,378):
            x = gates.read(gates.report(part))
            self.assertTrue(all(not a['passed'] for a in x['rows']))
            row = next(a for a in x['rows'] if a['numeric'] and a['feasible'])
            row['passed'] = True
            with self.assertRaises(ValueError):
                gates.validate(x)
        for name in ('worker','shared'):
            seq = [a['lam'] for a in gates.read(gates.report(378))['rows'] if a['closure']==name]
            self.assertGreater(max(seq),max(seq[0],seq[-1]))
