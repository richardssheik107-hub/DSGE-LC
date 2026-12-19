import unittest
from scripts.lc_evidence import equation_map as reg


class TestMap(unittest.TestCase):
    def test_id_and_count(self):
        data=reg.validate(reg.read(reg.OUT))
        self.assertEqual(len({r['id'] for r in data['equations']}),40)
        self.assertFalse(data['full_equations_observed'])
        self.assertEqual(data['cell_count'],2017)
        self.assertEqual(data['nonempty'],1810)

    def test_no_proxy_no_fake_zero(self):
        v=reg.read(reg.OUT)
        entry=v['summary']['equations'][0]
        self.assertEqual(entry['fields'],'')
        self.assertIsNone(entry['n'])
        entry['n']=0
        with self.assertRaises(ValueError):
            reg.validate(v)
        self.assertTrue(reg.usable({'x':'0'},['x']))
        self.assertFalse(reg.usable({'x':''},['x']))

    def test_information_set(self):
        v=reg.validate(reg.read(reg.OUT))['intersections']
        self.assertEqual((v['has_quote'],v['quote_and_first_level'],v['quote_and_cost'],
                          v['quote_first_and_change']),(21,8,18,5))
        self.assertEqual(v['certified_cost_before_quote'],0)
