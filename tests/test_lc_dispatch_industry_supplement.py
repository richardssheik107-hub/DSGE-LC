"""No merging institutions or treating repeat prints as independent observations."""
from unittest import TestCase
from scripts.lc_evidence import dispatch_industry_supplement as obs


def stock():
    cells = [('SMM M2','冶炼厂',2),('SMM M2','下游',3),('SMM M2','上下游总计',6),
             ('钢联月度单环','调查冶炼厂家',8)]
    return {'库存分版':{'2026-01':dict(chart_max_abs_error_t='0.5',unit='实物吨',
                                   smm_month_other='未设指标',smm_month_all='未设指标')},
            'editions':[dict(month='2026-01',series=s,field=f,printed_tonnes=t) for s,f,t in cells]}


class Vintage(TestCase):
    def test_reported_total(self):
        x = stock()
        x['editions'].append(x['editions'][0])
        m = obs.stock_panel(x)['2026-01']
        self.assertEqual(m['reported'],6)
        self.assertEqual(m['smm'],2)
        self.assertEqual(m['steel'],8)

    def test_conflicting(self):
        x = stock()
        x['editions'].append(dict(x['editions'][0],printed_tonnes=4))
        with self.assertRaises(ValueError):
            obs.stock_panel(x)

    def test_absent(self):
        x = stock()
        x['editions'].pop()
        with self.assertRaises(ValueError):
            obs.stock_panel(x)
