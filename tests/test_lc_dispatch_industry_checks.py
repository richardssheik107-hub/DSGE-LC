"""Fixed loss comparisons must survive every target deletion."""
from unittest import TestCase
from scripts.lc_evidence.dispatch_industry_checks import check_panel


class CheckMatched(TestCase):
    def setUp(self):
        self.data = dict(methods=dict(D=dict(mse=2.,mae=1.),A=dict(mse=1.,mae=.8)),
                         difference=dict(mse=1.,mae=.2),
                         leave_one={k:dict(range=[.1,2.],failures=0) for k in ('mse','mae')},
                         contrast=dict(r2=3.,twice_ru=2.,extra_mse=1.,mean_bias=.4,centered=.6))

    def test_influence(self):
        self.assertTrue(check_panel(self.data))
        self.data['leave_one']['mse']['range'][0] = 0.
        with self.assertRaises(ValueError):
            check_panel(self.data)
        self.data['leave_one']['mse']['failures'] = 1
        self.assertFalse(check_panel(self.data))

    def test_decomposition(self):
        self.data['contrast']['centered'] = -.6
        with self.assertRaises(ValueError):
            check_panel(self.data)
