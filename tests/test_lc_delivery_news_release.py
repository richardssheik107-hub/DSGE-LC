import unittest
from scripts.lc_evidence import delivery_news_release as r


class Report(unittest.TestCase):
    def test_current_public_summaries(self):
        for module in (r,r.price.report):
            module.portable(r.read(module.PUBLIC))

    def test_no_double_counting(self):
        a = r.read(r.PUBLIC)
        a['timing']['complete_fit_before_target_tenth']['before'] += 1
        with self.assertRaises(ValueError):
            r.portable(a)

    def test_joint_support(self):
        a = r.read(r.PUBLIC)
        record = a['groups']['i1_free']['parent']['point']['log']['joint']
        record.update(inside=22,outside=0,uncertain=0)
        with self.assertRaises(ValueError):
            r.portable(a)
