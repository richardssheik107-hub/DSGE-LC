import unittest
from scripts.lc_evidence import delivery_signed_release as pub


class Tests(unittest.TestCase):
    def test_integer_months(self):
        for n in (-1, 6.5, 7., 23, False):
            with self.assertRaises(ValueError):
                pub.check_count(n,22)
        self.assertEqual(pub.check_count(22,22),22)

    def test_release_receipt(self):
        with self.assertRaises(ValueError):
            pub.bind(dict(a=1),dict(a=2))
        with self.assertRaises(ValueError):
            pub.validate(dict(id=519,family=489,paths=[]),489)

    def test_nested_approval(self):
        a = dict(policies=dict(q=dict(n=10)))
        b = dict(family=489,capacity=dict(count=2))
        receipt = pub.seal(489,b,a)
        for target in (a['policies']['q'],b['capacity']):
            target['injected'] = .125
            with self.assertRaises(ValueError):
                pub.bind(receipt,pub.seal(489,b,a))
            target.pop('injected')
        pub.bind(receipt,pub.seal(489,b,a))

    def test_public_summary(self):
        model = dict(branch_units_512_per_month=dict(n=512),joint_months={})
        block = dict(signed_net_decline_share_percent=dict(a=11.111111,b=88.888889))
        pub.reduce_precision(dict(quadrants=dict(models=dict(case=model)),
                                  components=dict(full_22_equal_weight=block)))
        self.assertEqual(set(model),{'joint_months'})
        self.assertEqual(block['signed_net_decline_share_percent'],dict(a=11.11,b=88.89))

    def test_unknown_family(self):
        with self.assertRaises(ValueError):
            pub.files(491)
