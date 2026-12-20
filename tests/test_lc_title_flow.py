import copy
import unittest

from scripts.lc_evidence import title_flow as tf


class TestTitleFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = tf.validate(tf.read(tf.OUT))
        cls.data = cls.record["input"]
        cls.done = cls.record["summary"]

    def test_issuer_and_accountant_scope(self):
        self.assertEqual(len(tf.read(tf.REF)["sources"]), 6)
        self.assertEqual([p["date"] for p in self.done["producer"]], list(tf.DATES))
        self.assertEqual(self.data["cells"]["sent"], [6627.91, None, 252.30, None, 318.63, None, None, None])
        self.assertTrue(all(p["joint"] for p in self.done["producer"]))

    def test_unreported_is_an_interval(self):
        earlier = self.done["producer"][3]
        self.assertIsNone(earlier["visible"]["sent"])
        a, b = earlier["intervals"]["sent"]
        self.assertEqual(a, 0)
        self.assertGreater(b, 0)
        self.assertLessEqual(b, .010001)
        self.assertIsNone(self.done["producer"][0]["visible"]["outsourced"])

    def test_consolidated_accounts_exclude_swapped_period(self):
        x = copy.deepcopy(self.data)
        x["balances"]["sent"][0] -= .10
        with self.assertRaises(ValueError):
            tf.reconcile(x, 0)
        y = copy.deepcopy(self.data)
        y["cells"]["total"][1] += .1
        with self.assertRaises(ValueError):
            tf.booked(y, 0)

    def test_amount_and_physical_share(self):
        qty = .15
        for cost in (.5, 1., 2., 7.):
            value = cost*qty/(cost*qty+1-qty)
            self.assertAlmostEqual(tf.physical_share(value, cost), qty)
        new, old = self.done["producer"][:2]
        p = new["dispatched_share"][0]
        k = self.done["mix"]["cost_ratio_change_needed"]
        self.assertAlmostEqual(tf.physical_share(p, k), old["dispatched_share"][1])
        self.assertLess(tf.physical_share(p, k*1.1), old["dispatched_share"][1])

    def test_month_after_year_end_is_not_seven_month_realization(self):
        june, december = self.done["producer"][:2]
        self.assertAlmostEqual(june["remaining_max"], 4214.72)
        self.assertAlmostEqual(december["remaining_max"], .01)
        # Assign all unconsumed value to the category in turn. Those three
        # worst cases cannot be combined to infer a unique inventory release.
        for k, v in (("ready", 18754.92), ("sent", 6627.905), ("combined", 25382.825)):
            self.assertAlmostEqual(june["cleared_min"][k]*v, v-4214.72)

    def test_do_not_count_the_direct_pickup_as_owned(self):
        row = self.done["agency"]
        self.assertAlmostEqual(row["noncontrolled_76"], 510/570)
        self.assertAlmostEqual(row["controlled_76"], 60/570)
        a, b = row["identified_control_interval"]
        self.assertAlmostEqual(a, 60/1142)
        self.assertAlmostEqual(b, 632/1142)
        x = copy.deepcopy(self.data["trade"])
        x["direct"] -= 1
        with self.assertRaises(ValueError):
            tf.trade(x)

    def test_quantity_collateral_and_haircut(self):
        v = self.done["restrictions"]
        self.assertEqual(v["unpledged_upper"], 30)
        self.assertEqual(v["pledged_amount_delta"], -.004)
        self.assertAlmostEqual(v["margin_fraction_of_market"], .8)
        self.assertLess(v["margin_fraction_of_restricted"], .78)
        x = copy.deepcopy(self.data["warehouse"])
        x["collateral"][0] = x["counts"][-1]
        with self.assertRaises(ValueError):
            tf.restricted(x)

    def test_record_tamper(self):
        changed = copy.deepcopy(self.record)
        changed["summary"]["mix"]["value_change_min"] = 0.
        with self.assertRaises(ValueError):
            tf.validate(changed)


if __name__ == "__main__":
    unittest.main()
