"""Portable arithmetic tests. Original PDF and HTML verification uses --folder separately."""
from copy import deepcopy
import unittest

from scripts.lc_evidence import inventory_title as it


class InventoryTitleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = it.read(it.OUT)

    def test_minimum_due_and_priority(self):
        x = it.validate(self.v)
        self.assertEqual(x["nov_non_b1_tipping_t"], 160.4)
        self.assertEqual(x["nov_b1_acceptance_outer_t"], [390.,450.])
        self.assertEqual(x["nov_b1_priority"], dict(held_t=15.5, free_t=0., still_short_t=49.6))
        self.assertEqual(x["nov_all_priority"]["still_short_t"], 279.6)
        self.assertEqual(x["nov_b1_stress_floor_t"], 49.065)
        self.assertEqual(x["yend_b1_stress_floor_t"], 174.54)

    def test_customer_envelopes(self):
        x = it.validate(self.v)
        self.assertEqual(x["yend_b1_original_minus_accepted_outer_t"], [175.6,665.1])
        self.assertEqual(x["yend_b1_no_extra_orders_outer_t"], [175.6,395.1])
        self.assertEqual(x["yend_b1_min_gap_even_with_all_stock_t"], 135.6)
        self.assertEqual(x["q1_possible_draw_from_opening_t"], [0.,40.])
        self.assertAlmostEqual(x["yend_finished_value_share"], 303.99/2372.95)
        self.assertEqual(x["q1_signed_minus_accepted_t"], 0.)
        self.assertEqual(x["q1_closing_if_complete_flows_t"], 60.)

    def test_relief_boundary(self):
        rows = it.scenarios(self.v["data"])
        self.assertEqual([x["free_t"] for x in rows], [0.,0.,7.75,15.5,0.,0.,20.,40.])
        for due in range(12):
            for replenishment in range(12):
                for change in range(5):
                    r = it.relief(4, due, replenishment, change)
                    # Independently enumerate the smallest reservation attaining minimum shortage.
                    short, held = min((max(0,due-change-replenishment-i),i) for i in range(5))
                    self.assertEqual((r["still_short_t"], r["held_t"]), (short, held))
        with self.assertRaises(ValueError):
            it.relief(4, 3, -1)

    def test_no_toll_carry_twice(self):
        v = deepcopy(self.v["data"])
        v["months"][2]["delivered_input"] += 26.1/.99
        with self.assertRaises(ValueError):
            it.summarize(v)
        x = it.summarize(self.v["data"])
        self.assertEqual(x["nov_unsatisfied_toll_equivalent_t"], 26.1)
        self.assertEqual(x["dec_new_ceiling_t"], 684.9)

    def test_no_automatic_deduplication(self):
        self.assertEqual(it.physical_union(4, 7), [7,11])
        with self.assertRaises(ValueError):
            it.physical_union(4, float("nan"))
        r = deepcopy(self.v)
        r["historical_deduplication"] = True
        with self.assertRaises(ValueError):
            it.validate(r)

    def test_inconsistent_classification(self):
        r = deepcopy(self.v)
        r["data"]["book_total_wip_raw_finished"][-1] += 281.61
        with self.assertRaises(ValueError):
            it.validate(r)
        r = deepcopy(self.v)
        r["data"]["b2_nov_floor"] = 300.
        with self.assertRaises(ValueError):
            it.validate(r)
        r = deepcopy(self.v)
        r["statistics"]["yend_free_unrestricted_outer_t"] = [0.,0.]
        with self.assertRaises(ValueError):
            it.validate(r)


if __name__ == "__main__":
    unittest.main()
