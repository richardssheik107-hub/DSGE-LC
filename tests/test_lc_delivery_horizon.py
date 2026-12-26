"""Portable synthetic checks for the #497 horizon comparison."""

from itertools import product
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_horizon as horizon


SURVIVAL = 0.9
DATE = "2026-03"


def tree(depth, layer=0):
    root = dict(date=DATE, shift="0", layer=str(layer), balance="2025-12",
                opening="0.25", initial_order="20")
    deep = depth == 5
    rows = []
    for i, j in product(range(8**layer), range(8)):
        child_physical = 24.0 if deep else 15.0
        child_q = 110.0 if deep else 90.0
        rows.append(dict(
            parent=i, branch=j, p_spot=10.0, p_forward=10.0, p_q=100.0,
            p_physical=20.0, p_inv=0.0 if deep else 1.0, p_planned=100.0,
            c_spot=11.0 if deep else 9.0, c_forward=12.0 if deep else 9.0, c_q=child_q,
            c_physical=child_physical, c_inv=1.0 if deep else 0.0,
            c_planned=105.0 if deep else 95.0,
            c_physical_delivery=child_q - (child_physical - 20.0 * SURVIVAL),
        ))
    return root, rows


OBS = dict(spot=log(1.1), primary=log(1.1), steel=log(1.1), stock=log(1.2),
           basis=log(12 / 11), g=0.0, cover=24 / 110)


class DeliveryHorizon(unittest.TestCase):
    def test_branch_changes_floor_transitions_and_observed_ranges(self):
        result = horizon.paired_month(tree(4), tree(5), OBS, SURVIVAL)
        self.assertEqual(result["delta", "child_spot"], dict(mean=2.0, mean_abs=2.0, max_abs=2.0))
        self.assertEqual(result["delta", "net_stock"]["mean"], 9.0)
        self.assertEqual(result["direction", "net_stock"]["opposite"], 1.0)
        self.assertEqual(result["direction", "change_q"]["opposite"], 1.0)
        self.assertEqual(result["direction", "child_basis"]["from_neutral"], 1.0)
        self.assertEqual(result["stock_floor", "parent"], dict(d4=0.0, d5=1.0, enters=1.0, exits=0.0))
        self.assertEqual(result["stock_floor", "child"], dict(d4=1.0, d5=0.0, enters=0.0, exits=1.0))
        for family, variable in result:
            if family == "marginal_support":
                hit = result[family, variable]
                self.assertEqual((hit["d4_outside"], hit["d5_outside"], hit["returns"], hit["leaves"]),
                                 (1, 0, 1, 0))
        self.assertAlmostEqual(horizon.realized(OBS, SURVIVAL)["net_stock"], 0.06)

    def test_month_weights_and_incomplete_window(self):
        a = horizon.paired_month(tree(4), tree(5), OBS, SURVIVAL)
        old, new = tree(4, layer=1), tree(5, layer=1)
        for row in new[1]:
            row["c_spot"] += 4.0
        c = horizon.paired_month(old, new, OBS, SURVIVAL)
        dates = ["a", "b", "c", "d"]
        x = dict.fromkeys(("a", "b", "c"))
        y = dict.fromkeys(("a", "c", "d"))
        report = horizon.window(dates, x, y, {"a": a, "c": c})
        self.assertFalse(report["full_window"])
        self.assertEqual((report["expected"], report["paired"]), (4, 2))
        self.assertEqual((report["missing_d4"], report["missing_d5"]), (["d"], ["b"]))
        self.assertEqual(report["metrics"]["delta"]["child_spot"],
                         dict(mean=4.0, mean_abs=4.0, max_abs=6.0))
        self.assertEqual(report["metrics"]["marginal_support"]["spot"]["returns"], 1)
        self.assertEqual(report["metrics"]["marginal_support"]["spot"]["d5_outside"], 1)
        self.assertFalse(horizon.window(dates, {}, y, {})["metrics"])

    def test_rejects_partial_or_reordered_shocks_changed_opening_and_parent_conflict(self):
        a, x = tree(4, layer=1)
        c, y = tree(5, layer=1)
        for wrong in (y[:-1], list(reversed(y))):
            with self.assertRaisesRegex(ValueError, "ordered branch support"):
                horizon.paired_month((a, x), (c, wrong), OBS, SURVIVAL)
        with self.assertRaisesRegex(ValueError, "inherited order"):
            horizon.paired_month((a, x), (dict(c, initial_order="21"), y), OBS, SURVIVAL)
        y[1]["p_spot"] += 1
        with self.assertRaisesRegex(ValueError, "per compressed parent"):
            horizon.paired_month((a, x), (c, y), OBS, SURVIVAL)

    def test_pending_rebuild_creates_no_receipt(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Pending complete"):
                horizon.run(path, path, "A", path / "private_check", paired_only=True)
            self.assertFalse((path / "private_check").exists())

    def test_market_witness_binds_both_depths_to_the_same_accepted_counts_and_files(self):
        for depth in horizon.DEPTHS:
            label = f"i1_free_d{depth}"
            receipt = dict(name=label, index="index", local_sha256={"branches.csv": "branches"})
            root = dict(index="index", branches="branches", n=5)
            horizon.check_market_root({f"{label}_0": root}, receipt, 0, 5)
            for key, value in (("index", "other index"), ("branches", "other file"), ("n", 4)):
                with self.assertRaisesRegex(ValueError, "Same accepted dated branches"):
                    horizon.check_market_root({f"{label}_0": dict(root, **{key: value})}, receipt, 0, 5)
        self.assertIn(horizon.market.OUT, horizon.FILES)
        for source in horizon.rep.SOURCES.values():
            self.assertIn(source.OUT, horizon.FILES)

    def test_independent_versions_recompute_equal_audits_and_distinct_replica_receipts(self):
        source = SimpleNamespace(DATES=[DATE], vintages=lambda *_: {DATE: {}})
        audit = {"book": {"roots": {"fixture": {}}}}
        depth_tables = {depth: {shift: {DATE: tree(depth)} for shift in horizon.b.P["offsets"]}
                        for depth in horizon.DEPTHS}
        tree_system = SimpleNamespace(m=SimpleNamespace(p=SimpleNamespace(inventory_survival=SURVIVAL)))
        study, base, first, second = map(Path, ("study", "base", "first", "second"))
        with (
            patch.object(horizon, "preflight"),
            patch.object(horizon, "WINDOWS", {"book": ("delayed",)}),
            patch.object(horizon.market, "validate", return_value=audit),
            patch.object(horizon.market, "panel", return_value={DATE: OBS}) as panel,
            patch.object(horizon.rep, "SOURCES", {"book": source}),
            patch.object(horizon.rep, "designs", return_value=[(1, "free", 4)]),
            patch.object(horizon.rep, "validate", return_value={"fixture": {}}),
            patch.object(horizon.b.s, "system", return_value=tree_system) as system,
            patch.object(horizon, "load_design", return_value=depth_tables) as load,
            patch.object(horizon, "fingerprints", return_value={"fixtures": "same"}),
            patch.object(horizon, "private_directory", side_effect=lambda path: path),
            patch.object(horizon, "finish", side_effect=lambda _, r, tables: dict(r, tables=tables)),
            patch.object(horizon, "digest", return_value="audit hash"),
            patch.object(horizon, "write_json") as write,
        ):
            a = horizon.run(study, base, "A", first)
            b = horizon.run(study, base, "B", second)
            self.assertEqual(a, b)
            self.assertEqual([c.args[-1] for c in panel.call_args_list], ["A", "B", "B", "A"])
            self.assertEqual([c.args[-1] for c in system.call_args_list], ["A", "B"])
            self.assertEqual([c.args[4] for c in load.call_args_list], ["A", "B"])
            self.assertEqual([c.args[-1] for c in load.call_args_list], [audit["book"]["roots"]] * 2)
            self.assertEqual([c.args for c in write.call_args_list], [
                (first / "replica.json", dict(version="A", audit="audit hash")),
                (second / "replica.json", dict(version="B", audit="audit hash")),
            ])


if __name__ == "__main__":
    unittest.main()
