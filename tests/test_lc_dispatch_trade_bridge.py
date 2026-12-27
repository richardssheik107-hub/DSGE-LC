import unittest
from decimal import Decimal as D
from unittest.mock import patch

from scripts.lc_evidence import dispatch_trade_bridge as trade


def side(imp, exp, imp_half="0.5", exp_half="0.5"):
    return {"import": trade.Printed(D(imp), D(imp_half)),
            "export": trade.Printed(D(exp), D(exp_half))}


class DispatchTradeBridgeTests(unittest.TestCase):
    def test_consensus_uses_flow_intersections_and_includes_touching_endpoints(self):
        month = trade.Month(side("10", "4"), side("11", "4", "0.5", "0.25"))
        with patch.object(trade, "_load", return_value={"2025-01": month}):
            row = trade.net("archive")["2025-01"]
        self.assertEqual(row, dict(lower=6.25, upper=6.75, main=6.0, check=7.0,
                                   main_half=1.0, check_half=0.75, conflict=False))

    def test_equal_net_can_mask_conflicts_in_both_flows(self):
        month = trade.Month(side("15", "4"), side("19", "8"))
        row = trade._net(month)
        self.assertEqual(month.conflicts, ("import", "export"))
        self.assertEqual((row["main"], row["check"]), (11.0, 11.0))
        self.assertEqual((row["conflict"], row["lower"], row["upper"]), (True, None, None))
        counts = trade._counts([trade._comparison(month)])
        self.assertEqual(counts["compatible"], {"import": 0, "export": 0, "net": 1})
        self.assertEqual(counts["net_overlap_despite_flow_mismatch"], 1)

    def test_conflict_removes_both_adjacent_changes_without_joining_gap(self):
        dates = tuple(trade.s.months(2025, 4))
        months = [trade.Month(side("10", "3"), side("10", "3")),
                  trade.Month(side("14", "3"), side("6", "3")),
                  trade.Month(side("20", "3"), side("20", "3")),
                  trade.Month(side("25", "3"), side("26", "3"))]
        levels = {d: trade._comparison(row) for d, row in zip(dates, months)}
        with patch.object(trade, "PERIODS", dates):
            changes = trade._adjacent(levels)
        self.assertEqual(tuple(changes), dates[1:])
        self.assertEqual([row.affected for row in changes.values()], [True, True, False])
        windows = trade._windows(changes)
        self.assertEqual(windows["affected"], 2)
        self.assertEqual(windows["all_alternatives"]["opposite_resolved_net_direction"], 1)
        self.assertEqual(windows["conflict_excluded"]["compatible"]["net"], 1)
        self.assertEqual(changes[dates[3]].main["net"], trade.Band(D("3"), D("7")))

    def test_level_rounding_agreement_can_coexist_with_no_resolved_change_direction(self):
        before = trade._comparison(trade.Month(side("10", "4"), side("10", "4")))
        after = trade._comparison(trade.Month(side("11", "4"), side("10", "4")))
        counts = trade._counts([trade._change(before, after)])
        self.assertEqual(counts["compatible"]["net"], 1)
        self.assertEqual(counts["same_resolved_net_direction"], 0)

    def test_annual_weight_uses_net_kg_and_preserves_estimation_marker(self):
        base = dict(typeCode="C", freqCode="A", period="2025", reporterCode=156, partnerCode=0,
                    partner2Code=0, cmdCode="283691", motCode=0, customsCode="C00", isAggregate=True)
        rows = [dict(base, flowCode="M", netWgt=1234, isNetWgtEstimated=False),
                dict(base, flowCode="X", netWgt=D("456.5"), isNetWgtEstimated=True)]
        payload = dict(data=rows, count=2, error="")
        values, estimated = trade._annual_rows(payload)
        self.assertEqual(values, {"import": D("1.234"), "export": D("0.4565"), "net": D("0.7775")})
        self.assertEqual(estimated, {"import": False, "export": True})
        rows[0]["freqCode"] = "M"
        with self.assertRaisesRegex(ValueError, "annual Comtrade identity"):
            trade._annual_rows(payload)
