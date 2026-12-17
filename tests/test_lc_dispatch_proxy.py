"""Synthetic boundary cases for the private supplement comparison."""
from copy import deepcopy
from math import log
from unittest import TestCase

from scripts.lc_evidence.dispatch_proxy import _daily, _growth, _pairs, _versions


def source(day, name, sc, mica):
    return dict(day=day, source=name, sc_cost=str(sc), low_mica_cost=str(mica), high_mica_cost="62")


def point(day, name, kept, sc, mica):
    return dict(day=day, sources=name, kept_cost_only=str(kept), publications=str(len(name.split("|"))),
                sc_cost=str(sc) if kept else "", low_mica_cost=str(mica) if kept else "",
                high_mica_cost="62" if kept else "")


def level(month, th=100):
    return dict(month=month, cpi=1.0, matched_days=2, th=th, book=100, spot=110, ore=75,
                five_ore_reweighted=90, full_book=100, full_spot=110, full_ore=75, full_five=90,
                th_min=th, th_max=th, all_local_dates=True, in_common_17=True)


class ProxyAuditTests(TestCase):
    def test_filter_is_on_all_routes_not_selected_route(self):
        day = "2024-05-06"
        raw = [source(day,"A",100,80), source(day,"B",100,82)]
        ref = point(day, "A|B", False, 100, 80)
        row = _versions(raw,[ref])[day]
        self.assertFalse(row["stable"])
        self.assertTrue(row["sc_agree"])
        with self.assertRaises(ValueError):
            _versions(raw,[point(day,"A|B",True,100,80)])
        with self.assertRaises(ValueError):
            _versions(raw[:1]*2,[point(day, "A|A",False,100,80)])

    def test_missing_market_never_uses_neighbour(self):
        day, next_day = "2024-05-06", "2024-05-07"
        raw = [source(day,"A",100,80), source(next_day,"A",105,80)]
        frozen = [point(day,"A",True,100,80), point(next_day,"A",True,105,80)]
        quotes = {day:dict(P="95", sc_cost="90", sc6_usd="10", cny_per_usd="7", sc6_cny="70")}
        x,y = _daily(_versions(raw,frozen), quotes, 2)
        self.assertEqual((x["opposite"], x["ore"]), (True,140))
        self.assertFalse(y["matched"])
        self.assertIsNone(y["opposite"])
        self.assertIsNone(y["spot"])

    def test_strict_flip_and_version_bounds(self):
        day = "2024-05-06"
        raw = [source(day,"A",95,80), source(day,"B",100,80)]
        quotes = {day:dict(P="95", sc_cost="90", sc6_usd="10", cny_per_usd="7", sc6_cny="70")}
        x, = _daily(_versions(raw,[point(day,"A|B",False,0,0)]), quotes, 1)
        self.assertFalse(x["matched"])
        self.assertIsNone(x["opposite"])
        self.assertFalse(x["opposite_every_version"])
        self.assertTrue(x["opposite_some_version"])

    def test_no_bridge_or_stale_endpoint(self):
        x,y,z = level("2024-01"), level("2024-02"), level("2024-03")
        self.assertEqual(_pairs([x,z]), [])
        y["matched_days"] = 0
        self.assertEqual(_pairs([x,y,z]), [])
        y["matched_days"] = 2
        y["full_five"] = None
        self.assertEqual(_pairs([x,y,z]), [])

    def test_full_calendar_identity_and_growth(self):
        x,y = level("2024-01"), level("2024-02",108)
        y["cpi"] = 1.02
        y["five_ore_reweighted"] = 92
        with self.assertRaises(ValueError):
            _pairs([x, y])
        altered = deepcopy(y)
        altered.update(all_local_dates=False, th_min=93, th_max=119)
        row, = _pairs([x, altered])
        self.assertAlmostEqual(row["th"], 100*log(1.08/1.02))
        self.assertFalse(row["same_with_versions"])
        self.assertAlmostEqual(row["th_minus_full_five"], row["ore_calendar"] + row["remaining_gap"])
        self.assertAlmostEqual(row["envelope_high"], 100*log(1.19/1.02))
        with self.assertRaises(ValueError):
            _growth(0, 1, 1)
