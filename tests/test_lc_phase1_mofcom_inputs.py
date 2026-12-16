"""Offline invariants and rejection tests for the public weekly chemical inputs."""

import importlib.util
import unittest
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

LIB = Path(__file__).resolve().parents[1] / "scripts/lc_phase1"
spec = importlib.util.spec_from_file_location("weekly_inputs", LIB / "mofcom_inputs.py")
wk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wk)


class WeeklyInputsTests(unittest.TestCase):
    def test_fridays_and_traceability(self):
        r = wk.verify()
        self.assertEqual([r["first"], r["last"]], ["2022-11-04", "2025-09-26"])
        self.assertEqual(len(wk.checked_registry()), 10)
        self.assertTrue(all(d["first_publication"] is None for d in wk.schedule()))
        self.assertEqual(sum(d["fridays"] for d in wk.schedule()), 152)
        self.assertEqual([len(r["unchanged_week_on_week"][k]) for k in wk.SERIES], [1, 5])

    def test_table_chart_and_change_validation(self):
        start, end = "2024-04-05", "2024-04-19"
        raw = {
            "title": "全国纯碱价格走势",
            "unit": "元/吨",
            "startDate": start,
            "endDate": end,
            "datas": [],
            "table": [],
        }
        for day, level, change, rate in zip(
            wk.calendar(start, end),
            ("120", "119", "119"),
            ("", "-1", "0"),
            ("", "-0.83%", "0%"),
            strict=True,
        ):
            raw["datas"].append({"NAME": "纯碱", "UNIT": "元/吨", "DATA": level, "DATADATE": day})
            raw["table"].append({"date": day, "value": level, "difference": change, "trend": rate})
        self.assertEqual(list(wk.parse(raw, "纯碱", start, end).values()), [120, 119, 119])
        for sub, field, value in [
            ("datas", "UNIT", "美元/吨"),
            ("datas", "DATADATE", start),
            ("datas", "NAME", "烧碱"),
            ("table", "value", "118"),
            ("table", "difference", "1"),
            ("table", "trend", "-0.82%"),
        ]:
            fail = deepcopy(raw)
            fail[sub][1][field] = value
            with self.assertRaises(ValueError):
                wk.parse(fail, "纯碱", start, end)
        raw["datas"].pop()
        raw["table"].pop()
        with self.assertRaises(ValueError):
            wk.parse(raw, "纯碱", start, end)

    def test_monthly_end_and_average_differ(self):
        panel = {k: {t: Decimal(i + 1) for i, t in enumerate(wk.calendar())} for k in wk.SERIES}
        weeks, months = wk.aggregate(panel)
        self.assertEqual((len(weeks), len(months)), (152, 35))
        self.assertEqual((months[0]["ash_mean"], months[0]["ash_last"]), (Decimal("2.5"), 4))
        self.assertEqual((months[1]["acid_mean"], months[1]["acid_last"]), (7, 9))
