import copy
from datetime import date
from unittest import TestCase

from scripts.lc_evidence import trade_dates as d


class PublicationTest(TestCase):
    def test_month_boundaries(self):
        self.assertEqual(d.end_of_month("2023-12", 2), date(2024, 2, 29))
        self.assertEqual(d.end_of_month("2025-01", 1), date(2025, 2, 28))
        with self.assertRaises(ValueError):
            d.end_of_month("2025-01", -1)

    def test_joint_release(self):
        c = d.calendar(d.read(d.SRC))
        for y in (2023, 2024, 2025):
            self.assertEqual(c[f"{y - 1}-12"][0], f"{y}-01-20")
            self.assertEqual(c[f"{y}-01"][0], f"{y}-03-20")
            self.assertEqual(c[f"{y}-01"], c[f"{y}-02"])
        self.assertNotIn("2022-11", c)
        row = d.dates("2024-01", [], c, {})
        self.assertEqual(d.mask(row, 1)["cn_schedule"], 0)
        self.assertEqual(d.mask(row, 2)["cn_schedule"], 1)
        self.assertFalse(d.mask(row, 2)["actual_first_release_value_usable"])

    def test_incomplete_publication_history(self):
        events = [{"kind": d.UN_REVISED, "dataset_weight_note": 0, "listed_day": "2022-08-05"}]
        row = d.dates("2022-01", events, {}, {})
        self.assertEqual(d.mask(row, 7)["un_earliest_listed"], 1)
        self.assertIsNone(d.mask(row, 7)["un_labeled_new"])
        self.assertIsNone(d.mask(row, 7)["cn_schedule"])
        late = d.mask(d.dates("2025-09", [], {}, {"2025-09": "2025-10-20"}), 1)
        self.assertEqual(late["secondary_rounded_quantity"], 1)
        self.assertIsNone(late["un_earliest_listed"])
        self.assertFalse(late["actual_first_release_value_usable"])

    def test_linkage(self):
        p = {
            "reporterCode": 156,
            "period": 202407,
            "freqCode": "M",
            "typeCode": "C",
            "datasetCode": 30156202407202100,
        }
        n = {
            **p,
            **d.FIELDS,
            "classificationCode": "H6",
            "publicationDate": "2025-07-04T12:00:20.1123896",
            "publicationDateShort": "2025-07-04",
            "publicationNote": "Specific revision: (net weight)",
        }
        rows = d.get_events({**p, "notes": [n]}, "2024-07", "H6")
        self.assertEqual(rows[0]["dataset_id_text"], "UN-30156202407202100")
        for err in [
            {"publicationDateShort": "2024-07-12"},
            {"currency": "CNY"},
            {"importConvFactor": "7"},
            {"datasetCode": 30156202407202101},
            {"classificationCode": "H5"},
            {"exportValuation": "CIF"},
            {"publicationNote": "Specific revision: other"},
        ]:
            with self.assertRaises(ValueError):
                d.get_events({**p, "notes": [{**n, **err}]}, "2024-07", "H6")
        with self.assertRaises(ValueError):
            d.get_events({**p, "notes": [n, n]}, "2024-07", "H6")

    def test_aggregate_replay(self):
        r = d.verify()
        self.assertEqual(
            r["coverage"]["un_earliest_listed"]["by_horizon"], [0, 0, 0, 1, 15, 39, 50, 56, 60]
        )
        self.assertEqual(r["coverage"]["un_latest_listed"]["by_horizon"], [0, 0, 0, 1, 7, 19, 33, 45, 55])
        self.assertEqual(r["product_window"]["cn_schedule"]["by_horizon"][:3], [0, 24, 26])
        for key, value in [("realtime_backtest", True), ("actual_vintages_verified", 60)]:
            with self.assertRaises(ValueError):
                d.check({**r, key: value})
        x = copy.deepcopy(r)
        x["coverage"]["un_earliest_listed"]["by_horizon"][3] += 1
        with self.assertRaises(ValueError):
            d.check(x)
        x = copy.deepcopy(r)
        x["listed_groups"][0]["months"].append("2025-09")
        with self.assertRaises(ValueError):
            d.check(x)
