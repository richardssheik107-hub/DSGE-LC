import copy
import unittest
from scripts.lc_evidence import march_quote as mq
from scripts.lc_evidence import march_quote_sources as src


class TestMarchQuote(unittest.TestCase):
    def test_discount_bound_and_integer_ticks(self):
        z = mq.correction(100., 100., .99, 1.)
        self.assertEqual(z["gap"], 1.)
        self.assertEqual(z["futures_ticks"], 1)
        self.assertAlmostEqual(z["both_bp"], 10000/199)
        self.assertEqual(mq.correction(98, 100, .99, 1)["spot_drop"], 0)
        self.assertEqual(mq.correction(150, 100, 1, 1)["futures_ticks"], 1)
        w = mq.correction(100., 100., .99, 1., -5.)
        self.assertAlmostEqual(w["gap"], 5.95)
        x = w["both_bp"]/1.e4
        self.assertAlmostEqual(100*(1-x), .99*(100*(1+x)-5))
        with self.assertRaises(ValueError):
            mq.correction(1., 1., 1., 1., -5.)

    def test_public_price_labels(self):
        text = ("发布时间：2024-03-2809:15:00SMM电池级碳酸锂指数16880元/吨；"
                "电池级碳酸锂1.60-1.75万元/吨，均价1.67万元/吨；"
                "工业级碳酸锂1.52-1.55万元/吨，均价1.54万元/吨")
        r = src.smm(text, "2024-03-28")
        self.assertEqual((r["midpoint"], r["shown"], r["index"]), (16750, 16700, 16880))
        with self.assertRaises(ValueError):
            src.smm(text, "2024-03-29")
        fb = ("现货：28日富宝碳酸锂指数报15678元/吨，持平；电池级碳酸锂报15900元/吨，"
              "持平；电池级碳酸锂长协均价14400元/吨")
        self.assertEqual(src.fubao("2024年3月29日", fb, "2024-03-28", "2024-03-29")["fubao"], 15900)
        with self.assertRaises(ValueError):
            src.fubao("2024年3月29日", fb, "2024-03-27", "2024-03-29")

    def test_snapshot_time_and_liquidity(self):
        def row(time, price, qty, bid, ask):
            return dict(date="2024-03-29 "+time, price=price, vol=qty, amount=price*qty,
                        buy1=bid, sale1=ask, bc1=1, sc1=2)

        data = [row("10:10:00", 300, 3, 200, 300),
                row("11:40:00", 250, 1, 250, 300),
                row("11:40:01", 200, 2, 250, 200),
                row("11:40:01", 150, 0, 200, 250),
                row("14:00:00", 150, 2, 100, 150),
                row("15:00:12", 150, 0, 350, 400)]
        z = src.snapshots(data, "11:40:00", 195)
        self.assertEqual(z["snapshots"], 6)
        self.assertEqual((z["scheduled_last"], z["post_last"], z["late_last"]), (250, 200, 150))
        self.assertEqual((z["post_bid"], z["post_all_bid"]), (100, 200))
        self.assertEqual(z["last_until"], "11:40:01")
        self.assertEqual(z["bid_hits"], 3)
        with self.assertRaises(ValueError):
            src.snapshots(list(reversed(data)), "11:40:00", 195)

    def test_frozen_receipt(self):
        receipt = mq.read(mq.OUT)
        z = mq.validate(receipt)
        self.assertEqual(z["matched_lasts"], 8)
        self.assertEqual((z["bar_same_leg"], z["bar_same_envelope"]), (8, 4))
        issue = z["days"][1]
        self.assertEqual((issue["last_bar"], issue["bar_hits"]), ("09:05:00", 1))
        self.assertLess(issue["last_hit"], "10:00:00")
        self.assertLess(issue["bid_hit"], "10:00:00")
        self.assertEqual([r["gap_CNY_per_ton"]["benchmark_lower"] > 0 for r in z["days"]],
                         [True, True, True, False])
        self.assertEqual([r["gap_CNY_per_ton"]["post_last_lower"] > 0 for r in z["days"]],
                         [False, True, True, False])
        self.assertEqual([r["gap_CNY_per_ton"]["scheduled_last_lower"] > 0 for r in z["days"]],
                         [False, True, False, False])
        wrong = copy.deepcopy(receipt)
        wrong["summary"]["days"][0]["gap_CNY_per_ton"]["benchmark_lower"] += 1
        with self.assertRaises(ValueError):
            mq.validate(wrong)
