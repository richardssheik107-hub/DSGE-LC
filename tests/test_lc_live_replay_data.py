"""Synthetic pre/post, units, maturity and vintage checks for section 390."""
from math import log
import unittest

import numpy as np

from scripts.lc_evidence import live_replay_data as data
from scripts.lc_evidence.record import ROOT, check_hashes, months, read


def archive():
    demand, cost = [], []
    for field in data.FIELDS:
        pre = data.training(field)
        for j, month in enumerate(pre[1:]+data.WINDOW):
            before = str(int(j < len(pre)-1))
            if field == "composite":
                cost.append(dict(month=month, field=field, train=before, innovation=str(-j)))
            else:
                demand.append(dict(month=month, name=field, mode="calendar", start=pre[0],
                                   pre=before, residual=str(j)))
    return demand, cost


def synthetic_levels():
    contracts = months("2024-06", "2025-11")
    rows = []
    for j, t in enumerate(data.WINDOW):
        row = dict.fromkeys(data.MARKET, "1")
        row.update(month=t, rank="10", day=t+"-13", label=t+"-25", T="2", A="3",
                   code1="LC"+contracts[j][2:].replace("-", ""),
                   code2="LC"+contracts[j+1][2:].replace("-", ""))
        rows.append(row)
    return rows


class ExPostData(unittest.TestCase):
    def test_calendar_qr_and_actual_lag(self):
        pre = data.training("battery")
        dates = pre+data.WINDOW
        n = len(pre)
        y = np.asarray([7+.3*i+(int(t[-2:]) % 4) for i, t in enumerate(dates)])
        train, _ = data.filter_signal(y, dates, n, .8, True)
        np.testing.assert_allclose(train, 0., atol=1e-12)
        y[n] += .2
        e, _ = data.filter_signal(y, dates, n, .8, True)
        reference = np.zeros(len(e))
        reference[n-1:n+1] = [.2, -.16]
        np.testing.assert_allclose(e, reference, atol=1e-12)
        with self.assertRaises(ValueError):
            data.filter_signal(y, dates[:n]+dates[n+1:], n, .8, True)

    def test_costs_in_levels_and_prior_mean(self):
        p = dict(cost_spodumene_cny_t=91., cost_lepidolite_cny_t=7., cpi=2.)
        self.assertAlmostEqual(data.cost_level(p, [2., 1.]), log(31.5))
        pre = data.training("composite")
        n = len(pre)
        y = [1.]*n+[2.]*17
        residuals, raw = data.filter_signal(y, pre+data.WINDOW, n, .75, False)
        self.assertAlmostEqual(raw[n-1], 1.25)
        self.assertAlmostEqual(residuals[n-1], 1.)
        np.testing.assert_allclose(residuals[n:], .25, atol=1e-14)

    def test_units_and_levels(self):
        x = dict(lfp=10., n622=5., plfp=4., p622=16., total=62., days=31,
                 lfpgwh=6., ncmgwh=3., blfp=3., bncm=2.)
        self.assertAlmostEqual(data.demand_level(x, "material_622"), log(2.)+1.5*log(.25))
        self.assertAlmostEqual(data.demand_level(x, "battery"), log(2.)+1.5*log(1.5))
        self.assertAlmostEqual(data.demand_level(x, "total_install"), log(2.))
        self.assertEqual(data.beyond([-1, 1, 1, -1, 1.01, -1.01], 2), 2)

    def test_no_missing_duplicate_or_wrong_profile(self):
        demand, cost = archive()
        with self.assertRaises(ValueError):
            data.residuals(demand[1:], cost)
        with self.assertRaises(ValueError):
            data.residuals(demand, cost+cost[-1:])
        with self.assertRaises(ValueError):
            data.residuals(demand, cost[:-1]+[dict(cost[-1], train="1")])
        wrong = dict(demand[-1], mode="condition", residual="99")
        series = data.residuals(demand+[wrong], cost)
        self.assertEqual(series["total_install"][data.WINDOW[-1]], 67.)
        with self.assertRaises(ValueError):
            data.residuals(demand[:-1]+[dict(demand[-1], residual="nan")], cost)

    def test_same_stamp_and_adjacent_legs(self):
        series = data.residuals(*archive())
        levels = synthetic_levels()
        output = data.combine(levels, series)
        self.assertEqual((len(output), len(output[0])), (17, 30))
        self.assertEqual(list(output[0]), data.MARKET+list(data.FIELDS))
        self.assertEqual([output[0][k] for k in data.FIELDS], [51., 51., 24., 51., -17.])
        for updates in (dict(label="2024-05-12"), dict(rank="9"), dict(code2="LC2501"), dict(D="0")):
            with self.assertRaises(ValueError):
                data.combine([dict(levels[0], **updates)]+levels[1:], series)

    def test_prior_and_replay_certificates(self):
        for key in data.CERT:
            self.assertIn("local_sha256", data.certificate(key))
        r = read(data.OUT)
        check_hashes(r, [ROOT/k for k in r["sha256_lf"]])
        self.assertTrue(r["replay_only"])
        self.assertEqual(r["rows"], 17)
        self.assertEqual(r["fields"], data.MARKET+list(data.FIELDS))
        self.assertEqual(set(r["profiles"]), set(data.FIELDS))
        self.assertLessEqual(r["market_error"], data.P["max_abs_error"])
        for k, diagnostics in r["profiles"].items():
            self.assertLessEqual(diagnostics["max_error"], data.P["max_abs_error"])
            self.assertEqual(diagnostics["pre_levels"], len(data.training(k)))
            self.assertEqual(diagnostics["late"], 17)
        self.assertTrue(all(v["later_than_quote"] == 17 for v in r["clock"].values()))


if __name__ == "__main__":
    unittest.main()
