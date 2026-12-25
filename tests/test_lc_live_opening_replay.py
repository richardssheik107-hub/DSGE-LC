"""#398 portable clocks, support and weighting tests. No market files required."""
from itertools import product
from types import SimpleNamespace as Bag
import unittest

import numpy as np

from scripts.lc_evidence import live_opening_replay as r


def panel():
    return [dict(month=m, spot=10.+j, cpi=2.+j/10., close1=10.5+j, U=12.+3*j, q=5.+j,
                 material_622=.02*j, composite=-.01*j) for j, m in enumerate(r.DATES[1:])]


class OpeningReplayTests(unittest.TestCase):
    def test_no_terminal_and_same_starts(self):
        self.assertEqual(r.horizons(4), [3])
        self.assertEqual(r.horizons(5), [3, 4])
        with self.assertRaises(ValueError):
            r.horizons(3)
        z = panel()
        for h, first, aligned, last in ((3, "2024-07", "2024-08", "2025-08"),
                                        (4, "2024-08", "2024-09", "2025-09")):
            clock = r.clock(z, h)
            d = clock["dates"]
            self.assertEqual(len(d), 14)
            self.assertEqual((d[0]["root"], d[0]["start"], d[0]["end"], d[0]["aligned"]),
                             ("2024-04", "2024-05", first, 0))
            self.assertEqual((d[1]["root"], d[1]["start"], d[1]["end"], d[1]["aligned"]),
                             ("2024-05", "2024-06", aligned, 1))
            self.assertEqual(d[-1]["end"], last)
            for j, row in enumerate(d):
                b, a = z[j+h-1], z[j+h-2]
                self.assertEqual((row["before"], row["end"]), (a["month"], b["month"]))
                self.assertEqual(clock["signals"][j, -1, 0], b["material_622"])
                self.assertAlmostEqual(clock["cover"][j], b["U"]/b["q"])
                np.testing.assert_allclose(clock["actual"][j], np.log([
                    b["spot"]/b["cpi"]*a["cpi"]/a["spot"], b["q"]/a["q"],
                    b["U"]/a["U"], b["close1"]/b["spot"]]), atol=1.e-14, rtol=0.)
        bad = z.copy()
        bad[3] = bad[4]
        with self.assertRaises(ValueError):
            r.clock(bad, 3)

    def test_prefix_weights(self):
        rng = np.random.default_rng(732)
        for h in (3, 4):
            history = rng.normal(size=(8**h, h, 2))*.04
            blocks = r.clock(panel(), h)["signals"]
            sd = [.17, .08]
            w = r.weights(history, blocks, sd, "both")
            delta = (history-blocks[1])/sd
            raw = np.exp(-.5*((delta[:, 2:, 0]**2).sum(1)+(delta[:, :, 1]**2).sum(1)))
            np.testing.assert_allclose(w[1], raw/raw.sum(), atol=1.e-14, rtol=0.)
            alt = blocks.copy()
            alt[:, :2, 0] += 30.
            np.testing.assert_array_equal(w, r.weights(history, alt, sd, "both"))
            alt[:, 0, 1] -= .02
            self.assertGreater(abs(w-r.weights(history, alt, sd, "both")).max(), 1.e-8)
            np.testing.assert_array_equal(r.weights(history, blocks, sd, "prior"),
                                          np.full_like(w, 1./8**h))
            self.assertTrue((w > 0).all())

    def test_histories_do_not_cross_resets(self):
        signs = np.asarray(list(product((-1., 1.), repeat=4)))
        t = Bag(m=Bag(eps=signs, primitive=[.2, .14], c0=Bag(q=3.)))
        seq = np.asarray(list(product(range(8), repeat=3)))
        x, goods = [np.zeros((1, 2))], []
        for j in range(4):
            a = np.arange(8**j)+1.
            goods.append(dict(physical=a+10., q=a+20., inv=a-1., spot=a+2., forward=a+3.))
            if j == 3:
                break
            raw = signs[1::2, :2][seq[::8**(2-j), :j+1]]*[.2, .14]
            shock = raw[:, -1].copy()
            shock[:, 0] = raw[:, -1, 0]*.25
            if j >= 1:
                shock[:, 0] += .5*raw[:, -2, 0]
            if j >= 2:
                shock[:, 0] += .25*raw[:, -3, 0]
            x.append(np.repeat(x[-1], 8, axis=0)*[.8, .75]+shock)
        sample = r.histories(t, x, goods, 3)
        for i in (0, 7, 8, 10, 511):
            expected = [goods[3][key][i]/goods[2][key][i//8] for key in ("spot", "q", "physical")]
            expected.append(goods[3]["forward"][i]/goods[3]["spot"][i])
            np.testing.assert_allclose(sample["changes"][i], np.log(expected))
        with self.assertRaises(ValueError):
            r.histories(t, x, goods, 4)

    def test_cover_and_zero_benchmark(self):
        h, n = 3, 512
        truth = r.clock(panel(), h)
        # Averaging individual ratios gives 2. The ratio of the means is 2.5.
        q = np.tile([1., 3.], n//2)
        ratio = np.tile([1., 3.], n//2)
        levels = np.column_stack([q, q*ratio, q*0.])
        predictions = np.zeros((n, 4))
        predictions[:, 1] = .9
        sample = dict(paths=np.zeros((n, h, 2)), cover=ratio, levels=levels,
                      zero=np.ones(n, dtype=bool), changes=predictions)
        score, local = r.scores(truth, sample, [1., 1.], "prior", dict(h=h))
        self.assertEqual(score["cover"]["mean"], 2.)
        self.assertEqual(score["units"][1]/score["units"][0], 2.5)
        self.assertAlmostEqual(score["without_q"], 1.)
        self.assertGreater(score["joint"], 1.)
        self.assertEqual(score["cover"]["outside"], 0)
        self.assertEqual(sum(a["aligned"] for a in local), 1)
        self.assertAlmostEqual(np.mean([v["joint"]**2 for v in local]), score["joint"]**2)
        self.assertNotIn("actual", score)
        self.assertNotIn("end", score)
        self.assertNotIn("target_cover", score["cover"])
        sample["cover"] = ratio*.1
        score, _ = r.scores(truth, sample, [1., 1.], "both", dict(h=h))
        self.assertEqual(score["cover"]["fraction"], 1.)
        self.assertEqual(score["cover"]["above"], 14)

    def test_no_rejected_or_intermediate_trial(self):
        marks = {k: i+.5 for i, k in enumerate(r.op.P["cases"])}
        first, second, third, fourth = list(marks)
        good = dict(tag=first, opening=marks[first], accepted=True, independent=True,
                    path=[{}]*5, solution="synthetic", source="synthetic")
        run = dict(depth=4, reached=1, trials=[
            dict(tag="intermediate", accepted=True), dict(tag=first, accepted=False),
            good, dict(tag=second, accepted=False)])
        used, dropped = r.accepted(run, marks)
        self.assertEqual(used, [(2, good)])
        self.assertEqual(dropped, [dict(tag=second, reason="rejected"),
                                   dict(tag=third, reason="unreached"),
                                   dict(tag=fourth, reason="unreached")])
        good["independent"] = False
        with self.assertRaises(ValueError):
            r.accepted(run, marks)

    def test_low_fourth_decision_is_same_solution_and_role(self):
        trials = r.old.validate(r.read(r.old.OUT))["trials"]
        row = next(a for a in trials if a["profile"] == "original" and a["passed"])
        key = {k: row[k] for k in ("mode", "term", "solution")}
        summary = dict(role="both", **row["central"]["both"])
        r.reference391(trials, key, summary)
        with self.assertRaises(ValueError):
            r.reference391(trials, dict(key, solution="wrong"), summary)
        with self.assertRaises(AssertionError):
            r.reference391(trials, key, dict(summary, joint=summary["joint"]+1.e-3))


if __name__ == "__main__":
    unittest.main()
