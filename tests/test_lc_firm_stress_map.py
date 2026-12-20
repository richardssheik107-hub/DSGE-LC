"""Portable R26 stress-pair checks. No solver, fitted weights or local traces."""
import unittest
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import firm_stress_map as stress


class StressSelection(unittest.TestCase):
    def test_order_numeric_extrema_ties_and_domain(self):
        rows = [
            dict(group="turn", time="11", peak="9e-8"),
            dict(group="single", time="20", peak=""),
            dict(group="turn", time="9", peak="8e-8"),
            dict(group="turn", time="9", peak="1e-7"),
            dict(group="turn", time="13", peak="1e-7"),
            dict(group="stop", time="3", peak=""),
            dict(group="stop", time="12", peak="2e-7"),
        ]
        groups = stress.choose(rows)
        self.assertEqual(list(groups), ["turn", "single", "stop"])
        self.assertIs(groups["turn"]["first"], rows[2])
        self.assertIs(groups["turn"]["worst"], rows[3])
        self.assertIs(groups["single"]["worst"], groups["single"]["first"])
        self.assertIs(groups["stop"]["first"], rows[5])
        self.assertIs(groups["stop"]["worst"], rows[6])
        self.assertEqual(stress.choose([]), {})
        for bad in ("nan", "-1", "inf"):
            with self.assertRaises(ValueError):
                stress.choose([dict(rows[0], peak=bad)])

    def test_euler_is_mean_of_marginals_and_sensitivity_has_opposite_sign(self):
        # beta*(c/c')**gamma is 3.6 or 0.9 with equal probabilities.
        args = (np.array([1., 2.]*8), .9, 2.)
        v = stress.euler(1., 2., *args)
        self.assertAlmostEqual(v["marginal"], 2.25)
        self.assertAlmostEqual(v["value"], -1.25)
        self.assertEqual((v["low"], v["high"]), (1., 2.))
        step = 1e-5
        derivative = (stress.euler(1., 2.+step, *args)["value"] -
                      stress.euler(1., 2.-step, *args)["value"])/(2*step)
        self.assertAlmostEqual(derivative, -v["sensitivity"])
        self.assertAlmostEqual(stress.euler(.95, 2., np.full(16, 2.), .95, 3.)["value"], 0.)

    def test_bond_consumption_discount_curvature_and_branch_support(self):
        for a in [np.ones(15), np.ones(17), np.ones((16, 1)), np.r_[np.ones(15), 0.]]:
            with self.assertRaises(ValueError):
                stress.euler(1., 2., a, .9, 2.)
        for pos in (0, 1, 3, 4):
            args = [1., 2., np.ones(16), .9, 2.]
            args[pos] = -1.
            with self.assertRaises(ValueError):
                stress.euler(*args)

    def test_nonfinite_and_overflow_are_not_valid_consumption(self):
        for bad in (np.nan, np.inf, -np.inf):
            for pos in range(5):
                args = [1., 2., np.ones(16), .9, 2.]
                if pos == 2:
                    args[pos][-1] = bad
                else:
                    args[pos] = bad
                with self.subTest(pos=pos, bad=bad), self.assertRaises(ValueError):
                    stress.euler(*args)
        with self.assertRaises(ValueError):
            stress.euler(1., 1e200, np.ones(16), .9, 2.)

    def test_inspection_uses_owner_one_and_all_successors_of_this_rule(self):
        x = np.array([[1.], [2.]])
        branch = np.arange(16)/100
        def next_states(state, decision):
            return (decision["consumption"][:, 1, None] + branch)[..., None]

        m = SimpleNamespace(ns=1, prob=np.full(16, 1/16), successors=next_states,
                            p=SimpleNamespace(beta=.9, gamma=[4., 2., 5.]))
        for shift in (.5, 1.):
            seen = []
            def policy(states):
                seen.append(states.copy())
                c = states[:, 0]+shift
                return dict(bond_price=np.ones(len(c)), consumption=np.column_stack((c*4, c, c+3)))

            def evaluate(model, f, states):
                self.assertIs(f, policy)
                z = f(states)
                c = states[0, 0]+shift
                error = 1.-sum(.9*(c/(c+s+shift))**2 for s in branch)/16
                return z, [dict(raw={stress.KEY: error}, peak=abs(error), floor=1.,
                                settlement=0., binding=stress.KEY), dict(raw={"message": "stop"})]

            with patch.object(stress.val.rr, "evaluate", side_effect=evaluate):
                detail = stress.inspect(m, policy, x)
            np.testing.assert_array_equal(seen[0], x)
            np.testing.assert_array_equal(seen[1].reshape(2, 16), x+shift+branch)
            self.assertFalse(detail[0]["passed"])
            self.assertAlmostEqual(detail[0]["low"], 1+2*shift)
            self.assertAlmostEqual(detail[0]["high"], 1+2*shift+.15)
            self.assertEqual(detail[1], dict(domain="stop", passed=False))

    def test_reject_nonuniform_probabilities_or_wrong_raw_residual(self):
        def policy(x):
            return dict(consumption=np.ones((len(x), 3)), bond_price=np.ones(len(x)))
        x = np.zeros((1, 1))
        m = SimpleNamespace(ns=1, prob=np.arange(16)/120, p=SimpleNamespace(beta=1., gamma=[2.]*3),
                            successors=lambda x, z: np.zeros((1, 16, 1)))
        bad = dict(raw={stress.KEY: .1}, peak=.1, floor=1., settlement=0., binding=stress.KEY)
        with patch.object(stress.val.rr, "evaluate", return_value=(policy(x), [bad])):
            with self.assertRaisesRegex(ValueError, "Branches"):
                stress.inspect(m, policy, x)
            m.prob = np.array([1/16])
            with self.assertRaisesRegex(ValueError, "Branches"):
                stress.inspect(m, policy, x)
            m.prob = np.full(16, 1/16)
            with self.assertRaises(ValueError):
                stress.inspect(m, policy, x)


class PairedRecords(unittest.TestCase):
    def setUp(self):
        def record(gap):
            score = stress.euler(.95+gap, 1., np.ones(16), .95, 2.)
            return dict(**score, passed=gap == 0, peak=abs(score["value"]),
                        reason=stress.KEY, margin=.5, settlement=0.)
        pairs = [dict(group="switch", type=k, t=t, parent=record(0.), frozen=record(gap))
                 for k, t, gap in [("first", 7, 2.e-8), ("worst", 11, 5.e-8)]]
        self.data = dict(plan=stress.PLAN, groups=["switch"], pairs=pairs, parent="a"*64,
                         corrected="b"*64, failure_table="c"*64)
        self.previous = dict(groups=dict(regular=dict(failed=0), switch=dict(
            failed=2, first_time=7, maximum={stress.KEY: pairs[1]["frozen"]["peak"]})),
            weights="b"*64, local_sha256={"failures.csv": "c"*64})

        self.group = dict(months=20, reasons={stress.KEY: 2}, first={"cause": stress.KEY})
        self.audit = dict(weights="b"*64, original="a"*64, groups={"switch": self.group})

    def check(self, data):
        def read(path):
            return {stress.source.OUT: self.previous, stress.val.OUT: self.audit}[path]
        # Stand in for the prerequisite signed run, keep all paired checks live.
        with (patch.object(stress, "check_hashes"), patch.object(stress, "read", side_effect=read),
              patch.object(stress.source, "validate", side_effect=lambda x: x)):
            return stress.validate(data)

    def test_coverage_order_time_and_failure_evidence(self):
        self.check(self.data)
        for field, value in [("group", "regular"), ("type", "worst"), ("t", 8)]:
            data = deepcopy(self.data)
            data["pairs"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.check(data)
        for field, value in [("passed", True), ("peak", 1e-8), ("value", .1)]:
            data = deepcopy(self.data)
            data["pairs"][0]["frozen"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.check(data)
        with self.assertRaises(ValueError):
            self.check(dict(self.data, pairs=self.data["pairs"][:1]))

    def test_provenance_and_jointly_shifted_euler_values(self):
        for key in ("corrected", "parent", "failure_table"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(dict(self.data, **{key: "e"*64}))
        for time in (2, 20):
            data = deepcopy(self.data)
            data["pairs"][1]["t"] = time
            with self.assertRaises(ValueError):
                self.check(data)
        data = deepcopy(self.data)
        data["pairs"][1]["frozen"] = data["pairs"][0]["frozen"]
        with self.assertRaises(ValueError):
            self.check(data)
        # A common offset cancels in the paired difference but breaks both identities.
        data = deepcopy(self.data)
        for policy in ("parent", "frozen"):
            data["pairs"][1][policy]["value"] -= 1.e-9
            data["pairs"][1][policy]["peak"] = max(2.e-9, data["pairs"][1][policy]["peak"])
        with self.assertRaises(ValueError):
            self.check(data)

    def test_preserve_true_domain_stops_and_reject_reclassification(self):
        stop = dict(domain="invalid stock", passed=False)
        row = dict(raw=json.dumps({"message": "invalid stock"}), reason="domain", peak="")
        stress.witness(row, stop)
        frozen = self.data["pairs"][0]["frozen"]
        numeric = dict(raw=json.dumps({stress.KEY: frozen["value"]}), reason=stress.KEY,
                       peak=str(frozen["peak"]))
        stress.witness(numeric, frozen)
        for record, replay in [(row, frozen), (numeric, stop), (row, dict(stop, domain="different"))]:
            with self.assertRaises(ValueError):
                stress.witness(record, replay)
        data = deepcopy(self.data)
        data["pairs"][0]["frozen"] = stop
        self.group.update(first=dict(cause="domain"), reasons={"domain": 1, stress.KEY: 1})
        self.check(data)
        data["pairs"][1]["frozen"] = stop
        with self.assertRaises(ValueError):
            self.check(data)
        self.previous["groups"]["switch"]["maximum"] = {}
        self.group["reasons"] = {"domain": 2}
        self.check(data)

    def test_soft_failure_can_have_a_lower_peak_than_a_passing_node(self):
        for cause in ("margin", "settlement"):
            data = deepcopy(self.data)
            self.group.update(first=dict(cause=cause), reasons={cause: 2})
            self.previous["groups"]["switch"]["maximum"] = {stress.KEY: 8.e-9}
            for pair in data["pairs"]:
                d = dict(pair["parent"], passed=False, peak=4.e-12)
                if cause == "margin":
                    d["margin"] = 0.
                else:
                    d.update(reason="settlement", settlement=4.e-12)
                pair["frozen"] = d
            self.check(data)


if __name__ == "__main__":
    unittest.main()
