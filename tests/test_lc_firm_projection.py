"""Portable R26 projection and audit checks. No fitted policy or private archive."""
import io
import json
import unittest
from collections import Counter
from itertools import product
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from scripts.lc_evidence import firm_projection as fp
from scripts.lc_evidence import firm_recount as recount
from scripts.lc_evidence import firm_validation as audit


def sparse_powers(degree):
    # Small synthetic numerator tables with monomials z_i**degree.
    ids = np.arange(17)
    def part(k):
        return np.repeat(ids[:, None], k, axis=1), ids
    return part(degree // 2), part(degree - degree // 2)


class Projection(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(173)
        self.z = self.rng.uniform(-.6, .6, (18, 17))
        self.z[:, -1] = 1
        self.tables = self.rng.normal(0, .03, (4, 21, 17))
        self.parent = SimpleNamespace(rational=True, tables=self.tables,
                                      price_only=self.tables[0, [4, 8, 9, 10]])
        self.w = self.rng.normal(0, .002, fp.SIZE)
        self.start_join = patch.object(fp.rat.jets, "joined", side_effect=sparse_powers)
        self.start_join.start()
        self.addCleanup(self.start_join.stop)

    def test_zero_correction_price_slice_and_frozen_weights(self):
        base = fp.rat.Frozen.evaluate(self.parent, self.z)
        np.testing.assert_allclose(fp.Corrected(self.parent, self.w * 0).evaluate(self.z), base)
        policy = fp.Corrected(self.parent, self.w)
        full = policy.evaluate(self.z)
        self.w.fill(0)
        np.testing.assert_allclose(policy.evaluate(self.z, True), full[:, 4:5], atol=1e-14)
        np.testing.assert_array_equal(policy.evaluate(self.z), full)
        self.assertGreater(abs(full[:, 4] - base[:, 4]).max(), 1e-6)
        for part in (policy.common, policy.pairs, policy.producer, policy.finance):
            self.assertFalse(part.flags.writeable)

    def test_invalid_inputs_rejected(self):
        for w in (self.w[:-1], np.full(fp.SIZE, np.nan)):
            with self.assertRaises(ValueError):
                fp.Corrected(self.parent, w)
        self.tables[0, 8] = 0
        self.tables[0, 8, -1] = -1
        self.parent.price_only = self.tables[0, [4, 8, 9, 10]]
        for price_only in (False, True):
            with self.assertRaisesRegex(ValueError, "denominator"):
                fp.Corrected(self.parent, self.w).evaluate(self.z, price_only)

    def test_each_basis_block_matches_direct_action_changes(self):
        # Independent state-local sensitivities at today and eight paired children.
        self.assertEqual(fp.BASIS, (2856, 408, 2040, 680))
        levels = 1 + (self.z ** 7) @ self.tables[0, [8, 9, 10]].T
        d = self.rng.normal(size=(2, 21, 9, 21))
        J = fp.matrix(d, self.z.reshape(2, 9, 17), levels.reshape(2, 9, 3))
        self.assertEqual(J.shape, (42, 5984))
        base = fp.rat.Frozen.evaluate(self.parent, self.z)
        start = 0
        for size in fp.BASIS:
            w = np.zeros_like(self.w)
            w[start:start + size] = self.w[start:start + size]
            delta = fp.Corrected(self.parent, w).evaluate(self.z) - base
            actual = np.einsum("nevj,nvj->ne", d, delta.reshape(2, 9, 21))
            self.assertGreater(abs(actual).max(), 1e-8)
            np.testing.assert_allclose(J @ w, actual.ravel(), rtol=1e-11, atol=1e-14)
            start += size

    def test_same_policy_for_present_and_all_sixteen_branches(self):
        x = np.array([[1., 2.], [3., 4.]])
        child = x[:, None, :] + np.arange(16)[None, :, None]
        def conditions(state, now, future, *, scaled):
            self.assertFalse(scaled)
            np.testing.assert_array_equal(now["q"], x[:, 0] ** 2)
            np.testing.assert_array_equal(future["q"], child[:, :, 0] ** 2)
            np.testing.assert_array_equal(future["h"], -child)
            return future["q"].mean(axis=1) - now["q"]
        f = MagicMock(side_effect=lambda s: {"q": s[:, 0] ** 2, "h": -s})
        f.m = SimpleNamespace(ns=2, nu=1, successors=lambda s, a: child, conditions=conditions)
        self.assertEqual(fp.jac.raw(f, x).shape, (2, 1))
        self.assertEqual(f.call_count, 2)


class ToyModel:
    """A deterministic physical ledger. First four coordinates carry sign IDs."""
    eps = np.array(list(product((-1, 1), repeat=4)))
    prob = np.full(16, 1 / 16)
    p = SimpleNamespace(shock_scales=np.ones(4))
    base = np.zeros(20)
    base[[4, 5, 17, 18, 19]] = [2, 1, 1, 1, 1]
    e, tau, late, loss = .25, .5, .5, 1.

    def successors(self, x, policy):
        nxt = np.repeat(x[:, None, :], 16, axis=1)
        nxt[:, :, :4] = self.eps
        nxt[:, :, 6] += 1
        nxt[:, :, 18] = 1
        return nxt


def residual(error=0., clearing=0., floor=1.):
    raw = {"goods": error, "settlement": clearing, "E38.final_resources_redundant_audit": 0.}
    name = max(raw, key=lambda k: abs(raw[k]))
    return dict(peak=abs(raw[name]), binding=name, floor=floor, inventory=1.,
                settlement=clearing, resource=0., raw=raw)


def toy_evaluate(m, policy, x):
    values = dict(q=2., planned=1., c=1., due=1., inv=1., own=1.5, toll=.5,
                  client=.125, earmarked=.125, physical=1.25)
    z = {k: np.full(len(x), values.get(k, 0.)) for k in audit.rr.FIELDS}
    records = []
    for row in x:
        if row[6] == 1 and np.array_equal(row[:4], m.eps[3]):
            records.append(residual(-2e-8, 3e-12))
        elif row[6] == 1 and np.array_equal(row[:4], m.eps[9]):
            records.append(dict(peak=None, binding="domain", floor=None, inventory=None,
                                settlement=None, resource=None, raw={"message": "stop"}))
        else:
            records.append(residual())
    return z, records


class Audit(unittest.TestCase):
    def test_training_and_development_counts(self):
        m = ToyModel()
        constant = {(i, t): m.base for i in range(8) for t in range(69)}
        count = Counter()
        for label, x in fp.nodes.additional(m, lambda _: None, constant):
            count[label] += len(x)
        self.assertEqual(count, dict(one=512, two=1536, release=2400, turn=960))
        probes = np.vstack(list(fp.nodes.probes(m, lambda _: None)))
        self.assertEqual(probes.shape, (192, 20))
        np.testing.assert_array_equal(probes[:, 6], np.repeat([15, 29, 30, 33, 51, 52, 60, 68], 24))

    def test_declared_scenarios_and_shared_random_numbers(self):
        # Replace the prior grid solve with 40 known unique tapes and one overlap.
        prior = np.zeros((40, 69), dtype=int)
        prior[:, :2] = np.array(divmod(np.arange(40), 16)).T
        with patch.object(audit.rr, "fixed_tapes", return_value=[("stress", 1, prior[:31])]), \
             patch.object(audit.ref.wr, "new_tapes", return_value=[("persistent", 1, prior[30:])]):
            groups = {name: (initial, tape) for name, initial, tape in audit.tapes()}
        np.testing.assert_array_equal(groups["old_pressure"][1], prior)
        for initial in (0, 1, 1.5):
            b, tape = groups["new_" + str(initial)]
            self.assertEqual(b, initial)
            np.testing.assert_array_equal(tape, groups["new_1"][1])
        triple = groups["triples"][1]
        self.assertEqual(triple.shape, (512, 69))
        self.assertEqual(set(map(tuple, triple[:, ::23])), set(product(range(1, 16, 2), repeat=3)))
        np.testing.assert_array_equal(triple, np.repeat(triple[:, ::23], 23, axis=1))
        prefixes = [list(range(512))]
        counts = []
        for t in range(69):
            _, prefixes = audit.branches(prefixes, triple, t)
            counts.append(len(prefixes))
        self.assertEqual(counts, [8] * 23 + [64] * 23 + [512] * 23)

    def test_tolerances_and_falsely_labelled_pass(self):
        for row, reason in [(residual(-1e-8, 1e-12), ""), (residual(floor=0.), "margin"),
                            (residual(0., 1.01e-12), "settlement"), (residual(-1.01e-8), "goods")]:
            csv_row = {k: str(v) for k, v in audit.packed(row).items()}
            self.assertEqual(recount.decision(csv_row)[0], reason)
            with self.assertRaises(ValueError):
                recount.decision({**csv_row, "valid": str(bool(reason))})

    def test_complete_prefix_identity_and_invalid_assignments(self):
        tape = np.array([[1, 3], [1, 3], [5, 3]])
        self.assertEqual(audit.branches([[0, 1], [2]], tape, 1)[1], [[0, 1], [2]])
        for ids in ([0, 0], [0, 2], [3], []):
            with self.assertRaises(ValueError):
                recount.partition(tape, 1, ids, range(3))

    def test_recount_keeps_excess_and_stops_only_domain_descendants(self):
        m = ToyModel()
        tape = np.array([[1, 3, 5], [1, 3, 7], [1, 9, 5], [3, 7, 5]])
        stream = io.StringIO()
        with patch.object(audit.rr, "evaluate", side_effect=toy_evaluate):
            stat = audit.follow(m, None, "toy", 1.5, tape, audit.Archive(stream))
        self.assertEqual((stat["requested"], stat["attempted"], stat["passed"]), (12, 11, 8))
        self.assertEqual((stat["distinct"], stat["failed_distinct"]), (8, 2))
        self.assertEqual(stat["failed_paths"], [0, 1, 2])
        self.assertEqual(stat["domain_paths"], [2])
        self.assertEqual(stat["reasons"], {"goods": 2, "domain": 1})
        ids = [dict(initial=1.5, path=i, tape=json.dumps(s.tolist())) for i, s in enumerate(tape)]
        folder = MagicMock()
        stream.seek(0)
        folder.__truediv__.return_value.open.return_value = stream
        failures = []
        with patch.object(recount, "rows", return_value=ids), patch.object(recount, "digest", return_value="toy"):
            result = recount.trace(m, folder, "toy", 1.5, tape,
                                   dict(stat, sequence="ids", sha256="toy"), failures)
        self.assertEqual(result["first_time"], 1)
        self.assertEqual(result["prefix_reuse"], 3)
        self.assertEqual(result["bridge"], 0.)
        self.assertEqual(result["all_excess"], {"goods": 2, "settlement": 2})
        self.assertEqual(result["excess_nodes"], {"goods": 1, "settlement": 1})
        self.assertEqual([json.loads(f["prefix"]) for f in failures], [[1, 3], [1, 9]])


if __name__ == "__main__":
    unittest.main()
