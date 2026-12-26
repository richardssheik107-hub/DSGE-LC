"""Synthetic #515 tests and an optional read-only #441 archive control."""

from hashlib import file_digest
import json
import os
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import delivery_signed_contrast as contrast


STUDY = os.environ.get("LC_SIGNED_CONTRAST_PRIVATE_STUDY")


class Toy:
    def allocation(self, x, v):
        return {name: np.exp(v[:, j]) for j, name in enumerate(contrast.LEVELS)}

    def move(self, x, allocation):
        result = np.repeat(x[:, None, :], 8, axis=1)
        result[:, :, 0] = 8 * result[:, :, 0] + np.arange(8)
        return result


def tree(t, depth):
    states = [np.zeros((1, 27))]
    states[0][0, 3] = 1.0
    controls = [np.zeros((8**j, 32)) for j in range(depth + 1)]
    for _ in range(depth):
        states.append(t.move(states[-1], {}).reshape(-1, 27))
    return states, controls


class DeliverySignedContrast(unittest.TestCase):
    def test_same_path_reversals_dead_zone_and_unrounded_coordinates(self):
        t = Toy()
        x4, v4 = tree(t, 4)
        x5, v5 = tree(t, 5)
        v4[0][0, 1] = v5[0][0, 1] = .5
        v4[1][:, 0] = [-.02, -.02, .02, .02, 0, 0, -1e-12, .02]
        v5[1][:, 0] = [.03, -.03, -.04, 0, .02, 0, 1e-12, .025]
        for controls, route_output, route_capacity in ((v4, .02, .005), (v5, .03, .02)):
            controls[1][:, 1] = controls[1][:, 0] + .15
            controls[1][:, 2:8] = [.06, -.09, route_output, 0, route_capacity, 0]
        report = contrast.compare(t, x4, v4, x5, v5, 0)
        self.assertEqual(report["paths"], [[n] for n in range(8)])
        self.assertEqual(report["statistics"]["spot"]["flips"], 2)
        self.assertEqual(report["statistics"]["spot"]["positive_to_negative"], 1)
        self.assertEqual(report["statistics"]["spot"]["negative_to_positive"], 1)
        self.assertEqual(report["statistics"]["spot"]["near_zero"],
                         dict(d4=3, d5=3, both=2, enters=1, leaves=1))
        self.assertAlmostEqual(report["statistics"]["spot"]["max_abs_delta"], .06)
        self.assertIsNone(report["global_error_bound"])
        self.assertEqual(report["dead_zone"], 1e-10)
        self.assertEqual(tuple(report["columns"]), contrast.COLUMNS)
        tail = np.asarray(report["vectors"]["d4"])[:, 1:]
        expected = np.tile([.06, -.09, .15, .02, .005, .015], (8, 1))
        np.testing.assert_allclose(tail, expected, atol=1e-15, rtol=0)
        self.assertNotEqual(report["vectors"]["d4"][6][0], 0.0)
        self.assertNotEqual(report["vectors"]["d5"][6][0], 0.0)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_delayed_layer_matches_each_child_to_its_own_parent(self):
        t = Toy()
        x4, v4 = tree(t, 4)
        x5, v5 = tree(t, 5)
        parent = .03 * np.arange(8)
        effect = .004 * np.arange(8) - .01
        for x, v, sign in ((x4, v4, 1), (x5, v5, -1)):
            v[1][:, 4] = sign * parent
            v[2][:, 4] = sign * (np.repeat(parent, 8) + np.tile(effect, 8))
        raw = contrast.compare(t, x4, v4, x5, v5, np.int64(1))
        self.assertEqual(raw["paths"], [[i, j] for i in range(8) for j in range(8)])
        for label, sign in (("d4", 1), ("d5", -1), ("delta", -2)):
            np.testing.assert_allclose(np.array(raw["vectors"][label])[:, 4], sign * np.tile(effect, 8),
                                       atol=1e-15, rtol=0)
        self.assertEqual(raw["statistics"]["route_q"]["flips"], 64)
        # The main caller prepends the ordered root sign to these paths for #510.
        from scripts.lc_evidence.delivery_sign_channels import decompose
        full = np.concatenate([np.asarray(raw["vectors"]["d4"])] * 8)
        decomposition = decompose(full)
        np.testing.assert_allclose(decomposition["parts"]["first"], 0, atol=1e-29)
        np.testing.assert_allclose(decomposition["covariance"],
                                   decomposition["parts"]["last"], atol=1e-29)

    def test_declared_boundaries_are_inclusive_of_dead_zone(self):
        zone = contrast.DEAD_ZONE
        a = np.array([zone, -zone, 2 * zone, -2 * zone, 0])
        b = -a
        receipt = contrast._statistics(a, b, b - a)
        self.assertEqual(receipt["flips"], 2)
        self.assertEqual(receipt["near_zero"]["both"], 3)

    def test_rejects_missing_states_reordered_successors_and_changed_root(self):
        t = Toy()
        x4, v4 = tree(t, 4)
        x5, v5 = tree(t, 5)
        with self.assertRaisesRegex(ValueError, "Parent layer"):
            contrast.compare(t, x4, v4, x5, v5, 2)
        with self.assertRaisesRegex(ValueError, "every saved layer"):
            contrast.compare(t, x4, v4, x5[:-1], v5, 1)
        with self.assertRaisesRegex(ValueError, "finite control layer 4"):
            contrast.compare(t, x4, [*v4[:-1], v4[-1][:-1]], x5, v5, 0)
        permuted = [*x5[:2], x5[2][::-1], *x5[3:]]
        with self.assertRaisesRegex(ValueError, "original innovation order"):
            contrast.compare(t, x4, v4, permuted, v5, 1)
        different = [x5[0].copy(), *x5[1:]]
        different[0][0, 3] *= -1
        with self.assertRaisesRegex(ValueError, "share the inherited signed root"):
            contrast.compare(t, x4, v4, different, v5, 0)


@unittest.skipUnless(STUDY, "Authorized #441 archive control was not supplied")
class ArchivedDepthControl(unittest.TestCase):
    def test_certified_441_prefixes_exercise_only_the_comparison_interface(self):
        # These prefixes from two #441 depths share a known interior-clock origin.
        # Trimming the suffix exercises #515 array shapes. It confers no #515 status.
        from scripts.lc_evidence import live_arrival as arrival, live_arrival_report as receipts
        from scripts.lc_evidence.record import read

        study = Path(STUDY)
        archive = study / "实据校核_20261225" / "提前兑现A"
        certified = receipts.validate(read(arrival.OUT))
        ix, mode = 3, "free"
        t = arrival.system(study, ix, mode, "A")
        cached = []
        for depth in (5, 6):
            case = next(r for r in certified["cases"] if (r["ix"], r["mode"], r["depth"]) == (ix, mode, depth))
            self.assertTrue(case["passed"] and case["policy"] == t.artifact)
            witness = arrival.folder(archive, ix, mode, depth) / "solution.npz"
            with witness.open("rb") as stream:
                self.assertTrue(file_digest(stream, "sha256").hexdigest() == case["artifact"])
            with np.load(witness, allow_pickle=False) as saved:
                cached.append(tuple([saved[f"{key}{j}"] for j in range(depth)] for key in ("x", "v")))
        for layer in (0, 1):
            result = contrast.compare(t, *cached[0], *cached[1], layer)
            self.assertEqual(len(result["paths"]), 8 ** (layer + 1))
            for label, (states, controls) in zip(("d4", "d5"), cached, strict=True):
                parent, child = [t.allocation(states[i], controls[i]) for i in (layer, layer + 1)]
                def difference(name):
                    return np.log(child[name] / np.repeat(parent[name], 8))
                values = np.asarray(result["vectors"][label])
                spot = difference("spot")
                q = difference("q_sc") - difference("q_mica")
                c = difference("feed_sc") - difference("feed_mica")
                okay = np.max(abs(values[:, [0, 4, 5, 6]] - np.column_stack((spot, q, c, q-c)))) < 1e-12
                self.assertTrue(okay, "Stable branch ratios must match the #441 control calculation")
            json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
