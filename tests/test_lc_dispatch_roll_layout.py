import unittest

import numpy as np

from scripts.lc_evidence import dispatch_roll_layout as layout


def tree(layers, width, base):
    # Each row has a unique tag. Broadcasting also exercises read-only inputs.
    return [
        np.broadcast_to((base + 100_000 * level + np.arange(8**level, dtype=np.float64))[:, None],
                        (8**level, width))
        for level in range(layers)
    ]


def signed_and_children():
    x4 = tree(5, 27, 0)
    v4 = tree(5, 32, 10_000)
    children = []
    for branch in range(8):
        x = tree(5, 27, 1_000 * branch)
        x[0] = x4[1][branch:branch + 1]
        children.append((x, tree(5, 32, 1_000 * (branch + 20))))
    return x4, v4, children


class DispatchRollLayoutTests(unittest.TestCase):
    def test_split_keeps_branch_order_on_every_layer(self):
        v5 = tree(6, 32, 10_000)
        for branch in (0, np.int64(3), 7):
            result = layout.split(v5, branch)
            self.assertIsInstance(result, list)
            self.assertEqual(len(result), 5)
            for level, taken in enumerate(result):
                nodes = 8**level
                original = v5[level + 1]
                self.assertEqual(taken.shape, (nodes, 32))
                for row in {0, nodes // 2, nodes - 1}:
                    np.testing.assert_array_equal(taken[row], original[branch * nodes + row])
                self.assertFalse(np.shares_memory(taken, original))
                taken[0, 0] = -1
                self.assertNotEqual(original[branch * nodes, 0], -1)

    def test_split_rejects_invalid_indices_and_checks_all_six_layers(self):
        v5 = tree(6, 32, 10_000)
        for branch in (-1, 8, 1.0, True, np.bool_(True)):
            with self.subTest(branch=branch), self.assertRaisesRegex(ValueError, "Successor index"):
                layout.split(v5, branch)
        with self.assertRaisesRegex(ValueError, "exactly 6 layers"):
            layout.split(v5[:-1], 0)
        bad = list(v5)
        bad[3] = bad[3][:, :-1]
        with self.assertRaisesRegex(ValueError, r"v5\[3\].*shape"):
            layout.split(bad, 0)
        bad = list(v5)
        bad[-1] = bad[-1].copy()
        bad[-1][-1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, r"v5\[5\].*finite"):
            layout.split(bad, 0)

    def test_join_keeps_parent_and_assembles_every_branch_in_input_order(self):
        x4, v4, children = signed_and_children()
        x5, v5 = layout.join(x4, v4, children)
        np.testing.assert_array_equal(x5[0], x4[0])
        np.testing.assert_array_equal(x5[1], x4[1])
        np.testing.assert_array_equal(v5[0], v4[0])
        self.assertFalse(np.array_equal(v5[1], v4[1]))
        for level, (x, v) in enumerate(zip(x5[1:], v5[1:], strict=True)):
            rows = 8**level
            self.assertEqual(x.shape, (8 * rows, 27))
            self.assertEqual(v.shape, (8 * rows, 32))
            for branch, (child_x, child_v) in enumerate(children):
                for row in {0, rows // 2, rows - 1}:
                    pos = branch * rows + row
                    np.testing.assert_array_equal(x[pos], child_x[level][row])
                    np.testing.assert_array_equal(v[pos], child_v[level][row])

    def test_join_and_subsequent_split_do_not_share_input_memory(self):
        x4, v4, children = signed_and_children()
        x5, v5 = layout.join(x4, v4, children)
        self.assertFalse(np.shares_memory(x5[0], x4[0]))
        self.assertFalse(np.shares_memory(v5[0], v4[0]))
        for states, controls in children:
            for level in range(5):
                self.assertFalse(np.shares_memory(x5[level + 1], states[level]))
                self.assertFalse(np.shares_memory(v5[level + 1], controls[level]))
        branch = layout.split(v5, 7)
        np.testing.assert_array_equal(branch[-1], children[7][1][-1])
        branch[-1][-1, -1] = -1
        self.assertNotEqual(v5[-1][-1, -1], -1)
        v5[1][7, 0] = -1
        self.assertNotEqual(children[7][1][0][0, 0], -1)

    def test_join_rejects_even_a_one_ulp_child_opening_error(self):
        x4, v4, children = signed_and_children()
        x, _ = children[5]
        x[0] = x[0].copy()
        x[0][0, 4] = np.nextafter(x[0][0, 4], np.inf)
        with self.assertRaisesRegex(ValueError, r"children\[5\].*exactly equal"):
            layout.join(x4, v4, children)

    def test_join_validates_signed_and_resolved_layers_beyond_roots(self):
        x4, v4, children = signed_and_children()
        with self.assertRaisesRegex(ValueError, "exactly eight"):
            layout.join(x4, v4, children[:-1])
        with self.assertRaisesRegex(ValueError, r"v4\[4\].*float64"):
            layout.join(x4, v4[:-1] + [v4[-1].astype(np.float32)], children)
        _, v = children[7]
        v[-1] = v[-1].copy()
        v[-1][-1, -1] = np.inf
        with self.assertRaisesRegex(ValueError, r"children\[7\].V\[4\].*finite"):
            layout.join(x4, v4, children)


if __name__ == "__main__":
    unittest.main()
