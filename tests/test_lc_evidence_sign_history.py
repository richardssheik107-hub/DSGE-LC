import unittest

import numpy as np

from scripts.lc_evidence import sign_history as sh


class SignHistoryTests(unittest.TestCase):
    def test_crossed_signs(self):
        for t in range(sh.T):
            tasks = list(sh.sequences(t))
            self.assertEqual(len(tasks), sh.N)
            mat = np.array([x[-1] for x in tasks]).reshape(sh.G, 4, 4, sh.T)
            np.testing.assert_array_equal(
                mat[:, :, :, t].reshape(sh.G, 16).T,
                np.tile(np.arange(16).reshape(4, 4).T.ravel()[:, None], (1, sh.G)),
            )
            other = np.delete(mat, t, axis=3)
            self.assertTrue((other == other[:, :, :1, :]).all())
            self.assertTrue((sh.KERNEL[mat[0, 0, :, t], :2] == sh.ARMS).all())

    def test_predeclared_size(self):
        self.assertEqual(sh.N * sh.T * sh.T, 117600)
        self.assertEqual(sh.G, 6)
        with self.assertRaises(ValueError):
            list(sh.sequences(-1))

    def test_receipt(self):
        r = sh.verify()
        self.assertEqual(r["observed_periods"], 35)
        self.assertEqual(r["paths"], 3360)
        self.assertEqual(r["all_dates_passed"], r["visited"] == r["planned"] and not r["failures"])
