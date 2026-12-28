import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_titles_score as titles


def fixture():
    truth = np.tile([0.1, 0.2, 0.05, 0.3], (22, 1))
    truth[11:21, 2] = -0.05
    truth[21, 2] = 0.
    market = [np.tile(row, (512 if j == 8 else 64, 1)) for j, row in enumerate(truth)]
    prior = [np.tile([100., 80., 60., 40.], (len(rows), 1)) for rows in market]
    current = [levels*np.exp(rows[:, 2, None]) for levels, rows in zip(prior, market, strict=True)]
    return truth, market, prior, current


class TitlesScoreTests(unittest.TestCase):
    def test_physical_baseline_and_fixed_actual_sample(self):
        truth, market, prior, current = fixture()
        expected = truth.copy()
        # All model less-paid changes are positive; the survey remains heterogeneous.
        for a, b in zip(prior, current, strict=True):
            b[:, 1] = a[:, 1]*np.exp(0.05)
        report = titles.score(truth, market, prior, current)
        self.assertEqual(report['all']['titles']['physical']['mean'], dict.fromkeys(titles.METRICS, 22))
        self.assertEqual(report['all']['titles']['less_paid']['mean'], dict.fromkeys(titles.METRICS, 11))
        self.assertEqual(report['build']['titles']['less_paid']['mean'], dict.fromkeys(titles.METRICS, 11))
        self.assertEqual(report['build']['n'], 11)
        np.testing.assert_array_equal(truth, expected)
        for block, row in zip(market, truth, strict=True):
            np.testing.assert_array_equal(block, np.broadcast_to(row, block.shape))
        json.dumps(report, allow_nan=False)

    def test_joint_needs_one_branch_and_close_needs_sign_and_distance(self):
        truth, market, prior, current = fixture()
        for block in market:
            block[:, 0] = -0.1
        market[0][0, 0] = truth[0, 0]
        market[0][0, 2] = -0.001
        current[0][0] = prior[0][0]*np.exp([-0.001, 0.05, 0.08, -0.005])
        result = titles.score(truth, market, prior, current)['all']['titles']
        self.assertEqual(result['physical']['branch']['stock_close']['support'], 22)
        self.assertEqual(result['physical']['branch']['joint_sign']['support'], 0)
        self.assertEqual(result['less_paid']['branch']['joint_close']['support'], 1)
        self.assertEqual(result['less_paid']['mean']['joint_sign'], 0)
        self.assertEqual(result['less_paid_client']['branch']['joint_sign']['support'], 1)
        self.assertEqual(result['less_paid_client']['branch']['joint_close']['support'], 0)
        self.assertEqual(result['free']['branch']['joint_sign']['support'], 0)

    def test_close_rejects_wrong_sign_even_inside_band(self):
        truth, market, prior, current = fixture()
        truth[0, 2] = 0.002
        market[0][:, 2] = -0.002
        current[0][:, 0] = prior[0][:, 0]*np.exp(-0.002)
        stats = titles.score(truth, market, prior, current)['build']['titles']['physical']
        self.assertEqual(stats['mean']['stock_sign'], 10)
        self.assertEqual(stats['mean']['stock_close'], 10)
        self.assertEqual(stats['branch']['joint_close']['support'], 10)

    def test_probability_mass_weights_the_512_branch_month_once(self):
        truth, market, prior, current = fixture()
        market[8][:, 0] = -0.1
        report = titles.score(truth, market, prior, current)
        self.assertEqual(report['all']['titles']['physical']['branch']['joint_close'],
                         dict(support=21, mass=round(21/22, 3)))
        self.assertEqual(report['build']['titles']['physical']['branch']['joint_sign'],
                         dict(support=10, mass=round(10/11, 3)))

    def test_rejects_unmatched_or_invalid_stock_and_changed_build_roster(self):
        truth, market, prior, current = fixture()
        with self.assertRaisesRegex(ValueError, 'Complete aligned real arrays'):
            titles.score(truth, market, prior, [current[0][:-1], *current[1:]])
        with self.assertRaisesRegex(ValueError, 'Original market inventory'):
            titles.score(truth, market, prior, [current[0]*1.2, *current[1:]])
        current[0][0, 3] = 0.
        with self.assertRaisesRegex(ValueError, 'Positive inventory levels'):
            titles.score(truth, market, prior, current)
        current[0][0, 3] = 1000.
        with self.assertRaisesRegex(ValueError, 'nested in registered definition order'):
            titles.score(truth, market, prior, current)
        truth[0, 2] = 0.
        with self.assertRaisesRegex(ValueError, 'eleven observed builds'):
            titles.score(truth, market, prior, current)


if __name__ == '__main__':
    unittest.main()
