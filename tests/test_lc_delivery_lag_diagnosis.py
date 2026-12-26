"""Portable access and accounting checks for #580."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_lag_diagnosis as d


class NestedPanels(unittest.TestCase):
    def test_calendar(self):
        def fake(n):
            return dict(target=~np.eye(22,dtype=bool), announcement=~np.eye(22,dtype=bool)[:n])
        flags = dict(zip(d.DAYS, [True]*6 + [False]*16))
        with patch.object(d.calendar, 'perturbations', return_value=fake(21)):
            self.assertEqual(d.masks({}, flags)['before_quote'][0].sum(), 6)
            with self.assertRaises(ValueError):
                d.masks({}, dict.fromkeys(d.DAYS, True))
        with patch.object(d.calendar, 'perturbations', return_value=fake(20)):
            with self.assertRaises(ValueError):
                d.masks({}, flags)

    def test_signed_panels(self):
        data = {k:np.arange(88.).reshape(22,4) for k in d.cov.SOURCES}
        full = d.cov.window(data, np.ones(22,dtype=bool))
        item = dict(months=22, whole_window=d.cov.render([full], True),
                    mask_groups={k:dict(masks=n, **d.cov.render([full]*n))
                                 for k,n in d.PLAN['panels'].items()})
        d.check_covariance(item)
        item['mask_groups']['announcement']['models']['571']['largest_absolute']['tie'] = 22
        with self.assertRaises(ValueError):
            d.check_covariance(item)

    def test_exit_partition(self):
        flows = np.array([[1., .2, .8, .8], [1., -.2, 1.2, 1.2]])
        flags = d.flow.day(flows, flows[0])
        row = dict(targets=22, **{k:22*v for k,v in flags.items()})
        result = {'544':row.copy(), '571':row}
        d.check_flows(result)
        row['fixed_direction_impossible'] = 1
        with self.assertRaises(ValueError):
            d.check_flows(result)
        row['fixed_direction_impossible'] = 0
        row['joint_in_hull'] = 0
        with self.assertRaises(ValueError):
            d.check_flows(result)

    def test_private_only(self):
        with self.assertRaisesRegex(ValueError, 'external'):
            d.release(d.ROOT)
