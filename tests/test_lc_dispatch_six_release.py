from copy import deepcopy
import unittest
from scripts.lc_evidence import dispatch_six_release as report


class SixReleaseTest(unittest.TestCase):
    def test_no_partial_margins(self):
        rows=[dict(month=j,n=8**j,min_debt=1.,net=1.,gross=1.,over=0,binding=0,nonpositive=0,zero=0)
              for j in range(7)]
        check=dict(sign=1,branches=599184,passed=True,limit=0.,margins=rows,
            maxima=dict(budget=0.,resources=0.,settlement=0.,raw=0.,scaled=0.),
            minima=dict(collateral=1.,strict=1.,wealth=1.),bad={},failed={})
        report.margins_check(check)
        altered=deepcopy(rows)
        altered[-1]['n']-=1
        for extra in (dict(margins=rows[:-1]),dict(margins=altered),
                      dict(maxima=dict(check['maxima'],raw=.01)),dict(sign=True)):
            with self.assertRaises(ValueError):
                report.margins_check(dict(check,**extra))

    def test_peak_keeps_both_signs_and_static_controls(self):
        old=[dict(sign=j,passed=True,raw_rows=[0.]*32,scaled_rows=[0.]*32) for j in (1,0)]
        changed=deepcopy(old)
        changed[1]['scaled_rows'][23]=.05
        changed[1]['passed']=False
        row=report.contrast(old,changed)
        self.assertEqual(row['stage'],'root_rejected')
        self.assertEqual(row['scaled']['rows'],[23])
        changed[1]['raw_rows'][2]=.01
        with self.assertRaises(AssertionError):
            report.contrast(old,changed)
