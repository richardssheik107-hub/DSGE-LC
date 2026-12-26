"""#540 synthetic pre-solution measurement restrictions."""
import json
import unittest

from scripts.lc_evidence import delivery_history_boxes as boxes
from tests.test_lc_delivery_history_measure import row


def synthetic_row(plan=80.):
    obs = row(plan=plan)
    obs['anchor']['output'].update(source='outcome',published='2026-02-01',safe_day='2026-02-01')
    return obs


class HistoricalBoxTests(unittest.TestCase):
    def test_common_endpoints_and_disjoint(self):
        nums = dict(previous_output=(90,100),plan=(100,120))
        self.assertEqual(set(boxes.classify((100,100),nums).values()),{'overlap'})
        different = boxes.classify((101,103),nums)
        self.assertEqual((different['pair'],different['triple']),('overlap','disjoint'))
        nums['plan'] = (101,120)
        self.assertEqual(set(boxes.classify((90,110),nums).values()),{'disjoint'})
        del nums['plan']
        self.assertEqual(set(boxes.classify((100,100),nums).values()),{'missing'})

    def test_expansion_in_ratio_units(self):
        tol = boxes.measure.EPS
        for scale in (1.,10000.):
            a,b = scale*(1-.9*tol),scale*(1+.9*tol)
            z = boxes.classify((scale,scale),dict(previous_output=(a,a),plan=(b,b)))
            self.assertEqual(z,dict(pair='disjoint',triple='disjoint',
                                    pair_wide='overlap',triple_wide='overlap'))

    def test_fixed_current_cover_overrides_naive_denominator(self):
        obs = row(output=102.,plan=102.)
        obs['anchor']['output']['half'] = 5.
        survey = boxes.measure.survey
        make = survey.Measure
        obs.update(survey.ratio_boxes(make(**obs['anchor']['stock']),make(**obs['anchor']['output']),
                                      [make(**obs['observed'][k]) for k in survey.COORDS],obs['cover']))
        measures = boxes.measure.geometry(obs)
        result = boxes.classify(*measures[boxes.VARIANTS[-1]])
        self.assertEqual(result['triple'],'disjoint')
        self.assertEqual(boxes.classify((95.,105.),measures[boxes.VARIANTS[-1]][1])['triple'],'overlap')

    def test_publication_date_is_not_formation_date(self):
        obs = synthetic_row()
        dates = boxes.issue(obs)
        self.assertTrue(dates['prior_issue_before_outcome'])
        self.assertFalse(dates['prior_issue_pre_month'])
        for k in ('previous_output','plan'):
            obs['observed'][k].update(published='2025-12-31',safe_day='2026-01-01')
        dates = boxes.issue(obs)
        self.assertTrue(dates['prior_issue_pre_month'])
        self.assertFalse(dates['prior_issue_safe_pre_month'])
        obs['observed']['plan']['source'] = 'separate'
        self.assertFalse(boxes.issue(obs)['same_previous_issue'])

    def test_missing_is_retained_and_summary_has_no_dated_ledger(self):
        obs = synthetic_row(None)
        result = boxes.summary({obs['month']:obs})
        self.assertEqual(result['timing']['published']['missing'],1)
        self.assertEqual(result['variants']['point']['pair']['missing'],1)
        self.assertNotIn('2026-',json.dumps(result))


if __name__=='__main__':
    unittest.main()
