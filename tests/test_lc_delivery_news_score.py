import unittest

import numpy as np

from scripts.lc_evidence import delivery_news_score as score


MAIN = '2024-08'
LATE = '2026-07'
OBSERVED = dict(spot=.09, primary=.07, steel=.08, stock=.10, basis=-.03,
                prev=.02, signal=.06, sigma=.03, g=.04, cover=.28)


def branches(date, news, varying=False):
    parents, _ = score.shape(date, news)
    width = 8 if date == score.DELAYED else 1
    for k in range(parents):
        slope = k % 8 if varying else 0
        p_basis = .02 + .005*slope
        p_plan = .04 - .003*slope
        for j in range(8):
            yield dict(date=date, parent=k, branch=j, root_pair=k//width, layer=int(date==score.DELAYED),
                       p_spot=50., p_forward=50.*np.exp(p_basis), p_q=200.,
                       p_planned=200.*np.exp(p_plan), p_physical=60.,
                       c_spot=50.*np.exp(p_basis+.006*j+.004*slope),
                       c_forward=50.*np.exp(.03+.003*j), c_q=200.*np.exp(p_plan+.009*j),
                       c_physical=50.+2.*j, c_inv=0. if j<2 else 3.,
                       c_earmarked=17.+j, c_client=33.+j-(0. if j<2 else 3.))


class DeliveryNewsScoreTests(unittest.TestCase):
    def test_fixed_baseline_matches_published_method(self):
        table = list(branches(MAIN, False))
        old = score.market.line(MAIN, 'steel', OBSERVED, table)
        our = score.line(table, MAIN, 'steel', OBSERVED, False)
        for name, values in old['pred'].items():
            np.testing.assert_allclose(our['pred'][name], values, atol=1.e-13)
        for key in ('target', 'gap', 'outside', 'full_n', 'full_zero', 'prior_full_ess', 'kernel_full_ess'):
            np.testing.assert_allclose(our[key], old[key], atol=1.e-13)

    def test_identical_parents_are_equivalent_after_twin_expansion(self):
        fixed = score.line(list(branches(MAIN, False)), MAIN, 'steel', OBSERVED, False)
        news = score.line(list(branches(MAIN, True)), MAIN, 'steel', OBSERVED, True)
        for method in fixed['pred']:
            np.testing.assert_allclose(fixed['pred'][method], news['pred'][method], atol=1.e-13)
        self.assertEqual((fixed['full_n'], news['full_n']), (16,256))
        self.assertEqual((fixed['full_zero'], news['full_zero']), (4,64))
        self.assertAlmostEqual(news['kernel_full_ess'],16.*fixed['kernel_full_ess'])

    def test_kernel_normalizes_across_all_parents_and_children(self):
        model = score.inspect(list(branches(MAIN, True, varying=True)), MAIN, True)
        p = score.probabilities(model, OBSERVED, True)
        s_plan, s_basis = score.market.dc.sc.m.P['sensitivity'][0]
        parent = np.exp(-.5*((model.plan-OBSERVED['g'])/s_plan)**2
                        -.5*((model.basis-OBSERVED['prev'])/s_basis)**2)
        x = model.surprise[:, :, 0]
        likelihood = np.exp(-.5*((x-OBSERVED['signal'])/OBSERVED['sigma'])**2)
        exact = parent[:,None]*likelihood
        np.testing.assert_allclose(p['kernel'], exact/exact.sum(), atol=1.e-15)
        self.assertGreater(np.max(np.abs(p['kernel'].sum(1)-p['prior'].sum(1))), 1.e-4)
        pred, _ = score.project(model, OBSERVED, True)
        self.assertEqual(pred['direct'][0], pred['kernel'][0])
        self.assertNotEqual(pred['raw_kernel'][0], pred['kernel'][0])

    def test_delayed_support_refuses_missing_pair_or_branch(self):
        date = score.DELAYED
        table = list(branches(date, True))
        point = score.line(table, date, 'steel', OBSERVED, True)
        self.assertEqual(point['full_n'],4096)
        fixed = score.line(list(branches(date, False)), date, 'steel', OBSERVED, False)
        self.assertEqual(fixed['full_n'],256)
        for incomplete in (table[:-8], [*table[:-1],table[-2]], [*table[:-1],dict(table[-1],root_pair=0)]):
            with self.assertRaises(ValueError):
                score.line(incomplete, date, 'steel', OBSERVED, True)

    def test_tail_uses_only_public_plan_signal(self):
        table = list(branches(LATE,True,varying=True))
        actual = {k:OBSERVED[k] for k in ('steel','g','stock','cover')}
        clean = score.line(table,LATE,'steel',actual,True)
        poison = {k:float('nan') for k in ('signal','sigma','basis','prev','spot')}
        tainted = score.line(table,LATE,'steel',dict(actual,**poison),True)
        self.assertEqual(set(clean['pred']), {'direct','raw','prior','raw_prior'})
        self.assertEqual(clean['target'].shape, (2,))
        for label in clean['pred']:
            np.testing.assert_array_equal(clean['pred'][label], tainted['pred'][label])
        self.assertNotEqual(clean['prior_ess'], clean['raw_ess'])

    def test_support_scored_separately_from_forecast(self):
        row = score.line(list(branches(MAIN,True)),MAIN,'steel',dict(OBSERVED,steel=2.),True)
        self.assertTrue(row['outside'][1])
        self.assertTrue(row['outside'][-1])
        self.assertGreater(row['gap'][1], 1.)
        self.assertNotEqual(row['pred']['kernel'][1], row['target'][1])

    def test_linked_deletions_and_comparison_keeper(self):
        dates = score.BOOK.DATES[:4]
        values = np.arange(1., 9.).reshape(4,2)
        result = score.contrast(values, values*0., values*.5, dates)
        self.assertEqual(result['joint_gain'],.5)
        self.assertEqual(result['relative_gain'],[.5,.5])
        self.assertEqual(result['linked_wins'],5)
        self.assertTrue(result['robust'])
        samples = {d:score.line(list(branches(d,False)),d,'steel',OBSERVED,False) for d in dates}
        newer = {d:score.line(list(branches(d,True)),d,'steel',OBSERVED,True) for d in dates[:-1]}
        compared = score.compare(samples,newer,dates[:-1],4,score.market.TARGETS)
        self.assertFalse(compared['complete'])
        self.assertEqual(compared['n'],3)
        self.assertEqual(compared['comparisons']['raw']['news_vs_fixed']['joint_gain'],0.)

    def test_scores_report_per_policy_and_cross_policy_intersection(self):
        dates = [*score.BOOK.DATES[:4], LATE]
        old = {d:list(branches(d,False)) for d in dates}
        new = {d:list(branches(d,True)) for d in dates}
        narrow = {d:v for d,v in new.items() if d!=dates[0]}
        observed = {d:OBSERVED for d in dates}
        output, rows = score.study_scores(observed, dict(wide=(old,new), narrow=(old,narrow)))
        whole = output['wide']['book']['steel_all']
        self.assertEqual((whole['available']['n'],whole['common']['n']),(4,3))
        self.assertIsNone(output['narrow']['book']['steel_all']['common'])
        late = output['wide']['tail']['steel_extension']['available']
        self.assertEqual(late['support']['keys'],['output','stock','plan_relative_output'])
        self.assertTrue(rows)
        self.assertTrue(all(r['method']!='kernel' for r in rows if r['section']=='tail'))


if __name__ == '__main__':
    unittest.main()
