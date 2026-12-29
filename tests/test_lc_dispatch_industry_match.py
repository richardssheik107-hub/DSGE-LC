"""Synthetic checks for #826. No local market panels or archived solutions required."""
import copy
import json
import math
import unittest

from scripts.lc_evidence import dispatch_industry_match as match


def sample():
    levels = []
    for i, month in enumerate(match.finance.strip.MONTHS):
        legs = [dict(code=match.book.near.legs._expiry(month, k)[1],
                     active=True, in_range=1, missing=False,
                     close=10000+80*k*i+13*k*k, settle=11000+5*i*k*k)
                for k in (1, 2, 3)]
        levels.append(dict(month=month, day=month+'-15', legs=legs))
    pairs = match.finance.strip.pairs(levels, 'close')
    table = {r['month']:r for r in levels}
    actual = {r['target']:r['actual'] for r in pairs}
    observations = {d:dict(quotes=dict(close=actual[d])) for d in match.DATES}
    model = {d:.001*i for i,d in enumerate(match.DATES)}
    return model, observations, table, pairs, 'close'


def panel(d, a, y):
    data = [dict(actual=v, prediction=dict(D=x, A=w, S=0., zero=0., expanding=0.))
            for x,w,v in zip(d,a,y,strict=True)]
    return match._panel(data)


class MatchTests(unittest.TestCase):
    def test_gap_and_frozen_history(self):
        model, obs, table, pairs, mark = sample()
        rows = match._align(model, obs, table, pairs, mark)
        p = rows[8]['prediction']
        self.assertEqual((rows[7]['target'], rows[8]['origin'], rows[8]['target']),
                         ('2025-03', '2025-04', '2025-05'))
        self.assertEqual(p['previous_scored_month'], rows[7]['actual'])
        self.assertNotEqual(p['previous_scored_month'], p['S'])
        first, second, third = [v[mark] for v in table['2025-04']['legs']]
        self.assertAlmostEqual(p['S'], math.log(second/first))
        self.assertAlmostEqual(p['A'], math.log(third/second))
        earlier = [r['prediction']['S'] for r in pairs if r['target'] <= '2025-05']
        self.assertEqual(rows[8]['history'], len(earlier))
        self.assertAlmostEqual(p['expanding'], sum(earlier)/len(earlier))
        self.assertAlmostEqual(p['first_eight_mean'], p['expanding_mean'])
        self.assertNotEqual(p['first_eight_mean'], p['expanding'])
        self.assertTrue(all(not set(match.EXTRA) & set(r['prediction']) for r in rows[:8]))

    def test_wrong_code_or_clock_or_missing_leg(self):
        base = sample()
        for what in ('code', 'clock', 'range', 'empty', 'actual', 'mark'):
            model, obs, table, pairs, mark = copy.deepcopy(base)
            key = next(r for r in pairs if r['target'] == '2025-05')
            if what == 'code':
                table['2025-04']['legs'][2]['code'] = 'LC9901'
            if what == 'clock':
                key['origin'] = '2025-03'
            if what == 'range':
                table['2025-05']['legs'][0]['in_range'] = 0
            if what == 'empty':
                key['omitted'] = ['A']
            if what == 'actual':
                key['actual'] += 1.e-4
            if what == 'mark':
                key['prediction']['A'] += 1.e-4
            with self.subTest(what=what), self.assertRaises(ValueError):
                match._align(model, obs, table, pairs, mark)

    def test_reproduces_earlier_scores_and_omissions(self):
        args = sample()
        rows = match._align(*args)
        prior = match.book.losses.compare(list(args[0].values()), [r['actual'] for r in rows])
        groups = match._windows(rows, prior)
        self.assertEqual({k:g['n'] for k,g in groups.items()}, match.WINDOWS)
        for k,g in groups.items():
            self.assertEqual(tuple(g['methods']), match.COMMON+(match.EXTRA if k=='last_14' else ()))
            self.assertEqual(g['methods']['S']['change']['flat'], g['n'])
        self.assertNotIn('2025-05', json.dumps(groups, allow_nan=False))
        before = groups['last_14']['methods']['expanding_mean']
        errors = [abs(r['prediction']['expanding_mean']-r['actual']) for r in rows[8:]]
        deleted = [sum(x for j,x in enumerate(errors) if i != j)/13 for i in range(14)]
        self.assertAlmostEqual(min(deleted), before['leave_one']['mae'][0])
        self.assertAlmostEqual(max(deleted), before['leave_one']['mae'][1])
        with self.assertRaises(ValueError):
            match._windows(rows[::-1], prior)

    def test_nonzero_mean_contrast(self):
        out = panel([2., 1., 6.], [1., 0., 2.], [0., 2., 3.])
        c = out['contrast']
        self.assertAlmostEqual(c['mean_r'], 2.)
        self.assertAlmostEqual(c['mean_u'], 2./3.)
        self.assertAlmostEqual(c['r2'], 6.)
        self.assertAlmostEqual(c['twice_ru'], 10./3.)
        self.assertAlmostEqual(c['mean_bias'], 4.-8./3.)
        self.assertAlmostEqual(c['centered'], c['var_r']-c['twice_cov'])
        self.assertAlmostEqual(c['extra_mse'], out['difference']['mse'])
        self.assertEqual(out['methods']['A']['direction'], dict(same=1, opposite=0, flat=2))

    def test_a_single_failure_defeats_dominance(self):
        g = panel([3., 0., 0.], [0., 1., 1.], [0., 0., 0.])
        self.assertGreater(min(g['difference'].values()), 0.)
        self.assertFalse(g['A_over_D'])
        self.assertEqual(g['leave_one']['mse']['failures'], 1)
        good = panel([1.]*3, [0.]*3, [0.]*3)
        self.assertTrue(good['A_over_D'])
        panels = {m:dict(all_22=good, last_14=good, through_821=g, after_821=g) for m in match.MARKS}
        self.assertTrue(match._decision(panels))
        panels['settle']['last_14'] = g
        self.assertFalse(match._decision(panels))

    def test_ties_and_resolution(self):
        g = panel([1.e-5]*3, [0.]*3, [0.]*3)
        self.assertGreater(g['difference']['mae'], match.EPS)
        # A positive MAE improvement alone is insufficient when MSE is too small.
        h = panel([9.e-6]*3, [0.]*3, [0.]*3)
        self.assertFalse(h['A_over_D'])
        self.assertEqual(h['leave_one']['mse']['failures'], 3)
        self.assertFalse(panel([1., 2.], [1., 2.], [0., 1.])['A_over_D'])
        with self.assertRaises(ValueError):
            panel([float('nan'), 1.], [0., 0.], [0., 1.])


if __name__ == '__main__':
    unittest.main()
