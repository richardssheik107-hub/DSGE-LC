"""Synthetic monthly vintages for the no-fit #825 comparison."""
import json
from math import exp
import unittest

from scripts.lc_evidence import dispatch_industry_strip as src


def panel():
    """The next contract pair is exact. Relative tenors alternate signs."""
    result = {}
    for r in src.RANKS:
        group = []
        for j,m in enumerate(src.MONTHS):
            a = (-1)**j*.02
            prices = (2., 2.*exp(a), 2.)
            legs = [dict(active=True, missing=False, vol=10, interest=20, in_range=1,
                         code=src.src.name(m,k), close=v, settle=v)
                    for k,v in enumerate(prices,1)]
            group.append(dict(month=m, day=f'{m}-{r:02}', legs=legs))
        result[str(r)] = group
    return result


class IndustryStripTests(unittest.TestCase):
    def test_same_contract_rotation_and_valid_json(self):
        data, result = src.evaluate(panel())
        self.assertEqual(json.loads(json.dumps(result,allow_nan=False)), result)
        self.assertEqual(json.loads(json.dumps(data,allow_nan=False)), data)
        self.assertEqual(result['sessions']['1']['close']['n'], 36)
        main = result['primary']['close']
        self.assertEqual([s['n'] for s in main['years'].values()], [12,12,12])
        self.assertEqual(main['wins']['S_vs_A'], [0,36,0])
        self.assertEqual(main['methods']['A']['direction']['same'], 36)
        self.assertEqual(main['methods']['S']['change']['flat'], 36)
        self.assertAlmostEqual(main['rotation'], .04**2)
        self.assertAlmostEqual(main['difference'], .04**2)
        self.assertAlmostEqual(main['interaction'], 0.)
        self.assertTrue(result['dominance']['A_over_S']['dominates'])
        self.assertFalse(result['dominance']['S_over_A']['dominates'])
        self.assertNotIn('records', result)
        self.assertNotIn('levels', result)

    def test_invalid_settlement_not_replaced_or_pooled(self):
        raw = panel()
        row = raw['7'][8]
        row['legs'][1]['in_range'] = 0
        raw['6'][0]['legs'][2]['in_range'] = 0
        detail, result = src.evaluate(raw)
        counts = result['sessions']
        self.assertEqual(counts['7']['close']['n'], 36)
        self.assertEqual(counts['7']['settle']['n'], 34)
        self.assertEqual(counts['7']['settle']['omitted'], 2)
        self.assertEqual(counts['7']['settle']['rejected'], dict(S=1, A=1, target=1))
        self.assertEqual(counts['6']['settle']['n'], 35)
        self.assertEqual(counts['10']['settle']['n'], 36)
        self.assertEqual(detail['records']['7']['settle'][9]['history'], 9)
        # Missing A at origin does not disqualify the valid S from later histories.
        self.assertEqual(detail['records']['6']['settle'][1]['history'], 2)

    def test_inactive_or_missing_and_no_forward_look(self):
        group = panel()['10']
        old = src.pairs(group, 'close')
        for k in (0,1):
            group[4]['legs'][k].update(active=False,vol=0,interest=0,missing=bool(k))
        after = src.pairs(group,'close')
        self.assertEqual(old[3]['prediction'], after[3]['prediction'])
        self.assertEqual(old[:3], after[:3])
        self.assertEqual(after[3]['omitted'], ['target'])
        self.assertEqual(after[4]['omitted'], ['S','A'])
        self.assertEqual(after[0]['prediction']['expanding'], after[0]['prediction']['S'])
        self.assertAlmostEqual(after[1]['prediction']['expanding'], 0.)

    def test_delete_levels_removes_both_sides_without_reforecast(self):
        detail, result = src.evaluate(panel())
        deletions = detail['deleted']['close']
        self.assertEqual(deletions['2023-12']['n'], 35)
        self.assertEqual(deletions['2025-04']['n'], 34)
        self.assertEqual(deletions['2026-12']['n'], 35)
        self.assertEqual(result['primary']['settle']['deletion']['n'], [34,35])
        rows = detail['records']['10']['close']
        losses = [(v['actual']-v['prediction']['expanding'])**2 for v in rows
                  if '2025-04' not in (v['origin'],v['target'])]
        self.assertAlmostEqual(deletions['2025-04']['methods']['expanding']['mse'],
                               sum(losses)/34)

    def test_one_rank_mark_or_deletion_can_defeat_dominance(self):
        raw = panel()
        for level in raw['2']:
            level['legs'][2]['settle'] = level['legs'][1]['settle']**2/level['legs'][0]['settle']
        detail, result = src.evaluate(raw)
        item = result['dominance']['A_over_S']
        self.assertFalse(item['dominates'])
        self.assertEqual(item['exceptions']['settle']['mse']['sessions'], [2])
        self.assertEqual(item['exceptions']['close']['mae']['sessions'], [])
        d = detail['deleted']
        d['close']['2025-04']['methods']['A']['mae'] = 9.
        status = src._dominance({'10':result['sessions']['10']}, d)['A_over_S']
        self.assertFalse(status['dominates'])
        self.assertEqual(status['exceptions']['close']['mae']['deletions'], 1)

    def test_mismatched_leg_or_gap_rejected(self):
        seq = panel()['10']
        seq[-1]['legs'][1]['code'] = 'LC9999'
        with self.assertRaises(ValueError):
            src.pairs(seq,'close')
        with self.assertRaises(ValueError):
            src.pairs(panel()['10'][::2],'close')


if __name__ == '__main__':
    unittest.main()
