"""Audit the released 66-policy inventory comparisons without fitting any model."""
import csv
import hashlib
import io
import math
import unittest
from itertools import product
from pathlib import Path

from scripts.lc_evidence import stock_joint_mask as sm
from scripts.lc_evidence.record import digest, read, require, rows


SURVEYS = ('common_last', 'monthly')
BATCHES = ('matched', 'second')
WINDOWS = ('short', 'extended')
SIGNALS = tuple(product(BATCHES, WINDOWS, ('ps', 'qs_route')))
SCOPES = {b+'_'+w: tuple(i for i, (bb, ww, _) in enumerate(SIGNALS)
                          if b in ('both', bb) and w in ('both', ww))
          for b, w in product((*BATCHES, 'both'), (*WINDOWS, 'both'))}
RULES = ('no_bottom', 'any_bottom')
SOURCES = (*SURVEYS, 'same_mask', 'separate')


def criteria(market, source, scope):
    """Ordinary scalar distances to *each* raw survey target, no midpoint objective."""
    picks = SURVEYS if source in ('same_mask', 'separate') else (source,)
    return [(i, market[SIGNALS[i][1]][s][SIGNALS[i][2]]) for i in SCOPES[scope] for s in picks]


def marginal(span, targets, source, inner):
    """Project onto independent coordinate intervals, tying only same-mask reporters."""
    gap = 0.
    for i, t in targets:
        left, right = span[i][inner], span[i][3-inner]
        gap = max(gap, left-t, t-right)
        if source == 'same_mask':
            gap = max(gap, max(abs(t-u)/2 for j, u in targets if i == j))
    return gap


def table_digest(table):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(table[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(table)
    return hashlib.sha256(buffer.getvalue().encode('utf-8-sig')).hexdigest()


def verify_archives(root):
    """Optional private read-only check. No policy replay, search, or new files."""
    root = Path(root)
    v = sm.validate(read(sm.OUT))
    reference = None
    for clock, label in (('A', 'B'), ('B', 'C')):
        folder = root/('货权试算'+label)
        total = root/('货权试算汇总'+label)
        require(digest(total/'audit.json', True) == digest(sm.OUT, True), 'Summary changed')
        table = rows(total/'comparisons.csv', v['local_sha256']['comparisons.csv'])
        require(len(table) == 72*v['accepted'] and
                table_digest(list(sm.all_comparisons(v))) == digest(total/'comparisons.csv'),
                'Comparison table changed')
        fingerprints = [digest(total/'audit.json'), digest(total/'comparisons.csv')]
        seen = 0
        for group, block in v['groups'].items():
            directory = folder/group
            archive = read(directory/'audit.json')
            source, sha = sm.calendar(group, root/('同窗政策'+clock))
            sm.validate_group(archive, source, sha)
            require(archive == dict(plan=v['plan'], group=group, sha256_lf=v['sha256_lf'], **block),
                    'Group drift')
            fingerprints.append(digest(directory/'audit.json'))
            hashes = block['local_sha256']
            require(set(hashes) <= {'witness.csv'}, 'Unexpected attachment')
            log = rows(directory/'witness.csv', hashes['witness.csv']) if hashes else []
            fingerprints.extend(hashes.values())
            sm.check_trace(log, group, block['cases'], sm.objective(v['market']))
            # Recompute every objective from direct targets. Retain both individual
            # target errors when the two surveys are forced to share one mask.
            for row in log:
                vals = [float(row['_'.join(z)]) for z in SIGNALS]
                tag = row['objective']
                src = next((k for k in SOURCES[:3] if tag.startswith(k+'_')), None)
                if src is None:
                    axis, signal = tag.split('_', 1)
                    actual = {'positive': 1, 'negative': -1}[axis]*float(row[signal])
                else:
                    pairs = criteria(v['market'], src, tag[len(src)+1:])
                    actual = max(abs(vals[i]-t) for i, t in pairs)
                require(abs(actual-float(row['upper'])) < 1.e-11, 'Witness discrepancy')
                bands = block['cases'][row['key']]['regimes'][row['rule']]['ranges']
                require(all(b[0]-2.e-9 <= x <= b[3]+2.e-9 for b, x in zip(bands, vals, strict=True)),
                        'Witness outside reported envelope')
            seen += len(log)
        require(seen == 86*v['accepted'], 'Witness count')
        if reference is not None:
            require(reference == fingerprints, 'Different local replications')
        reference = fingerprints
        print(label, len(table), 'comparisons,', seen, 'verified witnesses')


class StockJointRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = sm.validate(read(sm.OUT))
        cls.table = list(sm.all_comparisons(cls.record))

    def test_coverage_and_export(self):
        v = self.record
        self.assertEqual(v['plan']['signals'], ['_'.join(x) for x in SIGNALS])
        self.assertEqual(v['plan']['subsets'], {k: [i in ix for i in range(8)] for k, ix in SCOPES.items()})
        self.assertEqual([len(x['cases']) for x in v['groups'].values()], [7, 7, 18, 18, 16])
        expected = {(g, k, rule, source, scope)
                    for g, group in v['groups'].items() for k, case in group['cases'].items()
                    if case['accepted'] for rule, source, scope in product(RULES, SOURCES, SCOPES)}
        observed = {(r['group'], r['key'], r['rule'], r['source'], r['scope']) for r in self.table}
        self.assertSetEqual(observed, expected)
        self.assertEqual(len(self.table), len(expected))
        self.assertEqual(v['local_sha256'], {'comparisons.csv': table_digest(self.table)})

    def test_projections_and_three_anchors(self):
        v = self.record
        for r in self.table:
            key = r['group'], r['key'], r['rule'], r['source'], r['scope']
            x = v['groups'][r['group']]['cases'][r['key']]
            regime = x['regimes'][r['rule']]
            src = r['source']
            pairs = criteria(v['market'], src, r['scope'])
            for name, profile in zip(('free', 'seller', 'physical'), x['anchors'], strict=True):
                score = max(abs(profile[i]-t) for i, t in pairs)
                self.assertAlmostEqual(score, r[name], places=12, msg=key)
            for inner, name in enumerate(('marginal_lower', 'marginal_upper')):
                value = marginal(regime['ranges'], pairs, src, inner)
                self.assertAlmostEqual(value, r[name], places=12, msg=key)
            if src == 'same_mask':
                floor = max(abs(t-u)/2 for i, t in pairs for j, u in pairs if i == j)
                self.assertGreaterEqual(r['upper']+1.e-12, floor, key)
            self.assertLessEqual(r['marginal_lower'], r['upper']+2.e-9, key)
            self.assertLessEqual(r['upper']-r['lower'], 1.e-4, key)
            self.assertLessEqual(r['marginal_upper']-r['marginal_lower'], 1.e-4, key)
            self.assertTrue(math.isfinite(r['bottom']) and r['bottom'] >= 0., key)
            if src != 'separate':
                self.assertEqual((r['weight'], r['bottom']), (r['weight_other'], r['bottom_other']), key)

    def test_separate_masks_retain_one_policy(self):
        pairs = {(r['group'], r['key'], r['rule'], r['scope'], r['source']): r for r in self.table}
        for (g, name, rule, scope, source), joint in pairs.items():
            if source != 'separate':
                continue
            a, b, shared = (pairs[g, name, rule, scope, k] for k in SOURCES[:3])
            for k in ('lower', 'upper', 'marginal_lower', 'marginal_upper', 'free', 'seller', 'physical'):
                self.assertEqual(joint[k], max(a[k], b[k]))
            for k in ('weight', 'bottom'):
                self.assertEqual((joint[k], joint[k+'_other']), (a[k], b[k]))
            self.assertLessEqual(joint['lower'], shared['upper']+2.e-9)

    def test_public_distinct_policies_and_anchor_choices(self):
        # Each survey may use one of three reporting definitions. The two
        # choices are constant across the scope and belong to one policy.
        cases = {(g, k): x for g, group in self.record['groups'].items()
                 for k, x in group['cases'].items() if x['accepted']}
        self.assertEqual(len(cases), 66)
        self.assertEqual(len({x['policy'] for x in cases.values()}), 64)
        self.assertEqual({x['ownership'] for x in cases.values()}, {.5})
        self.assertEqual(len({cases['m', k]['policy'] for k in ('same_all', '124_all', '214_all')}), 1)
        for scope, count, possible, score in (('matched_extended', 9, 18, .18032288289934306),
                                              ('both_both', 6, 14, .2802314096354507)):
            certified = remaining = 0
            scores = []
            targets = [criteria(self.record['market'], s, scope) for s in SURVEYS]
            for x in cases.values():
                anchors = x['anchors']
                span = x['regimes']['any_bottom']['ranges']
                sign_ok = all(any(all(a[i]*t > 0. for i, t in pairs)
                                  for a in anchors) for pairs in targets)
                # Necessary only. Marginal extrema can use mutually incompatible weights.
                not_excluded = all(max(t*span[i][0], t*span[i][3]) > 0.
                                   for pairs in targets for i, t in pairs)
                self.assertTrue(not sign_ok or not_excluded)
                certified += sign_ok
                remaining += not_excluded
                scores.append(min(max(abs(a[i]-t) for a, pairs in zip(pair, targets, strict=True)
                                      for i, t in pairs) for pair in product(anchors, repeat=2)))
            self.assertEqual((certified, remaining), (count, possible))
            self.assertAlmostEqual(min(scores), score, places=12)

    def test_joint_gaps_and_bottom_value(self):
        def best(scope, rule, source, stat):
            return min(r[stat] for r in self.table if
                       (r['scope'], r['rule'], r['source']) == (scope, rule, source))

        for scope in SCOPES:
            without = best(scope, 'no_bottom', 'separate', 'upper')
            with_bottom = best(scope, 'any_bottom', 'separate', 'lower')
            self.assertTrue(0. <= without-with_bottom < .00088)
        for scope, low, high in [('matched_short', .16108, .16112), ('matched_extended', .15390, .15392),
                                 ('both_extended', .19160, .19165), ('both_both', .24240, .24247)]:
            self.assertGreaterEqual(best(scope, 'any_bottom', 'separate', 'lower'), low)
            self.assertLessEqual(best(scope, 'any_bottom', 'separate', 'upper'), high)
        compatible = [(r['group'], r['key']) for r in self.table if r['source'] == 'separate'
                      and r['scope'] == 'matched_extended' and r['rule'] == 'any_bottom'
                      and r['marginal_upper'] == 0.]
        self.assertEqual(compatible, [('q', 'same_all_front_4')])
        # The two independent one-survey optima need different decisions.
        solo = max(best('matched_extended', 'any_bottom', s, 'upper') for s in SURVEYS)
        self.assertLess(solo, .06724)
        self.assertGreater(best('matched_extended', 'any_bottom', 'separate', 'lower')-solo, .0866)


if __name__ == '__main__':
    unittest.main()
