"""Synthetic #611 receipt coverage with no solver or archived numerical inputs."""

from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.lc_evidence import dispatch_guard_receipts as audit


SOURCE, PAIR, BINARY = 'a'*64, 'b'*64, 'c'*64
PATH = Path('synthetic-guard')
ARM, RULE = 'quarter', 'i1_near'
STAMP = {'synthetic.py': SOURCE}


def trace(residual=0.):
    return [dict(alpha=0., raw=[residual]*5, score=[residual]*5, limit=residual, merit=residual)]


def candidate(kind='inherited', passed=True, label='direct', fraction=1.):
    residual = 0. if passed else 1.
    counts = [dict(layer=j,n=n,binding=0,positive=0 if j<4 else None) for j,n in enumerate(audit.NODES)]
    margins = [dict(month=j,n=n,min_debt=1.,net=1.,gross=1.,over=0,binding=0,nonpositive=0,zero=0)
               for j,n in enumerate(audit.NODES)]
    rows = [dict(sign=s,fraction=fraction,branches=9360,passed=passed,limit=residual,
                 failed={} if passed else {'initial':residual},bad={},maxima={'initial':residual},
                 minima={'stock':1.},counts=deepcopy(counts),margins=deepcopy(margins)) for s in (1,0)]
    return dict(label=label, blocks=dict(blocks=0,checked=0,parents=0), seconds=1.,
                inherited=kind=='inherited', trace=trace(residual), checks=rows,
                sha=SOURCE if kind=='inherited' else BINARY)


def failure(label='direct', detail='overflow encountered in exp'):
    return dict(label=label, error='FloatingPointError', detail=detail, trace=trace())


class GuardReceiptTests(unittest.TestCase):
    def attempt(self, steps, outcome, errors=0):
        row = dict(arm=ARM, source=SOURCE, passed=outcome!='unaccepted', steps=steps)
        entry = dict(pair=0, passed=row['passed'], sha=PAIR)
        with patch.object(audit.seals, '_receipt', return_value=(row, PAIR)), patch.object(
            audit.seals, '_payload', return_value=(None, BINARY)
        ) as payload, patch.object(audit.seals, '_members') as roster:
            self.assertEqual(audit._attempt(PATH, ARM, entry, SOURCE), (outcome, errors))
            names = [s['label']+'.npz' for s in steps if s.get('inherited') is False]
            self.assertEqual(payload.call_count, len(names))
            roster.assert_called_once_with(PATH, files=['audit.json', *names])

    def test_inherited_is_distinct_from_resolved_and_uses_no_binary(self):
        self.attempt([candidate()], 'inherited')
        self.attempt([candidate('resolved')], 'resolved')
        wrong = dict(candidate(), sha=BINARY)
        with self.assertRaisesRegex(ValueError, 'bind the full unchanged parent'):
            self.attempt([wrong], 'inherited')

    def test_copies_cannot_substitute_parent_or_candidate_bytes(self):
        row = dict(arm=ARM, source=SOURCE, passed=True, steps=[candidate('resolved')])
        entry = dict(pair=0, passed=True, sha=PAIR)
        with patch.object(audit.seals, '_receipt', return_value=(row, PAIR)), patch.object(
            audit.seals, '_payload', return_value=(None, SOURCE)
        ):
            with self.assertRaisesRegex(ValueError, 'parent'):
                audit._attempt(PATH, ARM, entry, BINARY)
            with self.assertRaisesRegex(ValueError, 'Changed candidate bytes'):
                audit._attempt(PATH, ARM, entry, SOURCE)

    def test_continuation_and_error_taxonomy(self):
        half = candidate('resolved', label='half', fraction=.5)
        retry = candidate('resolved', label='retry')
        self.attempt([failure(), half, retry], 'resolved', 1)
        self.attempt([failure(), failure('half')], 'unaccepted', 2)
        for detail in ('Incompatible opening stock', 'No fast path in final replay',
                       'Mismatch on scaled leaf update or derivative'):
            with self.assertRaisesRegex(ValueError, 'Opening or acceleration'):
                self.attempt([failure(detail=detail), half, retry], 'resolved', 1)
        with self.assertRaisesRegex(ValueError, 'Unclassified'):
            self.attempt([failure(detail='unknown'), half, retry], 'resolved', 1)
        with self.assertRaisesRegex(ValueError, 'initialized'):
            self.attempt([dict(failure(), trace=[]), half, retry], 'resolved', 1)
        with self.assertRaisesRegex(ValueError, 'continuation'):
            self.attempt([failure()], 'unaccepted', 1)

    def test_branch_layer_or_verdict_substitution_fails(self):
        row = candidate()
        row['checks'][1]['counts'][-1]['positive'] = 0
        with self.assertRaisesRegex(ValueError, 'layer coverage'):
            self.attempt([row], 'inherited')
        row = candidate()
        row['checks'][0]['margins'][0]['over'] = 1
        with self.assertRaisesRegex(ValueError, 'verdict'):
            self.attempt([row], 'inherited')

    def test_signed_b_review_binds_exact_a_index(self):
        origin = [dict(index=SOURCE, review=PAIR)]*4
        roster = audit.guard.base_solver.lag.pairs(0)
        source = dict.fromkeys(roster, SOURCE)
        header = dict(id=611, arm=ARM, rule=RULE, lane=0, origin=origin, sha256_lf=STAMP)
        index = dict(header, entries=[dict(day=d, pair=k, sha=PAIR, passed=True) for d,k in roster])
        review = dict(index=PAIR, edition='B', passed=44)
        with patch.object(audit.seals, '_members'), patch.object(audit, '_attempt', return_value=('inherited',0)):
            with patch.object(audit.seals, '_receipt', side_effect=[(header,SOURCE), (index,PAIR), (review,BINARY)]):
                result = audit._lane(PATH, ARM, RULE, 0, origin, source, STAMP)
            self.assertEqual((result['run_index'],result['review_b'],result['counts']['inherited']), (PAIR,BINARY,44))
            bad = dict(review, edition='A')
            with patch.object(audit.seals, '_receipt', side_effect=[(header,SOURCE), (index,PAIR), (bad,BINARY)]):
                with self.assertRaisesRegex(ValueError, 'B replay receipt'):
                    audit._lane(PATH, ARM, RULE, 0, origin, source, STAMP)

    def test_both_requires_four_passing_bound_lanes(self):
        rosters = [audit.guard.base_solver.lag.pairs(i) for i in range(4)]
        sources = {key:SOURCE for lane in rosters for key in lane}
        receipts = [(dict.fromkeys(lane, PAIR), dict(passed=44)) for lane in rosters]
        with patch.object(audit.seals, '_path'), patch.object(audit.seals, '_members'):
            with patch.object(audit.seals, '_lane', side_effect=receipts) as check:
                _, both = audit._both_source(PATH, RULE, [], sources, STAMP)
            self.assertEqual(check.call_count, 4)
            self.assertEqual(set(both.values()), {PAIR})
            receipts[-1][1]['passed'] = 43
            with patch.object(audit.seals, '_lane', side_effect=receipts):
                with self.assertRaisesRegex(ValueError, 'BOTH lanes must pass'):
                    audit._both_source(PATH, RULE, [], sources, STAMP)

    def test_global_census_routes_source_per_arm(self):
        rosters = [audit.guard.base_solver.lag.pairs(i) for i in range(4)]
        one = dict.fromkeys((k for r in rosters for k in r), SOURCE)
        two = dict.fromkeys(one, PAIR)
        def lane(dest, arm, rule, edition, origin, source, stamp):
            self.assertIs(source, two if arm=='both_half' else one)
            return dict(passed=44, counts=dict(inherited=44,resolved=0,unaccepted=0,recorded_numerical_exceptions=0),
                        pairs=[dict(day=d,pair=k) for d,k in rosters[edition]])
        with patch.object(audit.seals, '_root', side_effect=lambda p: p), patch.object(audit.seals, '_members'), patch.object(
            audit, 'fingerprints', return_value=STAMP
        ), patch.object(audit, '_identity_source', return_value=([], one)), patch.object(
            audit, '_both_source', return_value=([], two)
        ), patch.object(audit, '_lane', side_effect=lane) as check:
            result = audit.collect(PATH, Path('synthetic-both'), Path('synthetic-new'))
        self.assertEqual(check.call_count, 48)
        self.assertEqual((result['lanes'],result['attempts'],result['counts']['inherited']), (48,2112,2112))
        self.assertEqual(result['groups']['both_half'][RULE]['parent'], 607)
        self.assertEqual(result['groups']['half'][RULE]['parent'], 571)


if __name__ == '__main__':
    unittest.main()
