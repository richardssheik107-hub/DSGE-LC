"""Synthetic integration checks for the private #513 quantity ledger."""

import copy
import json
from pathlib import Path
from tempfile import gettempdir
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_quantity_check as check


DEST = Path(gettempdir()).resolve() / 'quantity-check-test'
KEY = check.old.KEYS[0]
SURVEY_PATH = DEST / check.SURVEY_DIR / 'previous_survey.json'
BRANCH = 'negative_open'


def controls():
    state = np.zeros((16, 27))
    state[:, 4] = 10.
    tree = SimpleNamespace(ix=KEY[0], mode=KEY[1], m=SimpleNamespace(
        e=.2, p=SimpleNamespace(inventory_survival=.8)))
    return tree, KEY[2], state, np.zeros((16, 32))


def observation(missing=None):
    return dict(missing=missing or {}, anchored_intervals={
        variant: {'previous_stock': [.2, .2]} for variant in check.VARIANTS
    })


def accounting():
    family = {name: dict(status='contradicted') for name in check.resources.BRANCHES}
    family[BRANCH].update(prior_stock=2., due=1.)
    return dict(status='contradicted', registered_status='contradicted', history_status='contradicted',
                branches=family)


def evaluation():
    z = dict(anchor_verified=True, adjacent=True, resource_status='contradicted',
             resource_history_status='contradicted',
             branches={name: dict(stock_only_status='ineligible') for name in check.resources.BRANCHES})
    z['branches'][BRANCH]['stock_only_status'] = 'contradicted'
    z.update({prefix + stage + 'status': 'contradicted'
              for prefix in check.CHAINS for stage in check.STAGES})
    z['relaxed'] = {key: value for key, value in z.items() if key != 'anchor_verified'}
    return z


def ledgers(complete=False):
    pre, stored = {}, {}
    for i, mode, month in check.old.KEYS:
        key = i, mode, month
        tested = complete and key == KEY
        outcome = 'complete' if tested else 'missing_pair'
        pre[key] = dict(ix=str(i), mode=mode, month=month, outcome=outcome,
                        detail='' if tested else 'missing_pair',
                        plan='0' if tested else '', portfolio='0' if tested else '',
                        **dict.fromkeys(check.resources.SIGNED, 'contradicted' if tested else ''))
        stored[key] = dict(ix=str(i), mode=mode, month=month, outcome=outcome,
                           **{name: 'contradicted' if tested else 'not_tested' for name in check.resources.STATUSES},
                           evidence=check.pack(accounting()) if tested else '')
    return pre, stored


def entries(complete=False):
    for i, mode, month in check.old.KEYS:
        if complete and (i, mode, month) == KEY:
            yield controls()
        else:
            yield SimpleNamespace(ix=i, mode=mode), month, None, None, 'missing_pair'


def genuine_ledger(family, item, prior):
    return ledgers(complete=True)[1][check.row_key(prior)]


class QuantityCheck(unittest.TestCase):
    def test_standalone_stock_remains_tested_on_earlier_rejections(self):
        before, ledger = ledgers(complete=True)
        measured = {month: observation() for month in check.old.MONTHS}
        with (
            patch.object(check.resources, 'inspect', side_effect=genuine_ledger),
            patch.object(check.quantity, 'evaluate_row', side_effect=lambda *_: evaluation()) as evaluate,
        ):
            table = check.collect(489, entries(complete=True), before, ledger, measured)
        self.assertEqual(len(table), 104)
        self.assertEqual([call.args[-1] for call in evaluate.call_args_list], list(check.VARIANTS))
        self.assertTrue(all(call.args[3] == accounting() for call in evaluate.call_args_list))
        result = check.summary(table, before, ledger, measured)
        self.assertEqual(result['outcomes'], {'complete': 1, 'missing_pair': 103})
        for variant in check.VARIANTS:
            case = result['variants'][variant]
            self.assertEqual(case['stock_tested_cases'], 1)
            self.assertEqual(case['stock_tested_after_upstream_rejection'], 1)
            self.assertEqual(case['stock_branches'], {'contradicted': 1})
            self.assertEqual(case['stock_cases_all_tested_contradicted'], 1)
            self.assertEqual(sum(case['incremental'].values()), 0)
            self.assertEqual(case['relaxed']['status:contradicted'], 1)

    def test_all_missing_and_no_survey_do_not_abort_replay(self):
        before, ledger = ledgers()
        with (
            patch.object(check.resources, 'inspect', side_effect=lambda f, e, prior: ledger[check.row_key(prior)]),
            patch.object(check.quantity, 'evaluate_row') as evaluate,
        ):
            table = check.collect(495, entries(), before, ledger, {})
        evaluate.assert_not_called()
        summary = check.summary(table, before, ledger, {})
        self.assertEqual(summary['n'], 104)
        self.assertEqual(summary['outcomes'], {'missing_pair': 104})
        self.assertEqual(summary['missing_observations']['plan'], {'missing_survey_opening': 104})

    def test_missing_plan_is_preserved_even_when_stock_remains_testable(self):
        measured = observation({'plan': 'no_same_vintage_observation'})
        before, ledger = ledgers(complete=True)
        with (
            patch.object(check.resources, 'inspect', return_value=ledger[KEY]),
            patch.object(check.quantity, 'evaluate_row', side_effect=lambda *_: evaluation()),
        ):
            row = check.case(489, controls(), before[KEY], ledger[KEY], measured)
        self.assertEqual(json.loads(row['missing']), {'plan': 'no_same_vintage_observation'})
        self.assertEqual(json.loads(row['evidence'])[check.VARIANTS[0]]['standalone_stock']['reason'], 'tested')

    def test_case_rejects_stale_504_replay_before_quantity_evaluation(self):
        before, ledger = ledgers(complete=True)
        stale = dict(ledger[KEY], status='compatible')
        with (
            patch.object(check.resources, 'inspect', return_value=ledger[KEY]),
            patch.object(check.quantity, 'evaluate_row') as evaluate,
        ):
            with self.assertRaisesRegex(ValueError, 'Same original #504'):
                check.case(489, controls(), before[KEY], stale, observation())
            evaluate.assert_not_called()

    def test_missing_or_duplicate_case_cannot_be_certified(self):
        before, ledger = ledgers()
        stream = list(entries())
        with patch.object(check.resources, 'inspect', side_effect=lambda f, e, prior: ledger[check.row_key(prior)]):
            with self.assertRaisesRegex(ValueError, 'All 104'):
                check.collect(489, stream[:-1], before, ledger, {})
            with self.assertRaisesRegex(ValueError, 'distinct opening'):
                check.collect(489, [*stream, stream[-1]], before, ledger, {})

    def test_comparison_refuses_one_changed_missing_reason_in_replica(self):
        before, ledger = ledgers()
        measured = {month: observation({'plan': 'absent'}) for month in check.old.MONTHS}
        with patch.object(check.resources, 'inspect', side_effect=lambda f, e, prior: ledger[check.row_key(prior)]):
            table = check.collect(489, entries(), before, ledger, measured)
        tainted = copy.deepcopy(table)
        tainted[0]['missing'] = check.pack({'plan': 'changed'})
        pinned = dict(path=str(SURVEY_PATH), sha256='test')
        audit = dict(id=513, source=489, binding={}, survey=pinned, local_sha256={check.TABLE: 'fake'})
        with (
            patch.object(check.resources, 'compare', return_value={'source': 489}),
            patch.object(check, 'read', side_effect=lambda p: dict(audit, version=p.parent.name[-1])),
            patch.object(check, 'check_hashes'),
            patch.object(check, 'upstream', return_value=(before, ledger, {})),
            patch.object(check, 'survey_input', return_value=(measured, pinned)),
            patch.object(check, 'rows', side_effect=[table, table]) as rows,
        ):
            self.assertTrue(check.compare(DEST, 489)['replicas_match'])
            rows.side_effect = [table, tainted]
            with self.assertRaisesRegex(ValueError, 'missing survey inputs'):
                check.compare(DEST, 489)

    def test_run_wires_only_one_version_and_never_accepts_wrong_archive(self):
        before, ledger = ledgers()
        source = dict(path=str(SURVEY_PATH), sha256='digest')
        archive = DEST / 'closure'
        signed = {'upstream': 'binding'}
        with (
            patch.object(check, 'upstream', return_value=(before, ledger, signed)),
            patch.object(check, 'survey_input', return_value=({}, source)),
            patch.object(check, 'fingerprints', return_value={}),
            patch.object(check, 'digest', return_value='digest'),
            patch.object(check.cv, 'families', return_value=iter(())) as families,
            patch.object(check, 'collect', return_value=[]),
            patch.object(check, 'summary'),
            patch.object(check, 'private_directory') as private_directory,
            patch.object(check, 'finish'),
        ):
            with self.assertRaises(ValueError):
                check.run(DEST, DEST, DEST, 489, 'A', archive)
            with self.assertRaises(ValueError):
                check.run(DEST, DEST, DEST, 495, 'B')
            check.run(DEST, DEST, DEST, 495, 'B', archive)
            families.assert_called_once_with(DEST, DEST, archive, 'B', 495)
            private_directory.assert_called_once_with(DEST / 'quantityB')

    def test_refuses_repository_destination_before_any_upstream_access(self):
        with patch.object(check, 'upstream') as upstream:
            with self.assertRaises(ValueError):
                check.run(DEST, DEST, check.ROOT / 'local' / 'quantity-test', 489, 'A')
            with self.assertRaises(ValueError):
                check.compare(check.ROOT / 'local' / 'quantity-test', 489)
        upstream.assert_not_called()


if __name__ == '__main__':
    unittest.main()
