from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.lc_evidence import delivery_closed_storage as closed
from scripts.lc_evidence.record import months


def block(change, nodes=64):
    values = dict.fromkeys(closed.storage.VARIABLES, 0.)
    values.update(physical=change, flexible=change, inherited_adjustment=change)
    return dict(values=values, nodes=nodes, corners=0, positive_multipliers=0,
                errors={'identity': 0.}, log_physical=0.)


def test_no_closure_replica_read_until_both_inherited_editions_are_verified(tmp_path):
    calls = []

    def published():
        calls.append('published')
        return {'id': 495}

    def signed(*_):
        calls.append('closure A/B')
        return {'id': 495}

    def compare(*_):
        calls.append('inheritance A/B')
        return {'cases': {}}

    source = SimpleNamespace(validate=published, certify=lambda base, archive, publish: signed())
    inherit = SimpleNamespace(compare=compare)
    with pytest.raises(ValueError, match='both accepted #523 editions'):
        closed.signed_gate(source, inherit, tmp_path, tmp_path, tmp_path)
    assert calls == ['published']
    for v in 'AB':
        (tmp_path/v).mkdir()
        (tmp_path/v/'audit.json').touch()
    calls.clear()
    assert closed.signed_gate(source, inherit, tmp_path, tmp_path, tmp_path) == ({'id': 495}, {})
    assert calls == ['published', 'inheritance A/B', 'closure A/B']


def test_matching_uses_only_complete_dates_and_equal_setting_weights():
    dates = ['2024-08', '2024-09', '2026-03']
    settings = ['a', 'b']
    opened = {('main', d, s): block(-1. if d != '2024-09' else -9.,
                                    512 if d == '2026-03' else 64)
              for d in dates for s in settings}
    shut = deepcopy(opened)
    del shut['main', '2024-09', 'b']
    shut['main', '2026-03', 'a'] = block(-5., 512)
    result = closed.matched('main', dates, settings, shut, opened)
    assert result['requested_months'] == 3
    assert result['dates'] == ['2024-08', '2026-03']
    assert result['estimates']['495']['mean_by_anchor_output']['flexible'] == -2.
    assert result['estimates']['489']['mean_by_anchor_output']['flexible'] == -1.
    assert result['closed_minus_open']['inherited_adjustment'] == -1.
    assert closed.matched('main', dates, settings, {}, opened)['estimates'] is None


def test_failed_inherited_arm_remains_in_ledger():
    dates = [d for d in months('2024-08', '2026-06') if d != '2025-04']
    failure = '2024-08'
    causes = {d: 'future_condition' if d == failure else 'accepted' for d in dates}
    found = {d: [block(-1., 8**(j+1)) for j in range(4)] for d in dates if d != failure}
    observed = {}
    for d, p in closed.storage.calendar(dates).items():
        item = dict(previous=p, kind='ordinary')
        for label, s, j in [('reset', d, 1), ('inherited', p, 2)]:
            record = {'layer': j, 'outputs': {'primary': {'branches': 8**(j+1), 'mean': [0., 0., 0.]}}}
            item[label] = record if s in found else None
            item[label+'_missing'] = None if s in found else causes[s]
        observed[d] = item
    values, ledger = closed.classify(dates, found, causes, observed)
    assert ('main', '2024-09') in values
    assert ('paired_reset', '2024-09') not in values
    assert ('paired_inherited', '2024-09') not in values
    arm, = [row for row in ledger if row['month'] == '2024-09' and row['window'] == 'paired_inherited']
    assert arm['cause'] == 'future_condition'
    assert arm['companion_cause'] == 'accepted'
    assert not arm['accepted_for_comparison']
