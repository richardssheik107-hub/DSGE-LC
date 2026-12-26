from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.lc_evidence import delivery_lag_report as report
from scripts.lc_evidence.record import digest, fingerprints, read, write_json


def sealed_pairs(failed=None):
    return {(d, k): dict(day=d, pair=k, passed=(d, k) != failed, receipt='a'*64)
            for d in report.DAYS for k in range(8)}


def test_four_signed_lanes_and_pair_order(tmp_path):
    inputs = {'ix': 1, 'mode': 'free', 'id': 571}
    all_pairs = sealed_pairs((report.DAYS[0], 0))
    for lane, folder in enumerate(report.lane_paths(tmp_path, 1, 'free')):
        entries = [all_pairs[key] for key in report.src.pairs(lane)]
        index = folder/'index.json'
        write_json(index, dict(**inputs, lane=lane, items=entries))
        write_json(folder/'review.json', dict(first=digest(index), edition='B',
                                              accepted=sum(z['passed'] for z in entries)))
    observed, proofs = report.attest(tmp_path, 1, 'free', inputs)
    assert observed == all_pairs
    assert len(proofs) == 4
    corrupted_index = report.lane_paths(tmp_path, 1, 'free')[0]/'index.json'
    data = read(corrupted_index)
    data['items'].reverse()
    corrupted_index.write_text(json.dumps(data), encoding='utf8')
    with pytest.raises(ValueError, match='lane order'):
        report.attest(tmp_path, 1, 'free', inputs)


def test_relabel_identifies_old_family_without_touching_measurements_or_hash_names():
    value = {'scored': dict(id=559, family=558, arms={'558': {'value': 558}},
                           contrasts={'544_to_558': {'mae_558': .05}}),
             'sha256_lf': {'references/ref558.json': 'feed558b'}}
    published = report.relabel(value)
    assert published['scored'] == dict(id=559, family=571, arms={'571': {'value': 558}},
                                       contrasts={'544_to_571': {'mae_571': .05}})
    assert published['sha256_lf'] == value['sha256_lf']
    assert value['scored']['family'] == 558
    with pytest.raises(ValueError, match='duplicate output keys'):
        report.relabel({'558': None, '571': None})


@pytest.mark.parametrize('complete', (False, True))
def test_loader_and_disclosure_use_identical_full_rule_gate(tmp_path, monkeypatch, complete):
    failed = None if complete else (report.DAYS[0], 3)
    sealed = sealed_pairs(failed)
    trees = [np.zeros((1, 27))]
    controls = [np.zeros((1, 32))]
    terms = {d: dict(response={'nearest': {'control': [0., 0.]}}) for d in report.DAYS}
    panel = object()

    def source(d, k):
        return dict(id=571, day=d, sign=2*k+1, layer=2 if d == '2026-03' else 1), trees, controls

    def load(_t, _p, key, _verify):
        k = (key['sign']-1)//2
        ok = sealed[key['day'], k]['passed']
        scans = [dict(scan=dict(branches=9360, initial=0., raw=0., scaled=0.)) for _ in range(2)]
        return dict(passed=ok, steps=[dict(label='direct', checks=scans)]), ((trees, controls) if ok else None)

    def score(_t, loader, _info, raw, _base):
        assert raw is panel
        for d, k in sealed:
            loader(d, k)
        missing = {} if complete else {failed[0]: {'missing_pairs': [failed[1]]}}
        dates = [d for d in report.DAYS if d not in missing]
        return dict(id=559, family=558, conditioning_fit=dict(n=len(dates), monthly=dict.fromkeys(dates)),
                    coverage=dict(targets=22, dates=dates, missing=missing), arms={'558': {}})

    def collect(_t, _x, _v, _X, _V, j):
        assert j in (1, 2)
        return object()

    def physical(records, scored, raw):
        assert raw is panel and scored['family'] == 558 and set(records) == set(report.DAYS)
        assert sum(map(len, records.values())) == (176 if complete else 175)
        if failed:
            assert failed[1] not in records[failed[0]]
        return dict(covered=22 if complete else 21, diagnostics={'571': {}} if complete else None)

    def fit(proposal, monthly):
        assert complete and proposal == terms and set(monthly) == set(report.DAYS)
        return {'months': 22}

    monkeypatch.setattr(report.src, 'prepare', lambda *_: (None, source, {'local': 'signed'}, None, terms))
    monkeypatch.setattr(report, 'attest', lambda *_: (sealed, [{}, {}, {}, {}]))
    monkeypatch.setattr(report.src.prev.old.a, 'setup', lambda *_: (None, {}))
    monkeypatch.setattr(report.score.seq.market, 'panel', lambda *_: panel)
    monkeypatch.setattr(report, 'digest', lambda _: 'a'*64)
    monkeypatch.setattr(report.src.prev, 'load', load)
    monkeypatch.setattr(report.src.prev, 'identity', lambda *_: None)
    monkeypatch.setattr(report.score, 'score', score)
    monkeypatch.setattr(report.score, 'summary', lambda _: {'arms': {'558': {}}})
    monkeypatch.setattr(report.physical, 'collect', collect)
    monkeypatch.setattr(report.physical, 'summary', physical)
    monkeypatch.setattr(report.distance, '_counts', fit)

    a, b = [report.evaluate(tmp_path, 1, 'free', v) for v in 'AB']
    assert a == b and a['id'] == 572 and a['scored']['family'] == 571
    for v in 'AB':
        assert read(tmp_path/'载荷核查572'/'i1_free'/v/'audit.json') == a
    release = report.projection(a)
    assert release['audit'] == dict(attempts=176, accepted=176 if complete else 175,
                                    complete_months=22 if complete else 21)
    if complete:
        assert release['market'] == {'arms': {'571': {}}}
        assert release['conditioning'] == {'months': 22}
    else:
        assert all(release[k] is None for k in ('numerical', *report.ECONOMICS))


def test_portable_partial_rule_rejects_any_economic_or_peak_payload():
    short = dict(audit=dict(attempts=176, accepted=175, complete_months=21),
                 numerical=None, market=None, conditioning=None, physical=None)
    q = dict(id=572, family=571, groups={f'i{i}_{m}': deepcopy(short) for i, m in report.DESIGNS},
             sha256_lf=fingerprints(report.FILES))
    report.portable(q)
    for key in ('market', 'numerical', 'conditioning', 'physical'):
        q['groups']['i1_free'][key] = {}
        with pytest.raises(ValueError, match='coverage counts only'):
            report.portable(q)
        q['groups']['i1_free'][key] = None


def test_public_path_stays_in_validation():
    assert report.PUBLIC == Path(report.ROOT/'docs/validation/lc_evidence_delivery_lag_report_20261226.json')


def test_portable_complete_rule_binds_571_labels_and_summary_counts():
    comparison = {k: 0 for k in report.MARKET.release.GROUPS}
    arm = dict(price_up=0, stock_down=0, price_output_quadrants={'0,0': 22},
               scopes={name: {k: comparison for k in ('direction_hits', 'days_any_branch', 'days_all_branches')}
                       for name in report.MARKET.SCOPES})
    market = dict(targets=22, common_months=22, conditioning_fit={'basis': 0},
                  arms=dict.fromkeys(report.MARKET.ARMS, arm),
                  contrasts={f'{a}_to_{b}': dict.fromkeys(report.MARKET.SCOPES, None)
                             for a, b in report.MARKET.CONTRASTS})
    full = dict(audit=dict(attempts=176, accepted=176, complete_months=22),
                numerical=dict(retries=1, branches=176*18720, max_initial=0., max_raw=0., max_scaled=0.),
                market=market, conditioning={'months': 22},
                physical=dict(expected=22, covered=22, missing=0,
                              diagnostics={k: {} for k in ('544', '571', 'difference', 'net_exit')}))
    q = dict(id=572, family=571, groups={f'i{i}_{m}': deepcopy(full) for i, m in report.DESIGNS},
             sha256_lf=fingerprints(report.FILES))
    report.portable(q)
    q['groups']['i1_free']['market']['arms']['558'] = q['groups']['i1_free']['market']['arms'].pop('571')
    with pytest.raises(ValueError, match='family 558'):
        report.portable(q)
