"""#783. Existing BOTH-rule check for the #781 centered error supports."""
import hashlib
from math import fsum
from pathlib import Path

import numpy as np

from . import dispatch_error_support as support, dispatch_pool as pool
from .record import ROOT, digest, fingerprints, read, require


FILES = list(dict.fromkeys([*support.FILES, support.PUBLIC, Path(__file__).resolve()]))
RULES = ('i1_near', 'i1_free', 'i3_near', 'i3_free')
DAYS = support.DAYS
GROUPS = dict(four=(0, 1, 2, 3), spot_basis=(0, 3), spot_output_stock=(0, 1, 2))
MODES = support.MODES


def _signed_rule(root, rule, levels, truth):
    score_path = root/'score608/both'/(rule+'.json')
    hull_path = root/'hull617'/(rule+'.json')
    pool_path = root/'pool625.json'
    score, hull, census = map(read, (score_path, hull_path, pool_path))
    score_sha, hull_sha = digest(score_path), digest(hull_path)
    require(census['id'] == 625 and census['sha256_lf'] == fingerprints(pool.FILES)
            and census['sources'][rule] == hull_sha, 'Certified #625 arm')
    require(hull['id'] == 617 and hull['rule'] == rule and hull['pilot'] is False
            and hull['sha256_lf'] == fingerprints(pool.hull.FILES)
            and hull['seals']['both'] == score_sha, 'Certified #617 order and original #608 score')
    require((score['id'], score['arm'], score['rule']) == (608, 'both', rule)
            and score['sha256_lf'] == fingerprints(support.forecast.market.FILES)
            and tuple(score['status']) == tuple(score['means']) == DAYS
            and all(v == ['accepted']*8 for v in score['status'].values()),
            'All original BOTH openings qualified')
    for day, a, y in zip(DAYS, levels, truth, strict=True):
        addr = np.vstack((a, y)).astype('<f8', copy=False)
        actual = hashlib.sha256(addr.tobytes()).hexdigest()
        expected = hull['details']['both']['steel'][day]['free']['branch_target_hash']
        require(actual == expected, 'Ordered address rows and common market target')
        np.testing.assert_allclose(a.mean(axis=0), score['means'][day], atol=1.e-10, rtol=0.)
    return dict(score608=score_sha, hull617=hull_sha, pool625=digest(pool_path))


def score_rule(levels, truth, days=DAYS):
    """One common realized address per month, with each rule's own centers."""
    shape = tuple((512 if d == '2026-03' else 64, 4) for d in days)
    require(tuple(a.shape for a in levels) == shape and truth.shape == (len(days), 4)
            and all(np.isfinite(a).all() for a in levels) and np.isfinite(truth).all(),
            'Complete common-score market addresses')
    clock = tuple(map(support.month, days))
    center = np.array([[fsum(col)/len(col) for col in a.T] for a in levels])
    observed = truth-center
    innovations = tuple(a-m for a, m in zip(levels, center, strict=True))
    positive = (observed[:, 0] > 0.) & (observed[:, 3] > 0.)
    summary, details = {}, {}
    for mode, tolerance in zip(MODES, (0., support.BAND), strict=True):
        masks = [support.matches(a, y, tolerance)
                 for a, y in zip(innovations, observed, strict=True)]
        groups, monthly = {}, {}
        for key, columns in GROUPS.items():
            events = [s[:, columns].all(axis=1) for s in masks]
            groups[key], monthly[key] = support.summarize(events, clock)
        no_pb = tuple(n == 0 for n in monthly['spot_basis'])
        no_four = tuple(n == 0 for n in monthly['four'])
        both_positive_misses = [day for day, miss, ok in zip(days, no_pb, positive, strict=True)
                                if miss and ok]
        counts = {k: dict(monthly=v['months'], shared=v['calendar']['maximum'],
                          maximizing_paths=v['calendar']['maximizing_paths']) for k, v in groups.items()}
        summary[mode] = dict(groups=counts, pb_both_positive_months=int(positive.sum()),
                             pb_both_positive_misses=len(both_positive_misses))
        details[mode] = dict(groups=groups, matching_rows=monthly,
                             pb_monthly_misses=[d for d, miss in zip(days, no_pb, strict=True) if miss],
                             four_monthly_misses=[d for d, miss in zip(days, no_four, strict=True) if miss],
                             pb_both_positive_misses=both_positive_misses)
    return summary, dict(centers=center.tolist(), target_errors=observed.tolist(),
                         pb_both_positive_months=[d for d, ok in zip(days, positive, strict=True) if ok],
                         modes=details)


def signature():
    return support.canonical(fingerprints(FILES))


def verify(public):
    require(public.keys() == {'source', 'private_sha', 'months', 'addresses_per_rule', 'rules'}
            and public['source'] == signature() and len(bytes.fromhex(public['private_sha'])) == 32
            and public['months'] == 22 and public['addresses_per_rule'] == 1856
            and public['rules'].keys() == set(RULES), 'Signed aggregate with full rule coverage')
    for row in public['rules'].values():
        require(row.keys() == set(MODES), 'Strict and relaxed arms')
        for arm in row.values():
            require(arm.keys() == {'groups', 'pb_both_positive_months', 'pb_both_positive_misses'}
                    and arm['groups'].keys() == GROUPS.keys(), 'Three coordinate groups')
            for v in arm['groups'].values():
                require(v.keys() == {'monthly', 'shared', 'maximizing_paths'}
                        and type(v['monthly']) is type(v['shared']) is int
                        and 0 <= v['shared'] <= v['monthly'] <= 22
                        and type(v['maximizing_paths']) is str
                        and 0 < int(v['maximizing_paths']) <= 8**25, 'Valid monthly and shared maxima')
            positive, misses = (arm[k] for k in ('pb_both_positive_months', 'pb_both_positive_misses'))
            require(type(positive) is type(misses) is int
                    and 0 <= misses <= min(positive, 22-arm['groups']['spot_basis']['monthly'])
                    and positive <= 22, 'Double-positive mismatches remain within the pair failures')
            require(all(arm['groups']['four'][k] <= arm['groups'][name][k]
                        for name in ('spot_basis', 'spot_output_stock') for k in ('monthly', 'shared')),
                    'Four-coordinate scope nests in either projection')
        a, b = row['strict'], row['relaxed']
        require(a['pb_both_positive_months'] == b['pb_both_positive_months']
                and a['pb_both_positive_misses'] >= b['pb_both_positive_misses']
                and all(a['groups'][name][k] <= b['groups'][name][k]
                        for name in GROUPS for k in ('monthly', 'shared')),
                'Relaxed error bounds enlarge address support')
    return support.canonical(public)


def calculate(study, lab, edition):
    """Read signed inputs and return JSON-safe public aggregates and private rows."""
    study, lab = Path(study).resolve(), Path(lab).resolve()
    require(edition in ('A', 'B') and lab.is_dir() and lab.is_relative_to(study)
            and not lab.is_relative_to(ROOT) and tuple(pool.RULES) == RULES, 'Registered private lab')
    prior = read(support.PUBLIC)
    prior_sha = support.verify(prior)
    require(read(lab/'support781'/f'summary{edition}.json') == prior,
            'Original full-sample #781 source edition agrees')
    data = support.forecast.load(study, edition)
    root = study/'交付与货权_20261227'
    truth, archived = support.forecast.trace.load(root)
    np.testing.assert_array_equal(truth, data['actual'])
    rules, private_rules, receipts = {}, {}, {}
    for rule in RULES:
        levels = tuple(a[:, :4] for a in archived['both_'+rule])
        receipts[rule] = _signed_rule(root, rule, levels, truth)
        rules[rule], private_rules[rule] = score_rule(levels, truth)
        if rule == 'i1_near':
            for signed, selected in zip(data['branches'], levels, strict=True):
                np.testing.assert_array_equal(signed, selected)
            for mode in MODES:
                for key, cols in GROUPS.items():
                    original_key = '+'.join(support.AXES[k] for k in cols)
                    item = private_rules[rule]['modes'][mode]['groups'][key]
                    require(item == prior['modes'][mode]['subsets'][original_key],
                            'Original D exactly reproduces the #781 path distributions')
    private = dict(prior781=prior_sha, input_sha256=data['sha256'], receipts=receipts,
                   dates=list(DAYS), groups={key: [support.AXES[k] for k in cols]
                                            for key, cols in GROUPS.items()},
                   rules=private_rules)
    public = dict(source=signature(), private_sha=support.canonical(private), months=len(DAYS),
                  addresses_per_rule=1856, rules=rules)
    verify(public)
    return public, private
