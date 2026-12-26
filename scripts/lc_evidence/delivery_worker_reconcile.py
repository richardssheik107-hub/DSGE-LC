"""#581. Read-only reconciliation of #558, #575, #576 and the capped #577 continuation."""
import argparse
import json
import math
from pathlib import Path

from . import delivery_worker_extension as ext
from .record import ROOT, check_hashes, digest, fingerprints, read, require

report, w = ext.report, ext.w
REG = ROOT/'references/lc_evidence_delivery_worker_reconcile_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_worker_reconcile_20261226.json'
FILES = list(dict.fromkeys([*ext.FILES, report.PUBLIC, ext.PUBLIC, REG, Path(__file__).resolve()]))
RAW = w.RAW
threshold = report.independent.ck.threshold
PEAKS = report.PEAKS
SCANS = PEAKS[1:]
LIMITS = ('raw', 'scaled', 'leaf_raw', 'leaf_scaled')
STATUS = ('accepted', 'numerical', 'other_checks')
AXES = report.market.market.FIELDS
FLAGS = ('nonpositive', 'over', 'worker_over', 'worker_old_over', 'worker_negative')
RULES = {f'i{i}_{m}': (i, m) for i, m in report.RULES}


def same(a, b):
    """JSON equality with boolean and integer types distinguished."""
    def packed(v):
        return json.dumps(v, sort_keys=True, allow_nan=False, separators=(',', ':'))
    require(packed(a) == packed(b), 'Different receipt or summary')


def fields(row, names):
    keys = names.split() if isinstance(names, str) else names
    require(type(row) is dict and set(row) == set(keys), 'Unexpected or missing fields')


def number(v):
    require(type(v) in (int, float) and math.isfinite(v), 'Finite scalar')
    return v


def count(v, n):
    require(type(v) is int and 0 <= v <= n, 'Count within denominator')
    return v


def counts(row, names, n):
    fields(row, names)
    for v in row.values():
        count(v, n)


def levels(rows):
    """Count each stored node once. W, D and inherited W have distinct screens."""
    require(len(rows) == 5, 'All four transitions and endpoint')
    bad = False
    for j, a in enumerate(rows):
        n = 8**j
        fields(a, 'month n min_debt net gross over binding nonpositive zero worker_nodes worker_binding '
                  'worker_over worker_old_over worker_negative worker_positive worker_min_slack '
                  'worker_min_gap worker_max_gap worker_kind')
        require(count(a['month'], 4) == j and count(a['n'], n) == count(a['worker_nodes'], n) == n
                and a['worker_kind'] == ('absorption' if j == 4 else 'multiplier'), 'Layer and worker role')
        for k in (*FLAGS, 'binding', 'zero', 'worker_binding', 'worker_positive'):
            count(a[k], n)
        for k in ('min_debt', 'net', 'gross', 'worker_min_slack', 'worker_min_gap', 'worker_max_gap'):
            number(a[k])
        require(a['worker_old_over'] == (8*rows[j-1]['worker_over'] if j else 0)
                and a['worker_negative']+a['worker_positive'] <= n
                and a['worker_min_gap'] <= a['worker_max_gap']
                and (a['worker_min_gap'] < -RAW) == bool(a['worker_negative'])
                and (a['worker_max_gap'] > RAW) == bool(a['worker_positive'])
                and (a['net'] <= 0) == bool(a['nonpositive']), 'Inherited debt, dual and fee signs')
        for minimum, over, binding in (('min_debt', 'over', 'binding'),
                                       ('worker_min_slack', 'worker_over', 'worker_binding')):
            require(a[binding]+a[over] <= n and (a[minimum] < -RAW) == bool(a[over])
                    and (a[over] or (a[minimum] <= RAW) == bool(a[binding])), 'Debt face counts')
        bad |= any(a[k] for k in FLAGS)
    return bad, sum(a['worker_binding'] for a in rows[:-1]), rows[-1]['worker_binding']


def branch(z, sign):
    """Rebuild #574's conjunction from the named tests, never just a passed flag."""
    fields(z, 'sign scan margins limit passed')
    require(count(z['sign'], 15) == sign, 'Signed collateral order')
    sc = z['scan']
    fields(sc, (*SCANS, 'failed', 'bad', 'minimum', 'branches', 'plan_inherited',
                'worker_dynamic_binding', 'worker_leaf_binding'))
    bad, dynamic, leaf = levels(z['margins'])
    require(count(sc['branches'], 9360) == 9360 and count(sc['worker_dynamic_binding'], 585) == dynamic
            and count(sc['worker_leaf_binding'], 4096) == leaf, 'Complete branches and binding counts')
    low, failed = sc['bad'], sc['failed']
    require(type(failed) is dict and type(low) is dict
            and set(low) <= {'collateral', 'wealth', 'strict', 'consumption_cap'}
            and all(number(v) <= 0 for v in low.values())
            and all(number(v) > threshold(k) for k, v in failed.items()), 'Signed failures only')
    minimum = number(sc['minimum'])
    require(minimum == min(low.values()) if low else minimum > 0, 'Strict minima')
    for k in SCANS:
        v = number(sc[k])
        require(v >= 0 and ((v > threshold(k)) == (k in failed))
                and (k not in failed or failed[k] == v), 'Named maximum and failure disagree')
    require(0 <= number(sc['plan_inherited']) <= failed.get('transition', threshold('transition')),
            'Plan inheritance included in transition error')
    limit = number(z['limit'])
    require(limit >= max(sc['raw'], sc['scaled'])
            and (limit <= RAW or limit == max(failed.get(k, 0.) for k in LIMITS)),
            'Dynamic and terminal residual envelope')
    passed = limit <= RAW and not (low or failed or bad)
    require(z['passed'] is passed, 'Contradictory signed status')
    return passed


def gate(a, b, sign):
    fields(b, 'passed checks')
    checks = b['checks']
    require(type(checks) is list and a['sign'] == sign, 'Matched representative')
    if 'failure' in a:
        require(not checks and b['passed'] is False, 'Failed solves cannot be accepted')
        return 'numerical'
    require(len(checks) == 2 and number(a['limit']) >= 0, 'Both collateral signs and finite residual')
    flags = [branch(z, sign-j) for j, z in enumerate(checks)]
    ok = a['limit'] <= RAW and all(flags)
    require(b['passed'] is ok, 'Independent pair decision')
    return 'numerical' if a['limit'] > RAW else 'accepted' if ok else 'other_checks'


def trace(a, previous=None):
    """Validate each actual step, including the restart's entire initial merit record."""
    rows = a['trace']
    failed = 'failure' in a
    require(type(rows) is list and len(rows) <= 19 and (rows or (failed and previous is None)),
            'At most eighteen iterations')
    for j, item in enumerate(rows):
        fields(item, 'alpha step raw score limit merit')
        require(number(item['alpha']) in ((0.,) if j == 0 else tuple(2.**(-i) for i in range(11)))
                and 0 <= number(item['step']) <= (1. if j else 0.), 'Registered move and halving')
        raw, score = item['raw'], item['score']
        require(len(raw) == len(score) == 5 and all(number(v) >= 0 for v in raw+score)
                and number(item['limit']) == max(*raw, *score)
                and max(*raw, score[-1]) <= number(item['merit']) <= item['limit']
                and (j == len(rows)-1 or item['limit'] > 1.e-10), 'Iteration metrics and stopping rule')
    if previous is not None:
        require(eligible(previous), 'Restart only a capped numerical failure')
        same(rows[0], dict(previous['trace'][-1], alpha=0., step=0.))
    if not failed:
        steps = len(rows)-1
        require(a['limit'] == rows[-1]['limit'] and (steps == 18 or a['limit'] <= 1.e-10),
                'No early exit above internal threshold')
        # At H=4 each iteration uses ceil(4096/84) leaves and 1+1+7+52 parent blocks.
        checked = sum(k % 128 == 0 or k % 49 == 48 for k in range(49*steps))
        same(a['counters'], dict(blocks=49*steps, checked=checked, parents=61*steps))


def eligible(a):
    return not a['preserved'] and 'failure' not in a and a['limit'] > RAW and len(a['trace']) == 19


def receipt(path, expected=None):
    stamp = digest(path)
    require(expected is None or stamp == expected, 'Wrong signed receipt')
    data = read(path)
    require(digest(path) == stamp, 'Receipt changed while reading')
    return data, stamp


def candidate(path, day, k, hashes, meta, previous=None):
    a, _ = receipt(path/'audit.json', hashes[0])
    b, _ = receipt(path/'check.json', hashes[1])
    same({key: a[key] for key in meta}, meta)
    extra = {'limit', 'artifact'}
    if 'failure' in a:
        require(not a['preserved'] and type(a['failure']) is str and a['failure'], 'Explicit solve failure')
        extra = {'failure', 'message', 'trace'}
    elif not a['preserved']:
        extra |= {'trace', 'counters'}
    fields(a, set(meta) | extra)
    require(type(a['preserved']) is bool and a['day'] == day and a['sign'] == 2*k+1, 'Original key')
    artifact = path/'worker.npz'
    require(artifact.is_file() == (not a['preserved'] and 'failure' not in a), 'Exactly one source of controls')
    if artifact.is_file():
        require(digest(artifact) == a['artifact'], 'Unchanged worker controls')
    if a['preserved']:
        require(previous is None and a['artifact'] == a['seed'] and a['seed'], 'Original decision retained')
    else:
        trace(a, previous)
    return a, b, gate(a, b, 2*k+1)


def baseline(folder, entry, history):
    a, stamp = receipt(folder/'audit.json', entry['receipt'])
    day, k = entry['day'], entry['pair']
    key, steps = a['key'], a['steps']
    month, layer = report.market.market.opening(day)
    same({name:key[name] for name in history}, history)
    require((key['day'], key['sign'], key['month'], key['layer']) == (day, 2*k+1, month, layer-1)
            and type(entry['passed']) is bool and a['passed'] is entry['passed']
            and 1 <= len(steps) <= 3
            and [z['label'] for z in steps] == ['direct', 'half', 'retry'][:len(steps)],
            'Original displacement, calendar and attempt sequence')
    selected = steps[-1] if a['passed'] else steps[0]
    seed = selected.get('artifact')
    if a['passed']:
        require(seed and selected['label'] != 'half' and len(selected['checks']) == 2
                and all(z['passed'] is True for z in selected['checks']), 'Preserved verified full shift')
    if seed is not None:
        require(digest(folder/(selected['label']+'.npz')) == seed, 'Source seed hash')
    return dict(original=stamp, day=day, sign=2*k+1, preserved=a['passed'], seed=seed)


def lane_rows(base, i, mode, lane, history, proofs):
    old, primary, continuation = ext.folders(base, i, mode, lane)
    keys = w.pairs(lane)
    tables, seals = [], []
    for path in (old, primary, continuation):
        table, index = receipt(path/'index.json')
        seal, _ = receipt(path/'review.json')
        require(seal['first'] == index, 'Review binds the index')
        tables.append(table)
        seals.append(seal)
    original, worker, follow = tables
    a, b, c = seals
    same(original, dict(**history, lane=lane, items=original['items']))
    same(a, dict(first=digest(old/'index.json'), edition='B', accepted=sum(z['passed'] for z in original['items'])))
    same(worker, dict(id=575, history=history, lane=lane, sha256_lf=proofs[575], items=worker['items']))
    same(b, dict(first=digest(primary/'index.json'), edition='B', sha256_lf=proofs[574], items=b['items']))
    same(follow, dict(id=577, source=digest(primary/'index.json'), sha256_lf=proofs[577], items=follow['items']))
    same(c, dict(first=digest(continuation/'index.json'), checks=c['checks']))
    for ledger in (original, worker, b):
        same([(v['day'], v['pair']) for v in ledger['items']], keys)
    pending = list(zip(follow['items'], c['checks'], strict=True))
    cursor = 0
    rows = {}
    for (d, k), source, trial, signed in zip(keys, original['items'], worker['items'], b['items'], strict=True):
        name = Path(d)/f'pair{k}'
        meta = baseline(old/name, source, history)
        prior = candidate(primary/name, d, k, (trial['receipt'], signed['receipt']), meta)
        require(trial['preserved'] is meta['preserved'] and signed['passed'] is prior[1]['passed'],
                'Stage one retains original verdict')
        new = None
        if eligible(prior[0]):
            require(cursor < len(pending), 'Missing continuation')
            row, check = pending[cursor]
            cursor += 1
            same(row, dict(day=d, pair=k, receipt=row['receipt']))
            meta = dict(original=trial['receipt'], day=d, sign=2*k+1, preserved=False, seed=None)
            new = candidate(continuation/name, d, k, (row['receipt'], check), meta, prior[0])
        else:
            require(not (continuation/name/'audit.json').exists(), 'No unrecorded continuation')
        rows[d, k] = prior, new
    require(cursor == len(pending), 'Extra continuation')
    return rows


def binding(b):
    return tuple(any(z['scan'][k] for z in b['checks'])
                 for k in ('worker_dynamic_binding', 'worker_leaf_binding'))


def financial(checks):
    """A strict minimum can duplicate F collateral. Never infer a second breach from that tie."""
    collateral = wealth = other = False
    for z in checks:
        sc = z['scan']
        bad = sc['bad']
        collateral |= 'collateral' in bad
        wealth |= 'wealth' in bad
        other |= bool(sc['failed'] or 'consumption_cap' in bad or
                      ('strict' in bad and bad['strict'] < bad.get('collateral', math.inf)) or
                      any(row[k] for row in z['margins'] for k in FLAGS))
    return dict(collateral=collateral, wealth=wealth, both=collateral and wealth,
                neither=not (collateral or wealth), other_evidence=other)


def tally(records):
    result = dict.fromkeys(STATUS, 0)
    for _, _, status in records:
        result[status] += 1
    return result


def accepted_stats(records):
    good = [(a, b) for a, b, status in records if status == 'accepted']
    events = [binding(b) for _, b in good]
    both = [z for _, b in good for z in b['checks']]
    limits = [a['limit'] for a, _ in good]+[z['limit'] for z in both]
    peaks = {k:max((z['scan'][k] for z in both), default=None) for k in SCANS}
    peaks['limit'] = max(limits, default=None)
    return dict(branches=len(both)*9360, dynamic_pairs=sum(d for d, _ in events),
                terminal_pairs=sum(t for _, t in events), either_pairs=sum(d or t for d, t in events),
                maximum=peaks)


def complete(rows):
    return sum(all(rows[d, k][2] == 'accepted' for k in range(8)) for d in w.src.DAYS)


def summarize(rows, public, extension):
    require(set(rows) == set(w.pairs(0)+w.pairs(1)) and len(rows) == 176, 'Every registered pair')
    old = {key:a for key, (a, _) in rows.items()}
    added = [b for _, b in rows.values() if b is not None]
    final = {key:b or a for key, (a, b) in rows.items()}
    require(all(eligible(a[0]) == (b is not None) for a, b in rows.values()), 'All and only capped cases')
    accepted = tally(old.values())['accepted']
    retained = sum(a['preserved'] and status == 'accepted' for a, _, status in old.values())
    audit = dict(attempts=176, previously_valid=sum(a['preserved'] for a, _, _ in old.values()),
                 retained=retained, repaired=accepted-retained, accepted=accepted, failed=176-accepted,
                 **accepted_stats(old.values()))
    same(audit, public['audit'])
    same(complete(old), public['market']['common_months'])
    fixed = accepted_stats(added)
    totals = tally(final.values())
    same(extension, dict(original=tally(old.values()), extension=tally(added), combined=totals,
                         checked_branches=fixed['branches'],
                         peaks={k:fixed['maximum'][k] for k in ('raw', 'scaled', 'initial')}))
    finance = dict.fromkeys(('collateral', 'wealth', 'both', 'neither', 'other_evidence'), 0)
    over = 0
    for _, b, status in final.values():
        if status != 'other_checks':
            continue
        if any(z['limit'] > RAW for z in b['checks']):
            over += 1
            continue
        for key, hit in financial(b['checks']).items():
            finance[key] += int(hit)
    return dict(attempts=176, continued=len(added), rescued=tally(added)['accepted'],
                complete_months=complete(final), replay_over=over, financial=finance,
                **totals, **accepted_stats(final.values()))


def directions(a, names, n):
    fields(a, names)
    for row in a.values():
        counts(row, ('down', 'flat', 'up'), n)
        require(sum(row.values()) == n, 'Direction partition')


def signs(row, names, nullable=False):
    fields(row, names)
    require(all(v in ('positive', 'negative', 'zero') or (nullable and v is None)
                for v in row.values()), 'Only named signs')


def window(panel, n):
    fields(panel, 'months arms scopes')
    require(panel['months'] == n, 'Full or early panel')
    fields(panel['arms'], report.market.ARMS)
    for arm in panel['arms'].values():
        fields(arm, 'direction mean_stock_down price_up_output_down price_output_covariance')
        d = arm['direction']
        directions(d, AXES, n)
        require(arm['mean_stock_down'] == d['stock']['down'], 'Stock directions agree')
        count(arm['price_up_output_down'], min(d['spot']['up'], d['output']['down']))
        signs(arm['price_output_covariance'], 'within between total')
    fields(panel['scopes'], report.market.market.SCOPES)
    axes = report.market.market.seq.GROUPS
    for s in panel['scopes'].values():
        fields(s, 'observed_direction observed_price_output_covariance mean_direction_hits gains_575')
        directions(s['observed_direction'], AXES, n)
        require(s['observed_price_output_covariance'] in ('positive', 'negative', 'zero'), 'Observed sign')
        fields(s['mean_direction_hits'], report.market.ARMS)
        for h in s['mean_direction_hits'].values():
            counts(h, axes, n)
            for key, idx in axes.items():
                require(h[key] <= min(h[AXES[j]] for j in idx), 'Joint hits require every component')
        fields(s['gains_575'], report.market.REFERENCES)
        for row in s['gains_575'].values():
            signs(row, (*AXES, 'joint'), True)
            require((row['joint'] is None) == any(row[k] is None for k in AXES), 'All gain denominators')


def distance(data):
    fields(data, 'months joint saturation reach approximation tradeoff')
    require(data['months'] == 22, 'Complete moment comparison')
    counts(data['joint'], 'improved worsened within_change_tolerance', 22)
    counts(data['saturation'], 'any demand materials', 22)
    counts(data['reach'], 'linear_exact linear_within_tolerance actual_within_tolerance linear_exact_and_actual '
                          'linear_within_tolerance_and_actual linear_outside_tolerance_and_actual', 22)
    counts(data['approximation'], 'actual_below_linear_minimum actual_above_linear_minimum '
                                  'actual_within_linear_minimum_tolerance '
                                  'actual_moments_within_linear_prediction_tolerance', 22)
    counts(data['tradeoff'], 'plan_improved_basis_worsened basis_improved_plan_worsened', 22)
    a, r, s = data['approximation'], data['reach'], data['saturation']
    require(sum(data['joint'].values()) == sum(a.values())-a['actual_moments_within_linear_prediction_tolerance'] == 22
            and max(s['demand'], s['materials']) <= s['any'] <= s['demand']+s['materials']
            and r['linear_exact_and_actual'] <= r['linear_exact'] <= r['linear_within_tolerance']
            and r['linear_exact_and_actual'] <= r['linear_within_tolerance_and_actual'] <= r['linear_within_tolerance']
            and r['linear_within_tolerance_and_actual']+r['linear_outside_tolerance_and_actual']
            == r['actual_within_tolerance'] and sum(data['tradeoff'].values()) <= 22, 'Moment counts')


def stock(data):
    fields(data, '544 575 difference net_exit')
    exit_data = data['net_exit']
    fields(exit_data, '544 575 difference')
    for arm in ('544', '575'):
        row = data[arm]
        directions(row['direction'], 'physical protected flexible log_physical log_output after_delivery', 22)
        counts({k:v for k, v in row.items() if k != 'direction'},
               'parent_corner target_corner down_without_corner log_down_without_corner '
               'down_with_flexible_draw down_with_protected_draw down_delivery_exceeds_output', 22)
        tests = exit_data[arm]
        counts(tests, 'delivery_above_loss exit_error_above_output_error implied_delivery_error_above_loss_error '
                      'implied_loss_error_above_delivery_error opposite_accumulation exit_change_required '
                      'exit_too_high_when_required exit_too_low_when_required every_branch_requires_exit_change '
                      'observed_output_alone_restores_sign observed_exit_alone_restores_sign', 22)
        require(tests['every_branch_requires_exit_change'] <= tests['exit_change_required']
                <= tests['opposite_accumulation'] and tests['exit_change_required']
                == tests['exit_too_high_when_required']+tests['exit_too_low_when_required'], 'Exit counts')
    row = data['difference']
    directions(row['direction'], report.flows.physical.FIELDS, 22)
    counts({k:v for k, v in row.items() if k != 'direction'},
           'output_up due_up ds_up output_up_delivery_up delivery_offsets_gain delivery_offsets_due_up '
           'delivery_offsets_ds_up loss_takes_remainder net_accumulation_up protected_absorbs_net_gain '
           'higher_end_but_no_accumulation_gain', 22)
    change = exit_data['difference']
    counts(change, 'delivery_change_larger loss_change_larger similar_magnitude opposite_changes', 22)
    require(sum(change.values())-change['opposite_changes'] == 22
            and row['output_up'] == row['direction']['output']['up'], 'Physical change partition')


def public_group(group, extension):
    """Additional shape and accounting checks beyond the archived portable screens."""
    a, m, z = group['audit'], group['market'], group['stock']
    full = a['accepted'] == 176
    base = ('id', 'family', 'targets', 'common_months', 'missing_months')
    fields(m, (*base, 'full_window', 'early_clock', 'conditioning_distance') if full else base)
    fields(z, 'expected covered missing diagnostics')
    require(m['id'] == 576 and m['family'] == 575 and m['common_months'] == z['covered']
            and extension['original']['accepted'] == a['accepted']
            and a['failed'] == extension['original']['numerical']+extension['original']['other_checks'],
            'Same first-stage population')
    if full:
        window(m['full_window'], 22)
        window(m['early_clock'], 6)
        distance(m['conditioning_distance'])
        stock(z['diagnostics'])
    else:
        require(z['diagnostics'] is None, 'Partial rule has coverage only')


def comparisons():
    primary, extra = read(report.PUBLIC), read(ext.PUBLIC)
    report.portable(primary)
    ext.portable(extra)
    for name in RULES:
        public_group(primary['groups'][name], extra['groups'][name])
    return primary, extra


def check_final(v, original, extra):
    fields(v, 'attempts continued rescued complete_months replay_over financial accepted numerical other_checks '
              'branches dynamic_pairs terminal_pairs either_pairs maximum')
    for k, x in v.items():
        if k not in ('financial', 'maximum'):
            count(x, 176*18720 if k == 'branches' else 176)
    same({k:v[k] for k in STATUS}, extra['combined'])
    old, c = original['audit'], original['market']['common_months']
    n, rescued = v['accepted'], v['rescued']
    require(v['attempts'] == 176 and v['continued'] == sum(extra['extension'].values())
            and rescued == extra['extension']['accepted'] == n-old['accepted']
            and v['branches'] == n*18720 == old['branches']+extra['checked_branches']
            and max(c, n-154) <= v['complete_months'] <= min(n//8, c+rescued), 'Final population')
    for key in ('dynamic_pairs', 'terminal_pairs', 'either_pairs'):
        require(old[key] <= v[key] <= old[key]+rescued, 'Bindings retained')
    for subset in (v, {k:v[k]-old[k] for k in ('dynamic_pairs', 'terminal_pairs', 'either_pairs')}):
        d, t, e = (subset[k] for k in ('dynamic_pairs', 'terminal_pairs', 'either_pairs'))
        require(max(d, t) <= e <= min(n, d+t), 'Binding union')
    f = v['financial']
    remainder = v['other_checks']-v['replay_over']
    counts(f, 'collateral wealth both neither other_evidence', remainder)
    require(f['both'] <= min(f['collateral'], f['wealth'])
            and f['collateral']+f['wealth']-f['both']+f['neither'] == remainder
            and f['neither'] <= f['other_evidence'], 'No numerical case in the financial denominator')
    fields(v['maximum'], PEAKS)
    for k, value in v['maximum'].items():
        limit = RAW if k == 'limit' else threshold(k)
        require((0 <= number(value) <= limit) if n else value is None, 'Original accepted tolerances')
        first = old['maximum'][k]
        if k in extra['peaks']:
            same(value, max((x for x in (first, extra['peaks'][k]) if x is not None), default=None))
        elif not rescued:
            same(value, first)
        elif first is not None:
            require(value >= first, 'Maximum includes the original population')


def portable(q):
    check_hashes(q, FILES)
    fields(q, 'id sha256_lf groups')
    require(q['id'] == read(REG)['id'] == 581, 'Registered worker reconciliation')
    fields(q['groups'], RULES)
    primary, extra = comparisons()
    for name in RULES:
        check_final(q['groups'][name], primary['groups'][name], extra['groups'][name])


def release(base):
    base = Path(base).resolve()
    require(not base.is_relative_to(ROOT) and base.is_dir(), 'Private signed archive required')
    proof = fingerprints(FILES)
    primary, extra = comparisons()
    sources = {558:w.src.FILES, 574:report.independent.FILES, 575:w.FILES, 576:report.FILES, 577:ext.FILES}
    hashes = {k:fingerprints(files) for k, files in sources.items()}
    groups = {}
    for name, (i, mode) in RULES.items():
        public = primary['groups'][name]
        directory = base/'工人核查576'/name
        a, b = [directory/v/'audit.json' for v in 'AB']
        require(not a.samefile(b), 'Separate private report copies')
        first, _ = receipt(a)
        same(first, receipt(b)[0])
        history = first['history']
        fields(history, 'id ix mode origin local sha256_lf')
        require((history['id'], history['ix'], history['mode']) == (558, i, mode)
                and history['sha256_lf'] == hashes[558]
                and history['origin'] == digest(base/'实报排产544'/f'{name}_d4'/'index.json')
                and history['local'] == digest(base/'历史支撑557'/name/'audit.json'),
                'Original rule and inherited displacement')
        reviews = [digest(ext.folders(base, i, mode, lane)[1]/'review.json') for lane in (0, 1)]
        same(first, dict(summary=public, sha256_lf=hashes[576], history=history, reviewed=reviews))
        rows = {}
        for lane in (0, 1):
            rows.update(lane_rows(base, i, mode, lane, history, hashes))
        groups[name] = summarize(rows, public, extra['groups'][name])
    result = dict(id=581, sha256_lf=proof, groups=groups)
    portable(result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    require(args.base or args.check, 'Licensed input or portable check required')
    item = release(args.base) if args.base else read(PUBLIC)
    portable(item)
    if args.check:
        same(item, read(PUBLIC))
        print('Verified #581', 'authorized' if args.base else 'portable')
    else:
        print(json.dumps(item, indent=2, allow_nan=False))
