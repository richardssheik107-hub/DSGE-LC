"""Independent recount of the two frozen operating policies' archived switch paths.

Read unscaled residuals and reconstruct physical flows and dated states. Do not
evaluate a fitted policy. New bond and futures positions are absent from the CSV:
test their inheritance across siblings, not their levels against a new decision.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from . import operating_balances as bal, operating_switch as source
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

FILES = list(dict.fromkeys([*source.FILES, Path(bal.__file__).resolve(), Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_operating_switch_check_20261220.json'
PLAN = dict(source=source.PLAN, raw=1e-8, clearing=1e-12, identity=1e-12,
            conditions=dict(O114=473, R116=484),
            note='Archive recount only. First shock at t=0. Unweighted nodes and path-month '
                 'multiplicities include failures. Domain stops only. Finance states 11:16 '
                 'checked across siblings, other states against prior decisions and signs.')
SIGNS = np.array(list(product((-1., 1.), repeat=4)))
STOCKS = ('inv', 'earmarked', 'client', 'physical')
LABELS = ('peak', 'floor', 'inventory', 'settlement', 'resource')


def file_sha(path):
    """Stream the largest prefix tables rather than reading them into memory."""
    obj = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            obj.update(block)
    return obj.hexdigest()


def design():
    """Generate tapes independently. Match the R26 pre-existing per-path CSV hashes."""
    p = source.stress.PLAN
    require(p['limit'] == PLAN['raw'] and p['settlement'] == PLAN['clearing'] and
            p['kernel'] == 16 and source.PLAN['version'] == 'R7', 'Changed validation design')
    rng = np.random.default_rng(p['second'])
    odd = np.arange(1, 16, 2)
    cases = {}
    for k in p['release']:
        tape = np.empty((8, k+p['tail']), dtype=int)
        tape[:, :k] = odd[:, None]
        tape[:, k:] = rng.integers(16, size=(8, p['tail']))
        cases[f'release_{k}'] = 1, tape
    iid = np.random.default_rng(p['first']).integers(16, size=(p['reps'], p['months']))
    for ratio in p['initial']:
        cases[f'new_{ratio}'] = ratio, iid
    cases['triples'] = 1, np.array([np.repeat(seq, p['persistent'])
                                    for seq in product(odd, repeat=3)])
    groups = read(source.stress.OUT)['groups']
    require(list(cases) == source.PLAN['groups'], 'Group order')
    for k, (initial, tape) in cases.items():
        buf = io.StringIO(newline='')
        writer = csv.writer(buf, lineterminator='\n')
        writer.writerow(['path', 'initial', 'tape'])
        for i, row in enumerate(tape):
            writer.writerow([i, initial, json.dumps(row.tolist())])
        require(sha256(buf.getvalue().encode('utf-8-sig')).hexdigest() == groups[k]['sequence'],
                f'Sign tape mismatch {k}')
    return cases


def model(name):
    """Construct the fixed design and derive the residual schema from a constant test choice."""
    if name == 'O114':
        rule = bal.seven.op.jets
        m = rule.sr.Starts(rule.CASE)
        audit = bal.seven.op.au.audit
    else:
        require(name == 'R116', 'Unknown policy')
        rule = bal.seven.rev.rule
        m = rule.Revised(rule.CASE)
        audit = bal.seven.rev.audit
    require(m.ns == 21 and m.l == m.r == 2 and m.interior and not m.delayed and
            np.array_equal(m.eps, SIGNS) and np.array_equal(m.prob, np.full(16, 1/16)), 'Kernel')

    def constant(x):
        return m.recover(x, np.tile(m.positive_anchor, (len(x), 1)), np.zeros((len(x), 3)))

    keys = set(next(audit(m, m.center[None], constant))['raw'])
    require(len(keys) == PLAN['conditions'][name], 'Unexpected residual layout')
    return m, rule, keys


def fields(name):
    return [*bal.seven.op.FIELDS, *(['revision'] if name == 'R116' else [])]


def original(base, e, name, cases, weights):
    m, rule, keys = model(name)
    path = bal.seven.core.files(base, e)[bal.seven.PLAN['cases'].index(name)].with_name('order7.npz')
    meta = read(path.with_suffix('.json'))
    check_hashes(meta, rule.FILES)
    require(meta['order'] == 7 and meta['case'] == rule.CASE and
            file_sha(path) == meta['policy_sha256'] == weights, 'Wrong frozen weights')
    with np.load(path, allow_pickle=False) as data:
        m.base = data['base']
    require(m.base.shape == (21,) and np.isfinite(m.base).all(), 'Anchor')
    folder = e/('转向'+name)
    header = read(folder/'start.json')
    check_hashes(header, source.FILES)
    require(header == dict(sha256_lf=header['sha256_lf'], plan=source.PLAN, name=name,
                           policy=weights, initial=m.base.tolist(), shock=SIGNS.tolist(),
                           fields=fields(name), tapes={g: dict(initial=b, signs=t.tolist())
                                                      for g, (b, t) in cases.items()}), 'Start record')
    audit = read(folder/'audit.json')
    require(audit == dict(header, groups=audit['groups']) and
            list(audit['groups']) == list(cases), 'Incomplete switch archive')
    return m, keys, folder, audit['groups']


def unique(entries):
    obj = dict(entries)
    require(len(entries) == len(obj), 'Duplicate residual key')
    return obj


def decision(row, schema):
    """Read every condition, check the printed summaries, then classify independently."""
    raw = json.loads(row['raw'], object_pairs_hook=unique)
    if 'message' in raw:
        require(set(raw) == {'message', 'successors', 'stocks', 'minimum'} and
                isinstance(raw['message'], str) and raw['message'] and
                row['binding'] == 'domain' and all(row[k] == '' for k in LABELS), 'Stop fields')
        why = 'domain'
    else:
        require(raw.keys() == schema and
                all(type(v) in (float, int) and math.isfinite(v) for v in raw.values()), 'Raw conditions')
        top = max(raw, key=lambda k: abs(raw[k]))
        peak = abs(raw[top])
        floor = float(row['floor'])
        require(math.isfinite(floor) and top == row['binding'] and peak == float(row['peak']) and
                raw['settlement'] == float(row['settlement']) >= 0 and
                raw['stock_interior'] == float(row['inventory']) and
                raw['E38.final_resources_redundant_audit'] == float(row['resource']), 'Raw summary')
        why = (top if peak > PLAN['raw'] else 'margin' if floor <= 0 else 'settlement'
               if raw['settlement'] > PLAN['clearing'] else '')
    require(row['valid'] == str(not why) and row['cause'] == why, 'Wrong path decision')
    return why, raw


def inherited(m, x, initial, sign, prior):
    if prior is None:
        # The anchor is pre-innovation. No autoregressive step before the initial sign.
        root = m.base.copy()
        root[18] *= initial
        root[:4] += SIGNS[sign]*m.p.shock_scales
        return float(max(abs(x-root)))
    return float(max(map(abs, bal.transition(m, *prior, x, sign).values())))


def stop_check(m, x, z, raw):
    children, stocks = np.array(raw['successors']), np.array(raw['stocks'])
    require(children.shape == (16, 21) and stocks.shape == (16,) and
            np.isfinite(children).all() and np.isfinite(stocks).all() and
            stocks.min() == raw['minimum'], 'Domain evidence')
    return max(float(abs(children[:, 11:16]-children[0, 11:16]).max()),
               max(inherited(m, y, None, j, (x, z)) for j, y in enumerate(children)))


def verify_levels(m, x, z):
    gaps = bal.accounts(m, x, z)
    gaps['chosen'] = z['active']-z['chosen']
    require(np.isfinite(list(gaps.values())).all(), 'Invalid accounting gaps')
    return float(max(map(abs, gaps.values())))


def recount(m, name, schema, group, initial, tape, stream, failures):
    n, T = tape.shape
    clock = [0]*n
    prefixes, bad, stopped = set(), set(), set()
    parents, siblings = {}, {}
    reasons, excess, excess_nodes = Counter(), Counter(), Counter()
    stop_times, first_times = Counter(), {}
    observed = np.zeros(16, dtype=int)
    stocks = dict.fromkeys(STOCKS, math.inf)
    peak, floor, settle = 0., math.inf, 0.
    bridge, flow, count, failed, prior_t = 0., 0., 0, 0, -1
    names = fields(name)
    for row in stream:
        require(None not in row and None not in row.values(), 'Wrong row length')
        t, sign = int(row['t']), int(row['sign'])
        paths = json.loads(row['paths'])
        require(prior_t <= t < T and t >= 0 and 0 <= sign < 16 and paths and
                all(type(i) is int and i in range(n) and i not in stopped and clock[i] == t
                    for i in paths) and len(set(paths)) == len(paths), 'Missing, repeated or stopped path')
        key = tuple(tape[paths[0], :t+1].tolist())
        require(key[-1] == sign and key not in prefixes and
                all(key == tuple(tape[i, :t+1].tolist()) for i in paths), 'Wrong sign prefix')
        prefixes.add(key)
        if prior_t != t:
            siblings.clear()
            prior_t = t
        x = np.asarray(json.loads(row['state']), dtype=float)
        z = {k: float(row[k]) for k in [*names, 'chosen']}
        require(x.shape == (21,) and np.isfinite(x).all() and
                all(math.isfinite(v) for v in z.values()), 'Nonfinite state or choice')
        size = len(paths)
        observed[sign] += size
        flow = max(flow, verify_levels(m, x, z))
        sibling = siblings.setdefault(key[:-1], x[11:16])
        bridge = max(bridge, float(max(abs(sibling-x[11:16]))),
                     inherited(m, x, initial, sign, parents.get(paths[0])))
        for i in paths:
            clock[i] += 1
            parents[i] = (x, z)
        for k in STOCKS:
            stocks[k] = min(stocks[k], z[k])
        why, raw = decision(row, schema)
        if why == 'domain':
            bridge = max(bridge, stop_check(m, x, z, raw))
            stopped.update(paths)
            stop_times[str(t)] += size
        else:
            count += 1
            slack = float(row['floor'])
            require(slack <= min(z['inv'], z['client'], z['earmarked'], z['own'], z['ds'],
                                 z['active']-z['q'], z['capacity']-z['active'])+PLAN['identity'],
                    'Impossible reported slack')
            floor = min(floor, slack)
            peak = max(peak, float(row['peak']))
            settle = max(settle, raw['settlement'])
            for k, value in raw.items():
                if abs(value) > (PLAN['clearing'] if k == 'settlement' else PLAN['raw']):
                    excess[k] += size
                    excess_nodes[k] += 1
            if slack <= 0:
                excess['margin'] += size
                excess_nodes['margin'] += 1
        if why:
            failed += 1
            reasons[why] += size
            bad.update(paths)
            for i in paths:
                first_times.setdefault(i, t)
            failures.append(dict(model=name, group=group, prefix=json.dumps(key), **row))
            failures[-1].setdefault('revision', '')
    require(all(clock[i] == T or i in stopped for i in range(n)) and
            max(bridge, flow) < PLAN['identity'], 'Coverage, inherited state or physical accounts')
    require(sum(clock) == int(observed.sum()), 'Shock count')
    stats = dict(requested=n*T, attempted=sum(clock), distinct=len(prefixes), missed=n*T-sum(clock),
                 failures=sum(reasons.values()), failed_nodes=failed, failed_paths=len(bad),
                 stopped=len(stopped), reasons=dict(reasons), first=min(first_times.values(), default=None),
                 peak=peak if count else None, floor=floor if count else None,
                 settlement=settle if count else None)
    return stats, dict(stock_min=stocks, bridge=bridge, flow=flow, checked_nodes=count,
                       sign_counts=observed.tolist(), prefix_reuse=sum(clock)-len(prefixes),
                       stop_times=dict(stop_times), first_times=dict(Counter(map(str, first_times.values()))),
                       excess=dict(excess), excess_nodes=dict(excess_nodes))


def table(m, name, schema, folder, group, initial, tape, record, failures):
    path = folder/(group+'.csv')
    meta = path.with_suffix('.json')
    sha = file_sha(path)
    require(record == read(meta) and sha == record['digest'] and group == record['group'],
            'Changed prefix table')
    with path.open(encoding='utf-8-sig', newline='') as handle:
        stream = csv.DictReader(handle)
        expected = {'t', 'sign', 'paths', 'state', 'cause', 'chosen', 'binding', 'raw', 'valid',
                    *fields(name), *LABELS}
        require(len(stream.fieldnames) == len(expected) and set(stream.fieldnames) == expected,
                'Prefix columns')
        stats, detail = recount(m, name, schema, group, initial, tape, stream, failures)
    require(record == dict(group=group, digest=sha, **stats), 'Reported counts or extrema')
    return dict(**record, **detail, report=digest(meta))


def source_report(row):
    """Recover the original compact group JSON in the upstream writer's field order."""
    keys = ('group', 'digest', 'requested', 'attempted', 'distinct', 'missed', 'failures',
            'failed_nodes', 'failed_paths', 'stopped', 'reasons', 'first', 'peak', 'floor',
            'settlement')
    body = json.dumps({k: row[k] for k in keys}, ensure_ascii=False, allow_nan=False, indent=2)
    return sha256((body+'\n').encode('utf8')).hexdigest()


def valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(k in '0123456789abcdef' for k in value)


def validate(v):
    check_hashes(v, FILES)
    require(v['plan'] == PLAN and list(v['cases']) == source.PLAN['names'], 'Policies')
    cases = design()
    ref = bal.seven.validate(read(bal.seven.OUT))
    total = 0
    for name, case in v['cases'].items():
        require(case['policy'] == ref['cases'][name]['policy'] and
                valid_hash(case['audit']) and valid_hash(case['start']) and
                list(case['groups']) == list(cases), 'Policy archive')
        for k, (initial, tape) in cases.items():
            n, T = tape.shape
            r = case['groups'][k]
            paths = r['first_times']
            stop = r['stop_times']
            require(r['group'] == k and valid_hash(r['digest']) and source_report(r) == r['report'] and
                    r['requested'] == n*T == r['attempted']+r['missed'] and
                    r['attempted'] == r['distinct']+r['prefix_reuse'] == sum(r['sign_counts']) and
                    0 < r['distinct'] <= r['attempted'] and len(r['sign_counts']) == 16 and
                    r['failures'] == sum(r['reasons'].values()) <= r['attempted'] and
                    0 <= r['failed_nodes'] <= min(r['distinct'], r['failures']) and
                    0 <= r['stopped'] <= r['failed_paths'] <= min(n, r['failures']) and
                    bool(r['failures']) == bool(r['failed_nodes']) == bool(r['failed_paths']) and
                    r['failed_paths'] == sum(paths.values()) and
                    r['first'] == min(map(int, paths), default=None), 'Path counts')
            require(r['stopped'] == sum(stop.values()) == r['reasons'].get('domain', 0) and
                    r['missed'] == sum((T-1-int(t))*q for t, q in stop.items()) and
                    all(0 <= int(t) < T and q > 0 for d in (paths, stop) for t, q in d.items()) and
                    0 <= r['distinct']-r['checked_nodes'] <= min(r['failed_nodes'], r['stopped']) and
                    bool(r['distinct']-r['checked_nodes']) == bool(stop), 'Stops')
            if not stop:
                require(r['sign_counts'] == np.bincount(tape.ravel(), minlength=16).tolist() and
                        r['distinct'] == len({tuple(seq[:t]) for seq in tape.tolist()
                                              for t in range(1, T+1)}), 'Full sign coverage')
            require(set(r['stock_min']) == set(STOCKS) and
                    all(math.isfinite(x) for x in r['stock_min'].values()) and
                    all(0 <= r[j] < PLAN['identity'] for j in ('flow', 'bridge')), 'Levels')
            require(r['excess'].keys() == r['excess_nodes'].keys() and
                    all(0 < r['excess_nodes'][a] <= b <= r['failures'] for a, b in r['excess'].items())
                    and all(r['excess'].get(a, 0) >= b for a, b in r['reasons'].items()
                            if a != 'domain'), 'All violations')
            if r['checked_nodes']:
                require((r['failures'] > 0 or min(r['stock_min'].values()) > 0) and
                        all(math.isfinite(r[a]) for a in ('peak', 'floor', 'settlement')) and
                        r['peak'] >= r['settlement'] >= 0 and
                        bool(r['excess']) == (r['peak'] > PLAN['raw'] or r['floor'] <= 0 or
                                             r['settlement'] > PLAN['clearing']) and
                        bool(r['excess']) == (r['failures'] > r['stopped']), 'Residual gate')
            else:
                require(all(r[a] is None for a in ('peak', 'floor', 'settlement')) and
                        r['failures'] == r['attempted'] == n, 'All domains')
            total += r['failed_nodes']
    require(total == v['failure_rows'], 'Private witnesses')
    if 'local_sha256' in v:
        require(set(v['local_sha256']) == ({'failures.csv'} if total else set()) and
                all(valid_hash(x) for x in v['local_sha256'].values()), 'Failure digest')
    return v


def run(base, e, out):
    private_directory(out)
    cases = design()
    ref = bal.seven.validate(read(bal.seven.OUT))
    result = dict(plan=PLAN, sha256_lf=fingerprints(FILES), cases={})
    failures = []
    for name in source.PLAN['names']:
        weights = ref['cases'][name]['policy']
        m, schema, folder, records = original(base, e, name, cases, weights)
        case = dict(policy=weights, start=digest(folder/'start.json'), audit=digest(folder/'audit.json'),
                    groups={})
        for k, (b, tape) in cases.items():
            r = table(m, name, schema, folder, k, b, tape, records[k], failures)
            case['groups'][k] = r
            print(name, k, r['attempted'], r['failures'], r['missed'], flush=True)
        result['cases'][name] = case
    result['failure_rows'] = len(failures)
    validate(result)
    finish(out, result, {'failures.csv': failures} if failures else {})
    require(read(out/'audit.json') == result and
            all(file_sha(out/k) == val for k, val in result['local_sha256'].items()), 'Local output')
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'e', 'out'):
        cli.add_argument('--'+key, type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    result = run(args.base, args.e, args.out)
    if args.publish:
        write_json(OUT, result)
