"""#531. Paired d4 inventory changes at centered and measured openings."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import delivery_anchor_signs as anchor, delivery_news_score as news
from .record import ROOT, check_hashes, digest, finish, fingerprints, months, private_directory, read, require

a, b, rr, signed = anchor.a, anchor.b, anchor.a.rr, news.arrival
DOC = ROOT / 'references/lc_evidence_delivery_center_contrast_20261226.json'
P = read(DOC)
FILES = list(dict.fromkeys([*anchor.FILES, *news.FILES, a.OUT,
                            DOC, Path(__file__).resolve()]))
D, DEAD, LINK = P['depth'], P['dead'], P['link']
DATES = [*b.DATES, *a.tail.DATES]
STEPS = ('opening_to_first', 'first_to_child', 'child_to_grandchild')
ARMS = ('center_zero', 'measured_zero', 'center_signed', 'measured_signed')
STOCK = ('physical', 'free', 'protected')
FIELDS = (*('start_'+s for s in STOCK), *('end_'+s for s in STOCK), *STOCK, 'log_physical')
require(P['id'] == 531 and D == a.H == 4 and len(DATES) == 27, 'Fixed d4 calendar')


def close(x, y, tol=LINK):
    left, right = np.asarray(x), np.asarray(y)
    require(left.shape == right.shape and np.isfinite(left).all() and np.isfinite(right).all()
            and np.max(abs(left-right)) <= tol, 'Prefix or accounting mismatch')


def movements(old, new):
    """Stocks are in units of the same model anchor output at all nodes."""
    x, y = np.asarray(old), np.asarray(new)
    require(x.ndim == 2 and x.shape == y.shape and x.shape[1] == 3 and len(x)
            and min(x[:, 0].min(), y[:, 0].min()) > 0., 'Positive paired physical stocks')
    for z in (x, y):
        close(z[:, 0], z[:, 1]+z[:, 2])
        require(z[:, 1:].min() >= -b.K['raw'], 'Stock custody constraints')
    return np.column_stack([x, y, y-x, np.log(y[:, 0]/x[:, 0])])


def describe(rows):
    require(rows.ndim == 2 and rows.shape[1] == len(FIELDS) and np.isfinite(rows).all(),
            'Complete finite stock statistics')
    close(rows[:, 6], rows[:, 7]+rows[:, 8])
    close(rows[:, 6:9], rows[:, 3:6]-rows[:, :3])
    return dict(nodes=len(rows), mean=dict(zip(FIELDS, rows.mean(0).tolist())),
                down=dict(zip(FIELDS, (rows < -DEAD).sum(0).tolist())),
                up=dict(zip(FIELDS, (rows > DEAD).sum(0).tolist())))


def factorial(c0, m0, c1, m1):
    """Zero innovation has one root. Tile only on the leading first-sign axis."""
    require(c0.shape == m0.shape and c1.shape == m1.shape and len(c0) in (1, 8, 64)
            and len(c1) == 8*len(c0), 'Whole matched root and successor families')
    arms = dict(zip(ARMS, (c0, m0, c1, m1)))
    delta0, delta1 = m0-c0, m1-c1
    first0, first1 = c1-np.tile(c0, (8, 1)), m1-np.tile(m0, (8, 1))
    interaction = delta1-np.tile(delta0, (8, 1))
    close(interaction, first1-first0)
    return {name: describe(value) for name, value in dict(
        **arms, opening_zero=delta0, opening_signed=delta1,
        news_center=first0, news_measured=first1, interaction=interaction).items()}


def stock_paths(t, entries, cover):
    """One initial decision per stored collateral twin pair, then eight successors."""
    require(len(entries) in (1, 8), 'Complete zero or signed family')
    q0, survival = t.m.c0.q, t.m.p.inventory_survival
    paths = [[], [], []]
    for x, v in entries:
        initial = x[0][0]
        prior = np.array([[cover, initial[18]/q0, t.m.e*initial[19]/(survival*q0)]])
        for j in range(3):
            z = t.allocation(x[j], v[j])
            old = prior if j == 0 else prior.repeat(8, axis=0)
            close(x[j][:, 18], old[:, 1]*q0)
            close(t.m.e*x[j][:, 19]/survival, old[:, 2]*q0)
            close(z['physical'], survival*q0*old[:, 0]+z['q']-z['physical_delivery'], b.K['raw'])
            prior = np.column_stack([z['physical'], z['inv'], z['earmarked']+z['client']])/q0
            paths[j].append(movements(old, prior))
    return [np.vstack(step) for step in paths]


def paired(c0, m0, c1, m1, gap):
    require(all(len(x) == 3 for x in (c0, m0, c1, m1)), 'Three preterminal transitions')
    for center, actual in ((c0, m0), (c1, m1)):
        close(actual[0][:, :3]-center[0][:, :3], np.tile([gap, gap, 0.], (len(center[0]), 1)))
    return {k: factorial(*args) for k, args in zip(STEPS, zip(c0, m0, c1, m1, strict=True))}


def prefix(t, folder, note, expected):
    """Authenticate the complete witness; only read levels zero, one and two."""
    path = folder/'solution.npz'
    require(note['passed'] and digest(path) == note['artifact'], 'Sealed d4 witness')
    x, v = [expected[None].copy()], []
    with np.load(path, allow_pickle=False) as src:
        require(set(src.files) == {f'{k}{i}' for i in range(5) for k in 'xv'}, 'All saved d4 layers')
        for j in range(3):
            close(x[j], src[f'x{j}'])
            u = src[f'v{j}']
            require(u.shape == (8**j, 32) and np.isfinite(u).all(), 'Ordered controls')
            v.append(u)
            if j < 2:
                x.append(t.move(x[j], t.allocation(x[j], u)).reshape(-1, 27))
    return x, v


def match_ledger(t, entries, rows, date, opening):
    full = len(entries) == 8
    news.inspect(rows, date, full)
    layer = int(date == news.DELAYED)
    if full:
        require(all(r['opening_month'] == opening for r in rows), 'Signed source month')
    for desc, j in (('p_', layer), ('c_', layer+1)):
        z = [t.allocation(x[j], v[j]) for x, v in entries]
        for name in ('physical', 'inv', 'earmarked', 'client', 'spot', 'q', 'forward', 'planned'):
            values = np.concatenate([row[name] for row in z])
            close(values.repeat(8 if j == layer else 1), [float(r[desc+name]) for r in rows])


def scan_ok(scan, limit, margins):
    require(a.s.d.accepted(scan, limit) and scan['branches'] == 9360 and scan['minimum'] > 0.
            and [(w['month'], w['n']) for w in margins] == [(j, 8**j) for j in range(5)]
            and all(w['over'] == w['nonpositive'] == 0 for w in margins), 'Full d4 acceptance')


def signed_note(note, stamp, k, cover, prior):
    require({s: note[s] for s in stamp} == stamp and
            (note['cover'], note['branch'], note['scale'], note['prior']) == (cover, k, 1., prior),
            'Full first innovation and original policy')
    if note['passed']:
        checks = note['checks']
        require([c['sign'] for c in checks] == [k, k-1] and all(c['passed'] for c in checks)
                and checks[0]['limit'] == note['trace'][-1]['limit'], 'Both collateral signs')
        for c in checks:
            scan_ok(c['scan'], c['limit'], c['margins'])


def neutral(t, folder, index, name, amount):
    trial, = [e for e in index['attempts'] if e['path'] == name]
    path = folder/name
    require(trial['passed'] and trial['audit'] == digest(path/'audit.json'), 'Signed neutral receipt')
    note = read(path/'audit.json')
    require((note['ix'], note['mode'], note['depth'], note['variation'], note['cover'],
             note['policy'], note['origin'], note['previous'], note['artifact'], note['sha256_lf']) ==
            (t.ix, t.mode, D, 0, amount, t.artifact, t.origin, trial['previous'], trial['artifact'],
             index['sha256_lf']), 'Original no-news control and opening')
    scan_ok(note['scan'], note['trace'][-1]['limit'], note['margins'])
    return prefix(t, path, note, b.inherited(t, amount, 0)), note['artifact']


def replay_record(folder, t, cover):
    files = [folder/f'replay{v}.json' for v in 'AB']
    left, right = map(read, files)
    require(left == right and files[0].resolve() != files[1].resolve()
            and (left['id'], left['ix'], left['mode'], left['cover'], left['high'], left['low'])
            == (528, t.ix, t.mode, cover, 25, 1), 'Matching #528 read and verification')
    check_hashes(left, anchor.FILES)
    require([run['depth'] for run in left['runs']] == [4, 5], 'Original replay layout')
    run = left['runs'][0]
    require([r['pair'] for r in run['events']] == list(range(8)), 'All centered d4 roots')
    return run, [digest(f) for f in files]


def centered(t, folder, cover, candidate, stamp):
    run, hashes = replay_record(folder, t, cover)
    identity = dict(stamp, control=528, sha256_lf=fingerprints(anchor.FILES), candidate=candidate)
    entries, failed = [], []
    for event in run['events']:
        j = event['pair']
        path = folder/'d4'/f'pair{j}'
        require(event['receipt'] == digest(path/'audit.json'), 'Centered root receipt')
        note = read(path/'audit.json')
        signed_note(note, identity, 2*j+1, cover, candidate)
        require(note['passed'] == event['passed'] and event['branches'] == (18720 if note['passed'] else 0),
                'Replayed d4 branch count')
        if note['passed']:
            entries.append(prefix(t, path, note, a.root(t, cover, 2*j+1, 1.)))
        else:
            if note.get('artifact'):
                require(digest(path/'solution.npz') == note['artifact'], 'Retained failed witness')
            failed.append(j)
    if failed:
        require(run['report'] is None, 'No partial family report')
    else:
        require(anchor.collect(t, cover, entries) == run['report'], 'Original centered comparisons')
    return entries, dict(replays=hashes, roots=run['events'], failed=failed)

def calendar(vintage, cover):
    require(set(vintage) == set(DATES), 'Full market calendar')
    openings = {}
    for date in DATES:
        z = vintage[date]
        seq = months('2024-06', date)
        month = seq[-4 if date == news.DELAYED else -3]
        amount = z['opening']
        require((z['date'], z['month'], z['root'], z['layer']) ==
                (date, month, months(month, date)[1], int(date == news.DELAYED))
                and max(z['published'][:10], z['volume_release'][:10]) < z['deadline'][:10]
                and np.isfinite(amount) and amount > 0., 'Published opening and observation clock')
        cell = openings.setdefault(month, dict(cover=amount, dates=[]))
        require(cell['cover'] == amount, 'Same balance at shared opening')
        cell['dates'].append(date)
    require(len(openings) == 26 and openings['2025-12']['dates'] == ['2026-02', news.DELAYED]
            and sum(z['cover'] > cover for z in openings.values()) == 25
            and sum(z['cover'] < cover for z in openings.values()) == 1
            and all(vintage[d]['opening'] > cover for d in b.DATES), 'Original distinct exposures')
    return openings


def sources(study, base, version, ix, mode, vintage, original):
    """Use the #441 policy without invoking the full d5 residual replay in #480 setup."""
    t = a.s.system(study, ix, mode, version)
    key = ix, mode, D
    t.neutral_receipts = {}
    rule = rr.position(t)
    parent, = [s for s in original['cases'] if (s['ix'], s['mode'], s['depth']) == (ix, mode, 5)]
    require(parent['passed'] and parent['policy'] == t.artifact, 'Original timing source')
    t.origin = parent['artifact']
    cover = b.inventory_anchor(t)
    close(b.inherited(t, cover, 0.), t.center)
    openings = calendar(vintage, cover)
    schedules, seeds, ledgers, centered_zero = {}, {}, {}, []
    for scope, src in rr.SOURCES.items():
        suffix = '' if scope == 'book' else '后段'
        archive = base/('交付树'+suffix+'A')
        copies = [base/('交付复核'+suffix+v) for v in 'AB']
        first, second = [rr.record(copy, archive, *key) for copy in copies]
        require(first == second, 'Identical signed neutral A/B manifests and tables')
        record, (_, _, rows) = first
        signature = rr.replicas(*copies, key)
        t.neutral_receipts[scope] = signature
        require(record['scope'] == scope and signature['origin'] == t.origin and
                signature['timing_source'] == t.artifact and signature['actual_rule'] == rule,
                'Verified #480/#483 certificates and rule')
        seeds[scope] = record['index']
        folder = b.group(archive, *key)
        index = read(folder/'index.json')
        check_hashes(index, src.FILES)
        require((index['ix'], index['mode'], index['depth']) == key and
                (index['origin'], index['policy']) == (t.origin, t.artifact) and
                index['attempts'][0]['path'] == 'base' and index['attempts'][0]['previous'] == t.origin
                and set(index['calendar']) == set(src.DATES), 'Starting control and dates')
        centered_zero.append(neutral(t, folder, index, 'base', cover))
        for d in src.DATES:
            cell = index['calendar'][d]
            require(cell['target'] == vintage[d] and '0' in cell['keep'], 'Measured opening receipt')
            schedules[d] = folder, index, cell['keep']['0']
            ledgers[d] = [r for r in rows if r['date'] == d and int(r['shift']) == 0]
    for x, y in zip(*[item[0] for item in centered_zero], strict=True):
        for left, right in zip(x, y, strict=True):
            close(left, right)
    stamp = dict(ix=ix, mode=mode, depth=D, actual_rule=rule, source=t.artifact, origin=t.origin,
                 seed_index=seeds, sha256_lf=fingerprints(a.FILES))
    t.stamp = stamp
    return t, cover, openings, schedules, ledgers, centered_zero[0]


def signed_opening(t, base, month, cell, indices):
    entries = []
    amount = cell['cover']
    for j, index in enumerate(indices):
        require(index['pair'] == j and all(index[k] == v for k, v in t.stamp.items()),
                'Authenticated dated signed roots')
        chosen = index['ledger'][month]
        step = chosen['attempt']
        require(chosen['dates'] == cell['dates'] and step in ('direct', 'retry'), 'Complete #489 support')
        event, = [r for r in index['events'] if (r['month'], r['attempt']) == (month, step)]
        folder = a.group(base/'首月创新A', t.ix, t.mode, j)/month/step
        require(event['passed'] and digest(folder/'audit.json') == event['stamp'], 'Signed trial')
        note = read(folder/'audit.json')
        signed_note(note, t.stamp, 2*j+1, amount, event['previous'])
        require(note['artifact'] == event['artifact'] == chosen['artifact'], 'Measured witness identity')
        entries.append(prefix(t, folder, note, a.root(t, amount, 2*j+1, 1.)))
    require(len(entries) == 8, 'All eight measured pairs')
    return entries


def measured_opening(t, base, month, cell, schedules, zero, full, indices):
    amount = cell['cover']
    entries = signed_opening(t, base, month, cell, indices)
    fixed = []
    for date in cell['dates']:
        f, _ = neutral(t, *schedules[date], amount)
        match_ledger(t, [f], zero[date], date, month)
        match_ledger(t, entries, full[date], date, month)
        if fixed:
            for x, y in zip(fixed[0], f, strict=True):
                for left, right in zip(x, y, strict=True):
                    close(left, right)
        else:
            fixed.append(f)
    return stock_paths(t, fixed, amount), stock_paths(t, entries, amount)


def summary(rows):
    """Equal observations, never weight the delayed layer by its eightfold support."""
    require(len(rows) > 0, 'Nonempty diagnostic')
    output = {}
    for label in rows[0]:
        parts = [z[label] for z in rows]
        means = np.array([[r['mean'][k] for k in FIELDS] for r in parts])
        stats = describe(means)
        for direction in ('up', 'down'):
            stats['branch_'+direction] = {k: float(np.mean([r[direction][k]/r['nodes'] for r in parts]))
                                         for k in (*STOCK, 'log_physical')}
        output[label] = stats
    return output


def panels(series):
    dated = {d: z['steps'][STEPS[2 if d == news.DELAYED else 1]]
             for z in series.values() for d in z['dates']}
    require(len(series) == 26 and set(dated) == set(DATES), 'Paired calendar')
    targets = {name: summary([dated[d] for d in dates])
               for name, dates in [('main', b.DATES), ('ordinary', [d for d in b.DATES if d != news.DELAYED]),
                                   ('extension', a.tail.DATES), ('all', DATES)]}
    balances = {name: {step: summary([z['steps'][step] for z in group]) for step in STEPS}
                for name, group in [('all', list(series.values())),
                                    ('high', [z for z in series.values() if z['gap'] > 0.]),
                                    ('low', [z for z in series.values() if z['gap'] < 0.])]}
    return dict(targets=targets, balances=balances)


def design(study, base, directory, version, key, vintage, original, cert):
    ix, mode = key
    t, cover, openings, schedules, zero, (initial, seed) = sources(
        study, base, version, ix, mode, vintage, original)
    full, missing = signed.observations(base, version, ix, mode, cert)
    require(set(full) == set(DATES) and not missing, 'Complete signed #489 ledgers')
    indices = anchor.opt.indices_for(t, base/'首月创新A', cert)
    roots, proof = centered(t, directory, cover, seed, t.stamp)
    output = dict(proof=proof, stamp=t.stamp, neutral=t.neutral_receipts, seed=seed,
                  reference=cover, openings={})
    if proof['failed']:
        return output
    c0 = stock_paths(t, [initial], cover)
    c1 = stock_paths(t, roots, cover)
    for month, cell in openings.items():
        m0, m1 = measured_opening(t, base, month, cell, schedules, zero, full, indices)
        gap = cell['cover']-cover
        steps = paired(c0, m0, c1, m1, gap)
        output['openings'][month] = dict(**cell, gap=gap, steps=steps)
    output.update(panels(output['openings']))
    return output


def publish(left, right):
    require(left['version'] == 'A' and right['version'] == 'B' and left['id'] == 531
            and {**left, 'version': 'B'} == right
            and set(left['cases']) == {f'i{i}_{m}' for i, m in signed.keys()}, 'Original replicas disagree')
    # Only the 22 main dates. No extension, low-opening count, dated field or level.
    return {key: {name: {k: v['down'][k] for k in STOCK} for name, v in case['targets']['main'].items()}
            for key, case in left['cases'].items() if not case['proof']['failed']}


def replay(study, base, anchor, dest):
    require(not base.resolve().is_relative_to(ROOT) and all(
        p.resolve().is_relative_to(base.resolve()) and p.resolve() != base.resolve() for p in (anchor, dest))
        and not dest.resolve().is_relative_to(anchor.resolve()), 'Private separate inputs and output')
    stamp = fingerprints(FILES)
    original = b.previous.validate(read(a.s.OUT))
    cert = signed.validate()
    private_directory(dest)
    for version in 'AB':
        vintage = {d: z for src in rr.SOURCES.values() for d, z in src.vintages(study, version).items()}
        cases = {}
        for key in signed.keys():
            name = f'i{key[0]}_{key[1]}'
            cases[name] = design(study, base, anchor/name, version, key, vintage, original, cert)
        require(stamp == fingerprints(FILES), 'Inputs changed during replay')
        finish(private_directory(dest/version), dict(id=531, version=version, sha256_lf=stamp,
               fields=list(FIELDS), cases=cases), {})
    return publish(*(read(dest/v/'audit.json') for v in 'AB'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for key in ('study', 'base', 'anchor', 'dest'):
        cli.add_argument('--'+key, required=True, type=Path)
    print(json.dumps(replay(**vars(cli.parse_args())), sort_keys=True))
