"""Read all matched paths, including failures. Positive inventory at the opening only."""
import argparse
from pathlib import Path

import numpy as np

from . import release_paths as run, carry_screen
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory, read,
                     require, write_json)

au, rp, PLAN = run.st.au, run.rp, run.PLAN
FILES = list(dict.fromkeys([*run.FILES, *carry_screen.FILES, Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_release_20261220.json'
COLUMNS = {'P':'spot', 'Q':'q', 'F':'forward', 'C':'commitment', 'J_choice':'investment',
           'flexible':'flexible', 'I':'inventory', 'output':'output'}
WINDOWS = ((0, 34), (1, 35), (34, 68), (0, 68))


def block(path, parts, mode, arm, g, seed, tape, code, prefix):
    kind = f'{mode}{arm:02d}_0'
    tag = f'{kind}_{g:04d}'
    folder = path/tag
    spec = dict(tag=tag, kind=kind, group=g, seed=seed, weights=PLAN['weights'], code=code)
    meta = read(folder/'audit.json')
    require(meta == parts[tag] and spec == meta['spec'] and meta['history'] == digest(folder/'history.npz')
            and meta['bad'] == digest(folder/'failures.json'), 'Block identity '+tag)
    with np.load(folder/'history.npz', allow_pickle=False) as z:
        a = z['data']
        require(tuple(z['fields']) == rp.FIELDS and np.array_equal(z['seq'], tape)
                and z['archive'].size == 0 and len(z['worst']) == len(a), 'Schema and sequences')
    fail = read(folder/'failures.json')
    stats = rp.describe(a)
    require(stats == meta['stats'] and len(fail) == stats['failed'] and meta['paths'] == len(tape)
            and meta['planned'] == tape.size, 'Complete paths')
    t = au.table(a)
    for j, v in zip(np.flatnonzero(t['accepted'] == 0), fail, strict=True):
        i, h = int(t['index'][j]), int(t['h'][j])
        require(v['prefix'] == prefix and v['h'] == h and v['index'] == i and
                v['sequence'] == tape[i, :h+1].tolist() and
                (v['domain'] or len(v['errors']) == rp.PLAN['record_count']), 'Missing failure path')
    require(not stats['domain'] and len(a) == tape.size, 'Undefined values; stop, see failures.json')
    return tag, a, stats


def changes(a, window):
    lo, hi = window
    return tuple(np.diff(np.log(a[n][:, lo:hi+1]), axis=1) for n in ('P', 'Q'))


def cov(x, y):
    return np.sum((x-x.mean(axis=1, keepdims=True))*(y-y.mean(axis=1, keepdims=True)), axis=1)/(x.shape[1]-1)


def corr(x, y):
    denom = np.sqrt(cov(x, x)*cov(y, y))
    require(np.min(denom) > 0, 'Constant series')
    return cov(x, y)/denom


def moments(ctrl, arm, window, n):
    p, q = [v[:n] for v in changes(ctrl, window)]
    r, s = [v[:n] for v in changes(arm, window)]
    dp, dq = r-p, s-q
    c0, c1 = cov(p, q), cov(r, s)
    c2, c3, c4 = cov(p, dq), cov(dp, q), cov(dp, dq)
    err = np.max(abs(c0+c2+c3+c4-c1))
    require(err < 1e-15, 'Paired decomposition')
    a, b = corr(p, q), corr(r, s)
    return dict(lo=window[0], hi=window[1], n=n, median0=np.median(a), median1=np.median(b),
                positive0=int(np.sum(a > 0)), positive1=int(np.sum(b > 0)),
                mean0=a.mean(), mean1=b.mean(), dcorr=(b-a).mean(), mcse=(b-a).std(ddof=1)/np.sqrt(n),
                var0=cov(q,q).mean(), var1=cov(s,s).mean(), cov0=c0.mean(), cov1=c1.mean(),
                p_dq=c2.mean(), dp_q=c3.mean(), dp_dq=c4.mean(), identity=err,
                ratio0=c0.mean()/cov(q,q).mean(), ratio1=c1.mean()/cov(s,s).mean())


def effects(ctrl, arm, n):
    for k in ctrl:
        x = ctrl[k][:n]
        y = arm[k][:n]
        d = y-x
        require(np.isfinite(d).all(), 'Missing comparison')
        mean = d.mean(axis=0)
        se = d.std(axis=0, ddof=1)/np.sqrt(n)
        b, z = x.mean(axis=0), y.mean(axis=0)
        for h in range(x.shape[1]):
            yield dict(n=n, column=k, h=h, baseline=b[h], level=z[h], change=mean[h], mcse=se[h],
                       pct_of_mean=100*mean[h]/b[h] if k in ('P','Q','F','C','flexible','output') else None,
                       positive=int((d[:, h] > 0).sum()), negative=int((d[:, h] < 0).sum()))


def start_series(case, data):
    return {k:np.column_stack((np.full(len(data[k]), case['choice'][v]), data[k])) for k, v in COLUMNS.items()}


def summarize(cases, groups, dest):
    pairs, means, diagnostics = [], [], []
    compact = []
    for arm, case in enumerate(cases):
        ref = next(i for i, a in enumerate(cases) if a['ratio'] == 0 and a['draw'] == case['draw'])
        if ref == arm:
            continue
        key = dict(arm=arm, control=ref, draw=case['draw'], opening=case['ratio'])
        iid = all(groups['iid', k]['failed'] == 0 for k in (arm, ref))
        stress = all(groups['stress', k]['failed'] == 0 for k in (arm, ref))
        active = dict(**key, iid_pass=iid, stress_pass=stress)
        if iid:
            ctrl, treatment = [start_series(cases[k], dest['iid',k]) for k in (ref, arm)]
            for n in PLAN['panels']:
                require(n <= len(treatment['P']), 'Prefix size')
                values = list(effects(ctrl, treatment, n))
                means.extend(dict(**key, **v) for v in values)
                w = [moments(ctrl, treatment, s, n) for s in WINDOWS]
                pairs.extend(dict(**key, **r) for r in w)
                if n == PLAN['panels'][-1]:
                    active.update(windows=w, levels=[r for r in values if r['h'] in PLAN['report'][:4]
                                  and r['column'] in ('P','Q')])
        for k in (ref, arm):
            require(len(dest['stress',k]['P']) == 32, 'All fixed stress paths')
        for h in PLAN['report']:
            for v in ('P', 'Q'):
                if h:
                    diff = dest['stress',arm][v][:,h-1]-dest['stress',ref][v][:,h-1]
                else:
                    diff = np.full(32, case['choice'][COLUMNS[v]]-cases[ref]['choice'][COLUMNS[v]])
                diagnostics.append(dict(**key, valid=stress, h=h, variable=v, low=diff.min(), high=diff.max(),
                                        index_low=int(np.argmin(diff)), index_high=int(np.argmax(diff))))
        compact.append(active)
    return compact, {'responses.csv':means, 'moments.csv':pairs, 'stress.csv':diagnostics}


def summary(m, folder, idx, cases):
    groups, data = {}, {}
    code = digest(Path(run.__file__))
    peaks = dict(lag=0., accounting=0., premium=0.)
    records = []
    for mode, arm, g, seed, tape in run.jobs():
        case = cases[arm]
        tag, a, stats = block(folder, idx['parts'], mode, arm, g, seed, tape, code, case)
        peaks['lag'] = max(peaks['lag'], au.timeline(m, a, tape, case['state']))
        v, w = au.checks(m, a)
        peaks['accounting'] = max(peaks['accounting'], v)
        peaks['premium'] = max(peaks['premium'], w)
        group = groups.setdefault((mode,arm), dict(mode=mode, arm=arm, paths=0, n=0, failed=0, peak=-1.,
                                                    slack={}, settlement=0., scalar=0., checks=0))
        group['paths'] += len(tape)
        for k in ('n','failed','checks'):
            group[k] += stats[k]
        for k in ('settlement','scalar'):
            group[k] = max(group[k], stats[k])
        for k, val in stats['slack'].items():
            group['slack'][k] = min(val, group['slack'].get(k, np.inf))
        z = au.table(a)
        if stats['peak'] > group['peak']:
            group.update(peak=stats['peak'], tag=tag, row=int(np.argmax(z['raw_max'])))
        bins = data.setdefault((mode,arm), {k:[] for k in COLUMNS})
        for k in COLUMNS:
            bins[k].append(z[k].reshape(tape.shape).copy())
        records.append(dict(tag=tag, n=stats['n'], failed=stats['failed'], peak=stats['peak'],
                            settlement=stats['settlement'], slack=stats['slack']['inventory_gap']))
    require(len(records) == len(idx['parts']) == len({r['tag'] for r in records}), 'Partition')
    for key, vals in data.items():
        data[key] = {k:np.vstack(v) for k, v in vals.items()}
    for g in groups.values():
        with np.load(folder/g['tag']/'history.npz', allow_pickle=False) as z:
            g['probe'] = au.scalar(m, z['data'], g['row'], g['tag'], 'worst')
    require(peaks['lag'] < 1e-12 and peaks['accounting'] < 1e-12 and peaks['premium'] < rp.PLAN['raw'],
            'Timing and accounting')
    comparisons, tables = summarize(cases, groups, data)
    concentration, samples = [], []
    for k, case in enumerate(cases):
        if case['draw'] is None and not groups['iid',k]['failed']:
            p,q = changes(start_series(case, data['iid',k]), WINDOWS[0])
            v, rows = carry_screen.screen(p,q,'arm'+str(k))
            concentration.append(v)
            samples.extend(rows)
    tables.update({'blocks.csv':records, 'influence.csv':samples})
    return dict(groups=list(groups.values()), comparisons=comparisons, gates=peaks,
                concentration=concentration), tables


def validate(rec):
    check_hashes(rec, FILES)
    require(rec['policy'] == PLAN['weights'] and len(rec['groups']) == 32 and len(rec['comparisons']) == 11
            and len({(x['mode'], x['arm']) for x in rec['groups']}) == 32, 'Arms')
    for r in rec['groups']:
        count = 32 if r['mode'] == 'stress' else PLAN['panels'][-1]
        require(r['paths'] == count and r['n'] == count*PLAN['H'] and r['probe']['tag'] == r['tag'], 'Path coverage')
        if not r['failed']:
            require(r['peak'] <= rp.PLAN['raw'] and r['settlement'] <= rp.PLAN['settlement']
                    and min(r['slack'].values()) > 0, 'Raw gate')
    require(sum(r['n'] for r in rec['groups']) == rec['n'] == 1148928 and
            sum(r['failed'] for r in rec['groups']) == rec['failed'], 'Sample')
    for v in rec['concentration']:
        require(v['n'] == 1024 and len(v['ranges']) == 15 and 0 <= v['both'] <= v['at_least_market'],
                'Full paired influence checks')
    for r in rec['comparisons']:
        if r['iid_pass']:
            require(len(r['windows']) == 4 and all(t['identity'] < 1e-15 and t['n'] == 1024 for t in r['windows']),
                    'Covariance panel')
    return rec


def audit(base, root, source, folder, out):
    sig = fingerprints(FILES)
    m, info = rp.policy.load(base, root)
    cases = run.inputs(base, root, source)
    idx = read(folder/'index.json')
    check_hashes(idx, run.FILES)
    require(idx['plan'] == PLAN and idx['cases'] == cases and idx['parts'].keys() ==
            {p.parent.name for p in folder.glob('*/audit.json')}, 'Run identity')
    results, tables = summary(m, folder, idx, cases)
    require(sig == fingerprints(FILES), 'Source drift')
    rec = validate(dict(sha256_lf=sig, policy=info['weights'], signature=digest(folder/'index.json'),
                   start=idx['start'], end=idx['end'], n=idx['visited'], failed=idx['failed'], **results))
    return finish(private_directory(out), rec, {k:v for k,v in tables.items() if v})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for x in ('base','root','source','folder','out'):
        p.add_argument('--'+x, type=Path)
    p.add_argument('--publish', action='store_true')
    a = vars(p.parse_args())
    public = a.pop('publish')
    if any(a.values()):
        require(all(a.values()), 'Full input required')
        record = audit(**a)
        if public:
            write_json(OUT, record)
    else:
        require(not public, 'No private run')
        record = validate(read(OUT))
    print(record['n'], record['failed'], record['gates'])
