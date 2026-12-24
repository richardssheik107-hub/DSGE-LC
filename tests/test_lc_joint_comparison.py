"""Independent checks of published summaries and small monthly evidence blocks.

Run python -B -m tests.test_lc_joint_comparison --local BASE OLD ROOT GROUP OUT
for a complete, published group. No policy arrays, training arrays or solves.
"""
import hashlib
import sys
import unittest
from itertools import product
from pathlib import Path

import numpy as np

from scripts.lc_evidence import joint_comparison as jc
from scripts.lc_evidence.record import check_hashes, digest, read, require, rows


RHO = {'separate': 0., 'plus': .5, 'minus': -.5}
DRAWS = {'first': (16, 120, 202612250001), 'long': (32, 240, 202612250002),
         'fresh': (16, 120, 202612250003), 'reference': (16, 120, 202612241648)}
SHORT = [20, 36, 60, 76, 92]
LONG = SHORT + [116, 132, 148, 164, 180, 196, 212]
METRICS = 'pq pi pb qi qb ib partial_ib_pq sd_p sd_q sd_i sd_b'.split()
PARTS = 'plan unanticipated expected_inventory discount raw_gap'.split()
FIELDS = METRICS + ['lag_qi', 'miss', *PARTS, 'flagged']
PLAN_CHECKS = ['plan_foc', 'reduced_crosscheck', 'plan_new_check', 'stock_interior', 'mean_decomposition']
RAW_SHA = 'eae12de5b09ff4797364c07d843d06af066016b37eb8f5f8e3c39cbe03523208'


def close(a, b, tol=1.e-13):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0., equal_nan=False)


def keys(group):
    if group == 'ratio':
        return [('ratio', 4, 'separate', d) for d in ('first', 'fresh', 'reference')]
    require(group in ('first', 'long'), 'Unknown comparison')
    return [('ordinary', s, label, group) for s in (4, 1) for label in RHO]


def key(r):
    return r['rule'], int(r['s']), r['label'], r['design']


def starts(design):
    return LONG if design == 'long' else SHORT


def public(group):
    path = jc.certificate(group)
    require(path.is_file(), f'{group} certificate missing, pending verification')
    v = jc.validate(read(path), keys(group))
    require(jc.groups(group) == keys(group) and jc.st.mj.METRICS == METRICS and
            jc.PLAN['labels'] == RHO and jc.PLAN['stock'] == .5 and jc.PLAN['parts'] == PARTS and
            jc.PLAN['criteria'] == ['pq', 'pi', 'partial_ib_pq', 'lag_qi'], 'Design drift')
    require(v['observed'] == read(jc.VERIFY/'lc_evidence_call_off_screen_20261224.json')['range'],
            'Market range changed')
    seen = set()
    for r in v['cases']:
        rule, s, label, d = key(r)
        n, t, seed = DRAWS[d]
        plan = jc.ratio.PLAN if rule == 'ratio' else jc.paths.PLAN
        require(plan['designs'][d] == [n, t, seed] and plan['starts'][d] == starts(d) and
                r['k'] > 0 and r['h'] > 0 and (r['ratio'] is None) == (rule == 'ordinary'),
                'Path design or representation')
        close(r['link'], RHO[label]*np.sqrt(r['k']*r['h']))
        ids = tuple(r[k] for k in ['policy', 'correction', 'training', 'metadata', 'ratio'])
        seen.add(ids)
        for h in [r['archive'], *(ids if group == 'ratio' else ids[:-1])]:
            require(isinstance(h, str) and len(h) == 64 and len(bytes.fromhex(h)) == 32, 'Invalid fingerprint')
        g, count = r['market'], n*len(starts(d))
        require(0 <= g['all_metrics'] <= g['all_corr'] <= min(g['inside'][:7]) and
                len(g['inside']) == 11 and all(0 <= x <= count for x in g['inside']) and
                g['criteria'] <= min(g['inside'][i] for i in (0, 1, 6)) and
                g['criteria']-g['criteria_with_bad'] <= count-g['bad'] and
                g['bad'] <= min(r['failures'], (n-r['complete'])*len(starts(d))) and
                0 <= r['plan_check'] <= r['peak'] and n-r['complete'] <= r['failures'] and
                (r['through60'] == n) == (r['first'] is None or r['first'] >= 60),
                'Unaccounted flags or windows')
        lo, mid, hi = [np.array(g[k]) for k in ('minimum', 'median', 'maximum')]
        require(np.all(lo <= mid) and np.all(mid <= hi) and min(lo[:7]) >= -1.-1.e-12 and
                max(hi[:7]) <= 1.+1.e-12 and min(lo[7:]) > 0 and len(g['miss_decomposition']) == 5 and
                abs(g['miss_decomposition'][4]) <= g['raw_score_gap']+1.e-14 and
                (label != 'separate' or g['miss_decomposition'][2] == 0.), 'Moment ranges')
    require(len(seen) == (1 if group == 'ratio' else 6) and
            len({r['archive'] for r in v['cases']}) == len(keys(group)), 'Rule or path identities')
    tables = {'changes.csv'} | ({'failures.csv'} if any(r['failures'] for r in v['cases']) else set())
    require(set(v['local_sha256']) == tables, 'Failure ledger missing')
    return v


def moments(x):
    """One sample at a time, including an intercept for the partial correlation."""
    design = np.column_stack((np.ones(len(x)), x[:, :2]))
    y = x[:, 2:]
    residuals = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return np.r_[np.corrcoef(x.T)[np.triu_indices(4, 1)], np.corrcoef(residuals.T)[0, 1],
                 x.std(axis=0, ddof=1)]


def series(p, q, stock, basis):
    return np.column_stack([np.diff(np.log(p)), np.diff(np.log(q)), np.diff(np.log(stock)), basis[1:]])


def observed(base):
    path = base/'续期联合_20261223/市场核验B/calendar.csv'
    calendar = rows(path, read(jc.st.mj.OUT)['local_sha256']['calendar.csv'])
    months = [str(np.datetime64('2024-05')+i) for i in range(16)]
    clocks = [str(i) for i in range(1, 11)] + ['week', 'end']
    by = {(r['month'], r['slot']): r for r in calendar}
    require(len(by) == len(calendar) == 204, 'Calendar coverage')
    profiles = {'full': [], 'now': [], 'lag': []}
    for stock, quote, slot in product(['smm', 'mysteel'], ['close', 'settle'], clocks):
        subset = [by[m, slot] for m in months]
        for m, row in zip(months, subset):
            contract = 'LC' + str(np.datetime64(m)+1)[2:].replace('-', '')
            require(row['day'][:7] == m and row['contract'] == contract and row['matched'] == 'True',
                    'Wrong quote match')
        p, cpi, q, i, f = np.array([[float(r[k]) for r in subset] for k in ('spot', 'cpi', 'q', stock, quote)])
        x = series(p/cpi, q, i, np.log(f/p))
        profiles['full'].append(moments(x))
        profiles['now'].append(moments(x[1:]))
        profiles['lag'].append(moments(np.column_stack((x[1:, :2], x[:-1, 2], x[1:, 3]))))
    return {k: np.array([np.min(a, 0), np.max(a, 0)]) for k, a in profiles.items()}


def window(z, path, start, lam):
    """Time first. The plan is made in months 1..14, delivered in months 2..15."""
    def take(k):
        return z[k][start:start+16, path]
    p, q, i, f, u = map(take, ['spot', 'q', 'inv', 'forward', 'planned'])
    stock = i + .5*(take('client')+take('earmarked'))
    panel = series(p, q, stock, np.log(f/p))
    lag = np.corrcoef(panel[1:, 1], panel[:-1, 2])[0, 1]
    prev = q[1:-1]
    growth = np.diff(q[1:])/prev
    ds = np.diff(stock[:-1])/stock[:-2]
    realized = q[2:] - u[1:-1]
    mean, inv, disc = (take(k)[1:-1] for k in ('expected_miss', 'expected_stock', 'discount_term'))
    parts = np.column_stack([u[1:-1]-prev, realized-mean, -lam*inv, -disc,
                             mean+lam*inv+disc])/prev[:, None]
    close(parts.sum(1), growth)
    def score(v):
        return np.cov(ds, v)[0, 1]/(ds.std(ddof=1)*growth.std(ddof=1))
    miss = score(realized/prev)
    scores = np.array([score(x) for x in parts.T])
    close(scores[1:].sum(), miss, 1.e-12)
    close(scores.sum(), np.corrcoef(ds, growth)[0, 1], 1.e-12)
    return np.r_[moments(panel), lag, miss, scores, not take('passed').all()], max(abs(parts[:, 4]))


def windows(z, r, ranges):
    ids = list(product(starts(r['design']), range(r['paths'])))
    pairs = [window(z, i, t, r['link']/r['k']) for t, i in ids]
    a = np.stack([row for row, _ in pairs])
    full = a[:, :11]
    lag, miss, bad = a[:, 11], a[:, 12], a[:, -1].astype(bool)
    lo, hi = np.asarray(ranges['full'])
    inside = (full >= lo) & (full <= hi)
    passes = inside[:, [0, 1, 6]].all(1) & (lag >= ranges['lag'][0][3]) & (lag <= ranges['lag'][1][3])
    g = dict(minimum=full.min(0), median=np.median(full, 0), maximum=full.max(0),
             inside=inside.sum(0), all_corr=inside[:, :7].all(1).sum(), all_metrics=inside.all(1).sum(),
             count=len(a), bad=bad.sum(), criteria=passes.sum(), criteria_with_bad=(passes & bad).sum(),
             lag_qi=np.median(lag), miss_mean=miss.mean(), miss_median=np.median(miss), miss_sd=miss.std(),
             miss_decomposition=a[:, 13:18].mean(0), raw_score_gap=max(abs(a[:, 17])),
             expected_error=max(err for _, err in pairs))
    return ids, a, g


def verify_raw(data, r, n):
    """All 560 stored residuals; no reconstruction of unarchived future decisions."""
    names = data['labels'].tolist()
    require(len(names) == len(set(names)) == 560 and
            hashlib.sha256('\n'.join(names).encode()).hexdigest() == RAW_SHA, 'Equation order')
    idx = {k: i for i, k in enumerate(names)}
    for branch in range(16):
        for prefix, width in [('E10_E12_E29_E30.transition_branch_', 20), ('E39.successor_debt_floor_', 3)]:
            require(all(f'{prefix}{branch}[{i}]' in idx for i in range(width)), 'Incomplete branch')
    raw = data['raw']
    require(raw.shape == (12, n, 560) and np.isfinite(raw).all(), 'All equations at every point')
    def col(k):
        return raw[:, :, idx[k]]
    close(col('settlement'), data['settlement'], 0.)
    # Bond Euler equation for the producer gives the total pricing weight.
    weight = data['bond_price'] - col('E35.bond_euler_WID[1]')
    error = data['expected_miss'] + r['link']/r['k']*data['expected_stock'] + data['discount_term']
    close(col('mean_decomposition'), weight*error)
    close(col('plan_foc'), -weight*error)
    peak = np.max(np.abs(raw), axis=2)
    np.testing.assert_array_equal(peak, data['peak'])
    ok = (peak <= 1.e-8) & (data['floor'] > 0) & (data['settlement'] <= 1.e-12)
    np.testing.assert_array_equal(ok, data['passed'])
    binding = np.asarray(names)[np.abs(raw).argmax(2)]
    return ok, binding, max(np.max(abs(col(k))) for k in PLAN_CHECKS)


def transitions(z, r):
    _, s, _, d = key(r)
    n, t, seed = DRAWS[d]
    x = z['state']
    require(x.shape == (t, n, 27), 'State dimension')
    noise = np.random.default_rng(seed).integers(16, size=(n, t-1))
    tape = np.vstack((np.arange(n) % 16, noise.T))
    np.testing.assert_array_equal(tape, z['sign'])
    shock = np.array(list(product((-1., 1.), repeat=4)))[tape]*[.0025, .01, .01, .01]
    close(x[0, :, :4], shock[0])
    close(x[0, :, 4:], np.broadcast_to(x[0, 0, 4:], (n, 23)))
    close(r['h'], s*x[0, 0, 16]/x[0, 0, 4])
    close(x[:, :, 0]-x[:, :, 23], shock[:, :, 0])
    close(x[1:, :, 1:4], x[:-1, :, 1:4]*[.75, .70, .80]+shock[1:, :, 1:4])
    close(x[1:, :, 23], .8*x[:-1, :, 0]+2*shock[:-1, :, 0]+x[:-1, :, 24])
    close(x[1:, :, 24], shock[:-1, :, 0])
    q, c, i, f = (z[k] for k in ['q', 'c', 'inv', 'forward'])
    due = .75*c+.25*x[:, :, 5]
    future = [q, c, .97*(x[:, :, 6]+x[:, :, 10]), x[:, :, 8], z['j'], x[:, :, 7], .97*x[:, :, 9]]
    close(x[1:, :, 4:11], np.stack(future, axis=2)[:-1])
    close(x[1:, :, 14:16], z['h'][:-1, :, :2])
    close(x[1:, :, 16:20], np.stack([f, z['planned'], i, due], axis=2)[:-1])
    close(z['due'], x[:, :, 19])
    close(z['client'], z['earmarked'])
    close(.99*(z['client']+z['earmarked']), .25*due)
    close(z['physical'], i+z['client']+z['earmarked'])
    close(z['delivered'], q+.99*x[:, :, 18]-i)
    close(z['delivered'], z['ds']+.75*z['due']+z['client']+z['earmarked'])
    close(z['adjustment'], .5*r['h']*(i-x[:, :, 18])**2)
    close(z['adjust_deriv'], r['h']*(i-x[:, :, 18])+r['link']*(q-x[:, :, 17]))
    close(z['premium'], z['forecast']-f)
    close(z['basis'], f-z['spot'])
    # Every realized child of 16 equiprobable branches obeys |x_j-mean| <= sqrt(15)*pop_sd.
    realized = q[1:]-z['planned'][:-1]-z['expected_miss'][:-1]
    require((z['surprise_std'] >= 0).all() and
            (abs(realized) <= np.sqrt(15.)*z['surprise_std'][:-1]+1.e-13).all(), 'Realized child')


def archive(root, r):
    rule, s, label, design = key(r)
    n, t, _ = DRAWS[design]
    folder = root/('paths' if rule == 'ordinary' else 'ratio_paths')/f's{s}_{label}'/design
    path = folder/'audit.json'
    rec = read(path)
    meta = rec['meta']
    engine = jc.paths if rule == 'ordinary' else jc.ratio
    check_hashes(meta, engine.FILES)
    require(r['archive'] == digest(path) and meta['plan'] == engine.PLAN and
            key(dict(meta, rule=rule)) == key(r) and len(rec['blocks'])*12 == t, 'Archive mismatch')
    for k, source in [('k', 'k'), ('h', 'kI'), ('link', 'interaction'), ('policy', 'policy'),
                      ('correction', 'correction'), ('training', 'training_rows')]:
        require(r[k] == meta[source], f'Mismatched {k}')
    blocks, failed, checks = [], [], []
    last = None
    for j, block in enumerate(rec['blocks']):
        file = folder/f't{12*j}.npz'
        require(block['time'] == 12*j and block['sha'] == digest(file) and
                read(file.with_suffix('.json')) == dict(block, input=meta), 'Block identity')
        with np.load(file, allow_pickle=False) as data:
            z = {k: data[k] for k in data.files}
        ok, binding, plan = verify_raw(z, r, n)
        checks.append(plan)
        require(block['failures'] == (~ok).sum() and block['peak'] == z['peak'].max(), 'Block totals')
        for a, b in np.argwhere(~ok):
            failed.append((*key(r), int(b), 12*j+int(a), z['peak'][a, b], binding[a, b],
                           z['floor'][a, b], z['sign'][a, b]))
        if last is not None:
            np.testing.assert_array_equal(last, z['state'][0])
        last = z.pop('last')
        del z['labels'], z['raw']
        require(all(v.shape[:2] == (12, n) and np.isfinite(v).all() for v in z.values()), 'Block dimensions')
        blocks.append(z)
    np.testing.assert_array_equal(last, blocks[-1]['state'][-1])
    z = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    transitions(z, r)
    ok = z['passed']
    stats = dict(points=t*n, paths=n, failures=len(failed), first=failed[0][5] if failed else None,
                 complete=ok.all(0).sum(), through60=ok[:60].all(0).sum(), peak=z['peak'].max(),
                 floor=z['floor'].min(), settlement=z['settlement'].max(), plan_check=max(checks))
    for k, value in stats.items():
        require(r[k] == value, f'Incorrect {k} for {key(r)}')
    return z, failed


def metadata(base, old, root, r):
    rule, s, label, _ = key(r)
    if rule == 'ratio':
        folder = root/'ratio'/f's{s}_{label}'
    elif label == 'separate':
        home = base/'夜间推进_20261223/原料投影政策' if s == 4 else old/'fit6'
        folder = home/f'same_all_peak_{s}_joint_buffer'
    else:
        folder = root/'fit'/f's{s}_{label}'
    path = folder/'metadata.json'
    m = read(path)
    require(digest(path, True) == r['metadata'] and m['policy'] == r['policy'] and
            m['correction'] == r['correction'] and m['sample'] == r['training'] and
            m.get('ratio') == r['ratio'], 'Archive and metadata do not identify the same rule')


def audit_tables(root, out, v):
    ranges = v['observed']
    changes = rows(out/'changes.csv', v['local_sha256']['changes.csv'])
    position, failed = 0, []
    for r in v['cases']:
        z, bad = archive(root, r)
        failed.extend(bad)
        ids, matrix, stats = windows(z, r, ranges)
        batch = changes[position:position+len(ids)]
        position += len(ids)
        require([(*key(u), int(u['start']), int(u['path'])) for u in batch] ==
                [(*key(r), *id_) for id_ in ids], 'Unpaired paths or incorrect starts')
        close(np.array([[float(row[k]) for k in FIELDS] for row in batch]), matrix, 1.e-11)
        require(set(stats) == set(r['market']), 'Incomplete market statistics')
        for k, value in stats.items():
            close(r['market'][k], value, 1.e-14 if k == 'expected_error' else 1.e-11)
    require(position == len(changes), 'Extra windows')
    file = out/'failures.csv'
    require(file.is_file() == bool(failed), 'Wrong failure ledger')
    actual = rows(file, v['local_sha256'][file.name]) if failed else []
    entries = [(*key(u), int(u['path']), int(u['t']), float(u['peak']), u['binding'],
                float(u['floor']), int(u['shock'])) for u in actual]
    require(entries == failed, 'Dropped, reordered or incorrect failures')
    return position, len(failed)


def local(base, old, root, group, out):
    v = public(group)
    require(v == read(out/'audit.json'), 'Public and local reports differ')
    for r in v['cases']:
        metadata(base, old, root, r)
    for name, bounds in observed(base).items():
        close(bounds, v['observed'][name], 1.e-10)
    count, failed = audit_tables(root, out, v)
    print(group, 'checked windows', count, 'retained failed points', failed)


class JointComparison(unittest.TestCase):
    def test_ratio(self):
        public('ratio')

    def check_if_published(self, group):
        if not jc.certificate(group).is_file():
            reason = group+' not published; pending verification'
            print(reason, file=sys.stderr)
            self.skipTest(reason)
        public(group)

    def test_first(self):
        self.check_if_published('first')

    def test_long(self):
        self.check_if_published('long')
        if jc.certificate('first').is_file():
            # Repeated horizon experiments must refer to the same six policies.
            def rules(group):
                fields = ['s', 'label', 'policy', 'correction', 'training', 'metadata', 'k', 'h', 'link']
                return [tuple(r[k] for k in fields) for r in read(jc.certificate(group))['cases']]
            self.assertEqual(rules('first'), rules('long'))

    def test_missing_branch_rejected(self):
        names = np.array([f'equation_{i}' for i in range(560)])
        with self.assertRaisesRegex(ValueError, 'Equation order'):
            verify_raw({'labels': names}, {}, 1)

    def test_flagged_windows_and_signed_terms(self):
        # Distinct failures bracket the end of window 1 and start of window 2.
        rng = np.random.default_rng(20261225)
        names = ['spot', 'forward', 'q', 'inv', 'client', 'earmarked', 'planned',
                 'expected_miss', 'expected_stock', 'discount_term']
        z = {k: rng.uniform(1., 2., (120, 2)) for k in names}
        z['state'] = np.zeros((120, 2, 27))
        z['physical'] = z['inv']+z['client']+z['earmarked']
        z['passed'] = np.ones((120, 2), dtype=bool)
        z['passed'][[35, 36, 111], 1] = False
        z['planned'][34, 1] *= 2.
        bounds = {k: np.outer([-100., 100.], np.ones(11)) for k in ('full', 'lag')}
        for rho in RHO.values():
            r = dict(design='first', link=rho, k=2., paths=2)
            _, matrix, stats = windows(z, r, bounds)
            g, observed_rows = jc.summaries({k: a.swapaxes(0, 1) for k, a in z.items()}, r, bounds)
            close(observed_rows, matrix, 1.e-12)
            self.assertEqual((g['count'], g['criteria'], g['bad'], g['criteria_with_bad']), (10, 10, 2, 2))
            for k, value in stats.items():
                close(g[k], value, 1.e-12)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        _, _, base_, old_, root_, group_, out_ = sys.argv
        local(Path(base_), Path(old_), Path(root_), group_, Path(out_))
    else:
        unittest.main()
