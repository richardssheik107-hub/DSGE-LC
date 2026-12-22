"""Compare per-history and pooled two-window restrictions on the same frozen G6 paths."""
import argparse
from pathlib import Path

import numpy as np

from . import feed_nested as ne
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY / 'lc_evidence_feed_windows_20261223.json'
SOURCES = [VERIFY / ('lc_evidence_feed_' + k + '_20261223.json')
           for k in ('domain', 'outcomes', 'transfer_read')]
FILES = [*ne.FILES, ne.OUT, *SOURCES, Path(__file__).resolve()]
PLAN = dict(window=[53, 64, 68], batches=dict(matched=32, second=8, holdout=16, fresh=16),
            comparison='real/close10/expiry_spot', quotes=['forward', 'forecast'],
            scope='G6. Simple returns. All original random sequences. Forecast is a diagnostic, '
                  'not a new equilibrium. Never pool observations across economic designs.')


def inputs():
    d, o, t = [read(src)['cases'] for src in SOURCES]
    return {**{k: (d[k]['projection'], z) for k, z in o.items()},
            **{k: (z['primary'], z['updated']) for k, z in t.items()}}


def threshold():
    x = read(ne.OUT)
    check_hashes(x, ne.FILES)
    k = PLAN['comparison']
    return ne.compute(*ne.targets()[k], x['tests'][k])


def extract(root, key, pair):
    a, z = pair
    require(a['frozen'] == z['correction'] and a['policy'] == z['policy'], 'Rule mismatch')
    data = []
    for name, record, field, subset in [('原料投影冻结', a, 'archive', ['matched','second','holdout']),
                                        ('投影扩展', z, 'audit', ['fresh'])]:
        directory = root/name/key
        require(digest(directory/'audit.json') == record[field], 'Archive')
        raw = rows(directory/'rows.csv', record['local']['rows.csv'])
        for tag in subset:
            block = [r for r in raw if r['tag'] == tag]
            n = PLAN['batches'][tag]
            horizon = (120 if tag == 'fresh' or key.startswith('214') else 96) if tag in (
                'fresh', 'holdout') else 69
            block.sort(key=lambda r: (int(r['path']), int(r['t'])))
            require(len(block) == n*horizon and all(
                r['valid'] == 'True' and (int(r['path']), int(r['t'])) == divmod(i, horizon)
                for i, r in enumerate(block)), 'Incomplete batch')
            for j in range(n):
                section = block[j*horizon:j*horizon+69]
                data.append([[float(row[k]) for k in ('spot','forward','forecast','sign')]
                             for row in section])
    x = np.array(data)
    require(x.shape == (72,69,4) and np.isfinite(x).all() and x[:, :, :3].min() > 0., 'Complete prices')
    require(len(np.unique(x[:, :, 3], axis=0)) == 72, 'Duplicate tape')
    return x[:, :, :3]


def blocks(b, e):
    """Incremental centered sums for dates 12 to 15, with independent covariance check."""
    require(b.shape == e.shape and b.ndim == 2 and b.shape[1] == 15, 'Both windows')
    def score(r):
        bx, ex = [x[:, :r] - x[:, :r].mean(1, keepdims=True) for x in (b, e)]
        return np.column_stack([(bx*bx).sum(1), -(bx*ex).sum(1), (ex*ex).sum(1)*r/(r-1)])
    s = score(11)
    inc = score(15) - s
    d = np.zeros_like(inc)
    for i in range(11, 15):
        u, v = [x[:, i] - x[:, :i].mean(1) for x in (b, e)]
        d += i/(i+1) * np.column_stack([u*u, -u*v, v*v])
    d[:, 2] = (d[:, 2]+s[:, 2]*10/11)*15/14 - s[:, 2]
    np.testing.assert_allclose(inc, d, rtol=2.e-10, atol=2.e-18)
    return np.column_stack([s, inc])


def ratios(z):
    t, g, v, dt, dg, dv = z.T
    j = v*(1/11-1/15) + dv*(1/12-1/15)
    require(np.min([t, v, dt, j]) > 0., 'Undefined statistic')
    return g/np.sqrt(t*v*10/11), dg/np.sqrt(dt*j)


def summary(z, ref):
    x, y = ratios(z)
    pooled = ratios(z.mean(0))
    lo, hi = ref['ratio']
    same = np.sign(ref['G'][1])*y >= hi
    positive = z[:, 5] > 0.
    return dict(n=len(z), delta_v_nonpositive=int(sum(~positive)), above_one=int(sum(abs(y) > 1.)),
                size=int(sum(abs(y) >= hi)), signed=int(sum(same)),
                size_positive=int(sum(positive & (abs(y) >= hi))),
                both=int(sum(positive & same & (x*np.sign(ref['G'][0]) >= lo))),
                pooled=[float(a) for a in pooled], sums=z.sum(0).tolist())


def run(root, out):
    private_directory(out)
    result = dict(plan=PLAN, sha256_lf=fingerprints(FILES), cases={})
    ref = threshold()
    table = []
    for key, pair in inputs().items():
        z = extract(root, key, pair)
        a, _, c = PLAN['window']
        p = z[:, a:c, 0]
        case = result['cases'][key] = {}
        for col, quote in enumerate(PLAN['quotes'], 1):
            f = z[:, a:c, col]
            mat = blocks((f-p)/p, (z[:, a+1:c+1, 0]-f)/p)
            by = case[quote] = {'all':summary(mat, ref)}
            offset = 0
            for tag, n in PLAN['batches'].items():
                cut = mat[offset:offset+n]
                by[tag] = summary(cut, ref)
                for path, (x, y, v) in enumerate(zip(*ratios(cut), cut[:,5], strict=True)):
                    table.append(dict(key=key, quote=quote, tag=tag, path=path, short=x, increment=y, delta_v=v))
                offset += n
    return finish(out, validate(result), {'comparisons.csv':table})


def validate(result):
    check_hashes(result, FILES)
    require(result['plan'] == PLAN and list(result['cases']) == list(inputs()), 'Cases')
    for case in result['cases'].values():
        require(list(case) == PLAN['quotes'], 'Quotes')
        for grp in case.values():
            sizes = {'all':72, **PLAN['batches']}
            require(list(grp) == list(sizes), 'Groups')
            for tag, n in sizes.items():
                r = grp[tag]
                require(r['n'] == n and 0 <= r['both'] <= min(r['signed'], r['size_positive'])
                        and max(r['signed'], r['size_positive']) <= r['size'] <= r['above_one'] <= n
                        and 0 <= r['size']-r['size_positive'] <= r['delta_v_nonpositive'] <= n,
                        'Counts')
                np.testing.assert_allclose(ratios(np.array(r['sums'])), r['pooled'], atol=1.e-12)
            for field in grp['all']:
                if field != 'pooled':
                    s = np.sum([grp[k][field] for k in PLAN['batches']], axis=0)
                    np.testing.assert_allclose(grp['all'][field], s, atol=1.e-14)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    cfg = cli.parse_args()
    report = run(cfg.root, cfg.out)
    if cfg.publish:
        write_json(OUT, report)
