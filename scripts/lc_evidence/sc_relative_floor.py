"""#311. Joint SC and other-route denominator choices, not differences of SDs."""
import argparse
from decimal import Decimal, localcontext
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import production_followup as pf, sc_util_floor as u
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped,
                     private_directory, read, require, rows, write_json)


DOC = ROOT/'references/lc_evidence_sc_relative_floor_20261225.json'
PLAN = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*u.FILES, pf.OUT, DOC, Path(__file__).resolve()]))
DESIGN = list(product(PLAN['bands'], PLAN['sets']))
DATES = u.DATES
sm = u.sm


def source(preview):
    """A preview requires the private #307 preview. A complete run uses the final certificate."""
    if preview is not None:
        path = preview/'audit.json'
        info = u.validate(read(path), True)
        groups, files = u.PREVIEW, FILES
    else:
        path = u.OUT
        info = u.validate(read(path))
        groups, files = sm.CONFIG, [*FILES, sm.OUT, u.OUT]
    require([DATES[0], DATES[-1]] == PLAN['months'] and len(DATES) == 22 and
            u.UNITS == 10**18 and u.GUARD == 2 and u.PLAN['max_sd_gap'] == 1.e-9, 'Same #307 rules')
    return info, groups, files, digest(path, True)


def tick(a, b):
    """Rounded log of a ratio, in 1e-18 units. Never round the ratio to a float."""
    with localcontext() as ctx:
        ctx.prec = 64
        require(0 < a < 10**9 and 0 < b < 10**9, 'Positive source quantities')
        return int(((Decimal(a)/Decimal(b)).ln()*u.UNITS).to_integral_value())


def intervals(tl, th, sl, sh, mode):
    """Return the remaining two routes' capacity interval, not an interval for T."""
    require(0 < tl <= th and 0 < sl <= sh and mode in PLAN['sets'], 'Capacity bounds')
    if mode == 'linked':
        # #292 subtracted the largest R at the lowest T, and conversely.
        rl, rh = th-sh, tl-sl
    else:
        # Deliberately abandon the two rate bounds, keeping T=S+R only.
        rl, rh = tl-sh, th-sl
    require(0 < rl <= rh, 'Nonpositive or unordered residual')
    return rl, rh


def recover(row, w):
    """Interpolate the paired corners to realize the proposed log ratio w."""
    with localcontext() as ctx:
        ctx.prec = 64
        z = (Decimal(w)/u.UNITS).exp()
        sl, sh, rl, rh = [row[k] for k in ('sl', 'sh', 'rl', 'rh')]
        weight = (z*rh-sl)/((sh-sl)+z*(rh-rl))
        s = sl+weight*(sh-sl)
        r = rh-weight*(rh-rl)
        require(0 <= weight <= 1 and row['tl'] <= s+r <= row['th'] and sl <= s <= sh and
                rl <= r <= rh and abs(s/r-z) < Decimal('1e-50'), 'Simultaneous capacity witness')
        return s, r


def inputs(base, night, archive, info):
    q, bands, _ = u.inputs(base, night, archive)
    src = mapped([r for r in rows(night/'产量延续A/核验/vintages.csv',
                  read(pf.OUT)['local_sha256']['vintages.csv']) if r['source'] == 'th0723'], 'month')
    for key in ('primary', 'sc'):
        sd = np.std(np.diff(np.log(q[key])), ddof=1)
        require(abs(sd-info['raw'][key]['monthly'][0]) < 1.e-12, 'Same published production')
    data = []
    for band, mode in DESIGN:
        for i, date in enumerate(DATES):
            sl, sh = [Decimal(v[i]) for v in bands['sc', band]]
            tl, th = [Decimal(v[i]) for v in bands['primary', band]]
            rl, rh = intervals(tl, th, sl, sh, mode)
            a, b = int(q['sc'][i]), int(q['primary'][i]-q['sc'][i])
            report = src[date]
            require(a == int(report['sc']) and b == int(report['mica'])+int(report['salt']),
                    'Different reported tonnes')
            if mode == 'linked':
                for d, target in ((-1, rl), (1, rh)):
                    implied = sum(Decimal(2*int(report[k])+d)*100/(2*int(report[k+'_rate'])-d)
                                  for k in ('mica', 'salt'))
                    require(abs(implied-target) < Decimal('1e-6'), 'Other-route rate reconstruction')
            data.append(dict(band=band, mode=mode, month=date, sc=a, remaining=b, tl=tl, th=th,
                             sl=sl, sh=sh, rl=rl, rh=rh, y=tick(a, b), lo=tick(sl, rh), hi=tick(sh, rl)))
    return data


def solve(data):
    details, floors = [], {}
    for band, mode in DESIGN:
        base = [r for r in data if (r['band'], r['mode']) == (band, mode)]
        require([r['month'] for r in base] == DATES, 'Original calendar')
        records = []
        for omit in ['', *DATES]:
            keep = [i for i, t in enumerate(DATES) if t != omit]
            retained = [base[i] for i in keep]
            edges = [(i-1, i) for i in range(1, len(keep)) if keep[i] == keep[i-1]+1]
            y, lo, hi = [[r[k] for r in retained] for k in ('y', 'lo', 'hi')]
            proof, conflict = u.minimize(y, lo, hi, edges, False)
            require(conflict is None and proof is not None, 'Each ratio interval is feasible')
            for r, w in zip(retained, json.loads(proof['witness']), strict=True):
                recover(r, w)
            raw = float(np.std([(y[j]-y[i])/u.UNITS for i, j in edges], ddof=1))
            records.append(dict(band=band, mode=mode, omit=omit, n=len(edges), raw=raw, **proof))
        details.extend(records)
        floors[band+'_'+mode] = dict(full=u.extrema(records[:1]), relaxed=u.extrema(records),
            omit=min(records, key=lambda r: r['upper'])['omit'],
            gap=max(r['upper']-r['lower'] for r in records))
    raw = [r['raw'] for r in details[:23]]
    return details, floors, [raw[0], min(raw), max(raw)]


def model(night, market, g, label, previous):
    """Rebuild the joint ratio on identical dates. Never divide reported marginal SDs."""
    meta, path = sm.verify(market, g, label)
    parent = [r for r in previous['cases'] if (r['group'], r['label']) == (g, label)]
    require(len(parent) == 2 and all(r['source'] == meta['sha'] for r in parent), 'Same #307 history')
    day = market.parent
    blocks = []
    for design in sm.PLAN['designs']:
        info, z, m = sm.t.frozen(night/'交互A', day/'整程A', day/'重解A', g, label, design)
        require(all(info[k] == x for k, x in meta['inputs'][design].items()), 'Archive linkage')
        route, K, _ = sm.t.recover(m, z)
        def pack(values):
            return np.vstack([values[:, i:i+22] for i in sm.t.mc.PLAN['starts'][design]])
        sc, other = pack(route[:, :, 0]), pack(route[:, :, 1:].sum(-1))
        q, k = pack(z['q']), pack(K)
        require(min(sc.min(), other.min(), k.min()) > 0, 'Positive model quantities')
        np.testing.assert_allclose(sc+other, q, rtol=0., atol=1.e-12)
        joint = np.diff(np.log(sc/other), axis=1)
        primary, first = [np.diff(np.log(x/k), axis=1) for x in (q, sc)]
        np.testing.assert_allclose(joint, first-np.diff(np.log(other/k), axis=1), rtol=0., atol=1.e-12)
        values = np.column_stack([np.std(x, axis=1, ddof=1) for x in (joint, primary, first)])
        blocks.append((values, ~pack(z['passed']).all(1)))
    sd, flags = [np.concatenate(a) for a in zip(*blocks, strict=True)]
    require(sd.shape == (352, 3) and all(r['bad'] == flags.sum() for r in parent), 'All flagged windows')
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(flags, z['flags'])
        for i, k in enumerate(('primary', 'sc'), 1):
            np.testing.assert_allclose(sd[:, i], z[k+'_load_0.5'][:, 8], atol=2.e-12, rtol=0.)
    return meta['sha'], sd[:, 0], flags


def validate(v, preview=None):
    previous, groups, files, fingerprint = source(preview)
    check_hashes(v, files)
    require(v['plan'] == PLAN and v['preview'] == (preview is not None) and v['upstream'] == fingerprint
            and [*v['floors']] == [a+'_'+b for a, b in DESIGN] and len(v['raw']) == 3
            and 0 < v['raw'][1] <= v['raw'][0] <= v['raw'][2], 'Plan, parent and quantities')
    require([(r['group'], r['label']) for r in v['cases']] == list(groups), 'All candidates')
    for key, x in v['floors'].items():
        require(x['omit'] in ['', *DATES] and 0 <= x['gap'] <= u.PLAN['max_sd_gap']
                and x['relaxed'][0] <= x['full'][1], 'Deletion support')
        for span in ('full', 'relaxed'):
            lo, hi = x[span]
            require(0 <= lo <= hi <= lo+u.PLAN['max_sd_gap']
                    and v['floors'][key.replace('main', 'wide')][span][0] <= hi
                    and v['floors'][key.replace('_linked', '_independent')][span][0] <= hi,
                    'Nested feasible sets')
    pooled = v['pooled']
    require(pooled['n'] == 352*len(groups) and pooled['bad'] == sum(r['bad'] for r in v['cases'])
            and pooled['maximum'] == max(r['maximum'] for r in v['cases']), 'All windows')
    for r in [*v['cases'], pooled]:
        if r is not pooled:
            expected = [a for a in previous['cases'] if (a['group'], a['label']) == (r['group'], r['label'])]
            require(r['n'] == 352 and all(r['source'] == a['source'] and r['bad'] == a['bad']
                                          for a in expected), 'Source and flags')
        require(0 < r['minimum'] <= r['median'] <= r['maximum'] and 0 <= r['bad'] <= r['n']
                and list(r['bounds']) == list(v['floors']), 'Comparison')
        for key, blocks in r['bounds'].items():
            for j, (a, span) in enumerate(zip(blocks, ('full', 'relaxed'), strict=True)):
                n, bad, unresolved, ratio = a
                lo = v['floors'][key][span][0]
                require(0 <= bad <= min(r['bad'], n) and 0 <= n <= r['n'] and 0 <= unresolved <= r['n']-n
                        and ratio == lo/r['maximum'] and (n == r['n']) == (lo > r['maximum']),
                        'Lower-bound exclusions')
                if r is pooled:
                    require(a[:3] == [sum(b['bounds'][key][j][k] for b in v['cases']) for k in range(3)],
                            'Totals')
    return v


def run(base, night, archive, market, out, preview=None):
    private_directory(out)
    previous, groups, files, fingerprint = source(preview)
    data = inputs(base, night, archive, previous)
    details, floors, raw = solve(data)
    cases, tab, all_sd, all_bad = [], [], [], []
    for g, label in groups:
        sha, sd, flags = model(night, market, g, label, previous)
        tag = dict(group=g, label=label)
        cases.append(dict(**tag, source=sha, **u.evaluate(sd, flags, floors)))
        tab.extend(dict(**tag, index=i, bad=bool(flags[i]), sd=float(x)) for i, x in enumerate(sd))
        all_sd.extend(sd)
        all_bad.extend(flags)
    info = dict(plan=PLAN, sha256_lf=fingerprints(files), preview=preview is not None, upstream=fingerprint,
                cases=cases, pooled=u.evaluate(all_sd, all_bad, floors), floors=floors, raw=raw)
    return finish(out, validate(info, preview), {'ratios.csv': data, 'bounds.csv': details, 'windows.csv': tab})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('base', 'night', 'archive', 'market', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--preview', type=Path, help='Private #307 nine-policy folder only')
    parser.add_argument('--publish', action='store_true')
    a = parser.parse_args()
    require(not (a.preview is not None and a.publish), 'No partial publication')
    report = run(a.base, a.night, a.archive, a.market, a.out, a.preview)
    if a.publish:
        write_json(OUT, report)
    print('Preview' if a.preview is not None else 'Complete', report['pooled'])
