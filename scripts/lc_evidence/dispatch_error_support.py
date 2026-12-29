"""#781. Exact support for centered D errors under signed rescaling."""
import argparse
import hashlib
from itertools import combinations
import json
from math import fsum
from pathlib import Path

import numpy as np

from . import dispatch_draw_count as original, dispatch_draw_shared as address
from . import dispatch_forecast_inputs as forecast
from .record import ROOT, digest, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_error_support_20261229.json'
PUBLIC = ROOT/'docs/validation'/REG.name
CLOCK = ROOT/'references/lc_evidence_dispatch_draw_20261228.json'
FOLLOW = ROOT/'references/lc_evidence_dispatch_prior_spread_20261229.json'
FILES = list(dict.fromkeys([*forecast.FILES, *address.FILES, *original.FILES,
                            CLOCK, FOLLOW, REG, Path(__file__).resolve()]))
DAYS = forecast.DAYS
AXES = forecast.MARKET
LETTERS = 8
BAND = .01
SUBSETS = tuple(k for n in range(1, 5) for k in combinations(AXES, n))
GROUPS = {'+'.join(k): frozenset(k) for k in SUBSETS}
COORDS = tuple(tuple(AXES.index(k) for k in keys) for keys in SUBSETS)
MODES = ('strict', 'relaxed')


def canonical(item):
    data = json.dumps(item, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def month(date):
    year, number = map(int, date.split('-'))
    return 12*year+number


def matches(model, target, band):
    """Columnwise support with strictly positive, freely varying multipliers."""
    require(model.ndim == 2 and model.shape[1] == len(AXES) and target.shape == (len(AXES),)
            and len(model) > 0 and np.isfinite(model).all() and np.isfinite(target).all()
            and band in (0., BAND), 'Finite centered model and target, registered band')
    same_sign = np.sign(model) == np.sign(target)
    if band == 0.:
        return same_sign
    return same_sign | (np.abs(target) < band) | ((np.abs(target) == band) & (model == 0.))


def counts_calendar(events, endings):
    """Histogram over whole calendar strings, including letters with no score."""
    require(len(events) == len(endings) > 0
            and all(type(d) is int for d in endings)
            and all(a < b for a, b in zip(endings, endings[1:]))
            and all(e.dtype == bool and e.shape in ((64,), (512,)) for e in events),
            'Complete Boolean native windows in calendar order')
    schedule = dict(zip(endings, events, strict=True))
    # State retains the two latest natural-month letters. At the first target
    # both previous letters have exactly one history leading to their state.
    state = np.ones((LETTERS, LETTERS, 1), dtype=object)
    for day in range(endings[0], endings[-1]+1):
        if day not in schedule:
            parent = state.sum(axis=0)
            state = np.repeat(parent[:, None, :], LETTERS, axis=1)
            continue
        allowed = schedule[day].reshape(-1, LETTERS, LETTERS)
        out = np.zeros((LETTERS, LETTERS, state.shape[-1]+1), dtype=object)
        for j in range(LETTERS):
            hits = allowed[:, :, j, None]
            out[:, j, 1:] = (state*hits).sum(axis=0)
            out[:, j, :-1] += (state*~hits).sum(axis=0)
        state = out
    hist = state.sum(axis=(0, 1)).tolist()
    require(sum(hist) == LETTERS**(endings[-1]-endings[0]+3), 'Complete calendar strings')
    return hist


def counts_independent(events, hits):
    hist = [1]
    for event, h in zip(events, hits, strict=True):
        count = [0]*(len(hist)+1)
        for k, n in enumerate(hist):
            count[k] += n*(len(event)-h)
            count[k+1] += n*h
        hist = count
    return hist


def pack(hist):
    maximum = max(k for k, n in enumerate(hist) if n)
    return dict(histogram=list(map(str, hist)), total=str(sum(hist)), maximum=maximum,
                maximizing_paths=str(hist[maximum]))


def summarize(events, dates):
    hits = [int(np.count_nonzero(e)) for e in events]
    calendar = counts_calendar(events, dates)
    independent = counts_independent(events, hits)
    for hist in (calendar, independent):
        total = sum(hist)
        require(all(total % len(e) == 0 for e in events)
                and sum(k*c for k, c in enumerate(hist))
                == sum(h*(total//len(e)) for h, e in zip(hits, events, strict=True)),
                'Exact count-weighted mean agrees with the monthly supports')
    high = sum(h > 0 for h in hits)
    a, b = pack(independent), pack(calendar)
    require(b['maximum'] <= high == a['maximum'], 'The shared calendar restricts independent support')
    return dict(months=high, matching_rows=sum(hits), independent=a, calendar=b,
                shared_loss=high-b['maximum']), hits


def minimal(flags):
    """Inclusion-minimal failed coordinate sets, allowing several per date."""
    require(flags.keys() == GROUPS.keys(), 'Evaluate all nonempty coordinate sets')
    return [name for name, subset in GROUPS.items() if flags[name]
            and not any(other < subset and flags[key] for key, other in GROUPS.items())]


def attribution(results, counts, n):
    month_minimal = [minimal({name: not counts[name][i] for name in GROUPS}) for i in range(n)]
    public = dict(month_minimal={name: sum(name in keys for keys in month_minimal) for name in GROUPS},
                  calendar_minimal=minimal({name: r['calendar']['maximum'] < n
                                            for name, r in results.items()}),
                  extra_shared_minimal=minimal({name: r['shared_loss'] > 0 for name, r in results.items()}))
    return public, month_minimal


def analyze(data):
    require(tuple(data['dates']) == DAYS and len(DAYS) == 22 and '2025-04' not in DAYS
            and data['actual'].shape == data['mean'].shape == (22, 4),
            'Original target panel and retained unscored April')
    dates = tuple(map(month, DAYS))
    rows = tuple(data['branches'])
    lengths = tuple(512 if d == '2026-03' else 64 for d in DAYS)
    require(tuple(a.shape for a in rows) == tuple((n, 4) for n in lengths)
            and all(np.isfinite(a).all() for a in rows), 'All 1,856 signed rows in original order')
    def means(a):
        return [fsum(col)/len(col) for col in a.T]
    centers = np.array([means(a) for a in rows])
    require(np.allclose(centers, data['mean'], atol=1.e-10, rtol=0.),
            'All-address centers reconcile to the signed model means')
    target = data['actual']-centers
    innovations = [x-center for x, center in zip(rows, centers, strict=True)]
    records = {d: dict(center=c.tolist(), target_error=r.tolist(),
                       model_signs=np.sign(x).astype(int).tolist())
               for d, c, r, x in zip(DAYS, centers, target, innovations, strict=True)}
    signs = dict(target={axis: [int((target[:, j] < 0).sum()), int((target[:, j] == 0).sum()),
                                int((target[:, j] > 0).sum())] for j, axis in enumerate(AXES)},
                 branch={axis: [sum(int((z[:, j] < 0).sum()) for z in innovations),
                                sum(int((z[:, j] == 0).sum()) for z in innovations),
                                sum(int((z[:, j] > 0).sum()) for z in innovations)]
                         for j, axis in enumerate(AXES)})
    out = {}
    for mode, band in zip(MODES, (0., BAND), strict=True):
        support, by_date, stats = [], {}, {}
        for a, r in zip(innovations, target, strict=True):
            support.append(matches(a, r, band))
        for name, cols in zip(GROUPS, COORDS, strict=True):
            events = [s[:, cols].all(axis=1) for s in support]
            stats[name], by_date[name] = summarize(events, dates)
        causes, month_minimal = attribution(stats, by_date, len(DAYS))
        for i, d in enumerate(DAYS):
            records[d][mode] = dict(rows={name: h[i] for name, h in by_date.items()},
                                    minimal_mismatch=month_minimal[i],
                                    matches=support[i].astype(int).tolist())
        out[mode] = dict(subsets=stats, attribution=causes)
    coverage = dict(months=len(DAYS), addresses=sum(lengths), calendar_months=dates[-1]-dates[0]+3,
                    ordinary=sum(n == 64 for n in lengths), delayed=sum(n == 512 for n in lengths))
    public = dict(coverage=coverage, signs=signs, modes=out)
    private = dict(input_sha256=data['sha256'], rows=records)
    return public, private


def signature():
    p = read(REG)
    require(p['id'] == 781 and p['parents'] == [656, 684, 733, 774]
            and tuple(p['axes']) == AXES and p['band'] == BAND, 'Registered diagnostic')
    return canonical(fingerprints(FILES))


def unpack(out, n, total):
    require(set(out) == {'histogram', 'total', 'maximum', 'maximizing_paths'}
            and len(out['histogram']) == n+1
            and all(type(k) is str and k.isascii() and k.isdigit() for k in out['histogram']),
            'Exact decimal counts for every attainable hit count')
    hist = list(map(int, out['histogram']))
    require(sum(hist) == total and out == pack(hist), 'Count normalization, maximum and multiplicity')
    return hist


def verify(out):
    require(set(out) == {'id', 'source', 'private_sha', 'coverage', 'signs', 'modes'}
            and out['id'] == 781 and out['source'] == signature()
            and len(bytes.fromhex(out['private_sha'])) == 32, 'Signed report')
    require(out['coverage'] == dict(months=22, addresses=1856, calendar_months=25,
                                    ordinary=21, delayed=1), 'Original calendar including hidden letters')
    for typ, n in (('target', 22), ('branch', 1856)):
        by_axis = out['signs'][typ]
        require(by_axis.keys() == set(AXES)
                and all(len(v) == 3 and all(type(k) is int and k >= 0 for k in v) and sum(v) == n
                        for v in by_axis.values()), 'Signs keep the zero category')
    total = {'independent': LETTERS**45, 'calendar': LETTERS**25}
    require(out['modes'].keys() == set(MODES), 'Strict vs relaxed support')
    decoded = {}
    for mode, block in out['modes'].items():
        require(block.keys() == {'subsets', 'attribution'} and block['subsets'].keys() == GROUPS.keys(),
                'Every subset in both modes')
        stats = block['subsets']
        paths = {}
        for key, r in stats.items():
            require(r.keys() == {'months', 'matching_rows', 'independent', 'calendar', 'shared_loss'}
                    and type(r['months']) is type(r['matching_rows']) is int
                    and 0 <= r['months'] <= min(22, r['matching_rows'])
                    and r['matching_rows'] <= 1856,
                    'Support counts are within the signed sample')
            paths[key] = {law: unpack(r[law], 22, denom) for law, denom in total.items()}
            require(0 <= r['shared_loss'] == r['months']-r['calendar']['maximum']
                    and r['months'] == r['independent']['maximum'],
                    'Calendar support nests inside independent support')
        a = block['attribution']
        require(a.keys() == {'month_minimal', 'calendar_minimal', 'extra_shared_minimal'}
                and a['month_minimal'].keys() == GROUPS.keys()
                and all(type(k) is int and 0 <= k <= 22-stats[name]['months']
                        for name, k in a['month_minimal'].items())
                and a['calendar_minimal'] == minimal({key: r['calendar']['maximum'] < 22
                                                     for key, r in stats.items()})
                and a['extra_shared_minimal'] == minimal({key: r['shared_loss'] > 0
                                                         for key, r in stats.items()}),
                'Inclusion-minimal mismatch labels')
        decoded[mode] = paths
    for key, subset in GROUPS.items():
        for mode in MODES:
            for law in total:
                observed = np.cumsum(decoded[mode][key][law], dtype=object)
                require(all(all(a <= b for a, b in zip(np.cumsum(decoded[mode][k][law], dtype=object),
                                                       observed, strict=True))
                            for k, other in GROUPS.items() if other < subset),
                        'Adding coordinates can only shrink pathwise support')
        for law in total:
            require(all(a <= b for a, b in zip(np.cumsum(decoded['relaxed'][key][law], dtype=object),
                                              np.cumsum(decoded['strict'][key][law], dtype=object),
                                              strict=True)), 'Wider tolerance can only add support')
    return canonical(out)


def save(path, obj):
    if not path.exists():
        write_json(path, obj)
    require(read(path) == obj, f'Immutable output differs: {path.name}')


def run(lab, edition, publish):
    lab = lab.resolve()
    dest = lab/'support781'
    require(lab.is_dir() and not lab.is_relative_to(ROOT) and dest.resolve() == dest,
            'Authorized private work area')
    source = signature()
    public, private = analyze(forecast.load(lab.parents[1], edition))
    body = dict(id=781, source=source, private_sha=canonical(private), **public)
    seal = verify(body)
    for name, obj in (('details', private), ('summary', body)):
        path = dest/f'{name}{edition}.json'
        save(path, obj)
        if edition == 'B':
            require(digest(path) == digest(dest/f'{name}A.json'), 'Independent A and B agree byte for byte')
    if publish or PUBLIC.exists():
        save(PUBLIC, body)
    return seal


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--lab', type=Path)
    cli.add_argument('--edition', choices=('A', 'B'))
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    require(bool(args.lab) == bool(args.edition) and (not args.publish or args.edition == 'B'),
            'Use the paired private arguments, and publish on the matching B run')
    if args.edition:
        print('Reviewed #781', args.edition, run(args.lab, args.edition, args.publish))
    else:
        print('Verified #781', verify(read(PUBLIC)))
