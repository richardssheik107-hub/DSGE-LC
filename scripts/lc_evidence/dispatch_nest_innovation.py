"""#953. Bounds on dated repricing from the observed old quotes. Read-only replays."""
from argparse import ArgumentParser
from math import isfinite, log
from pathlib import Path

import numpy as np

from . import dispatch_industry_opening_review as opening, dispatch_nest_horizons as horizons
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

curve = horizons.previous.c
REG = ROOT/'references/lc_evidence_dispatch_nest_innovation_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [
    REG, ROOT/'docs/953_lc_dispatch_nest_innovation.md', Path(__file__).resolve(),
    ROOT/'tests/test_lc_dispatch_nest_innovation.py', horizons.PUBLIC, horizons.REG,
    horizons.previous.PUBLIC, opening.PUBLIC, curve.book.PUBLIC, curve.issue.PUBLIC,
    *(Path(m.__file__) for m in (horizons, horizons.clock, horizons.previous, curve,
                                 curve.book, curve.issue, opening, opening.run)),
]
BAND = .01
GROUPS = dict(full=20, without_jan=16, new875=2, old875=3, new875_quote=2, old875_quote=3)
METHODS = ('spot', 'hybrid', 'common', 'new', 'optimistic')


def plan():
    p = read(REG)
    clock = p['clock']
    require(p['id'] == 953 and p['band'] == BAND and p['groups'] == GROUPS
            and tuple(p['rules']) == METHODS and p['influence_level'] == horizons.STRESS
            and clock['rank'] == 10 and tuple(clock['marks']) == horizons.MARKS
            and clock['window'] == [-1, 0, 1, 2] and clock['hole'] == '2025-04'
            and clock['missing'] == ['2026-05', '2026-06'] and clock['delayed'] == '2026-03',
            'Keep archived information, cases and score definitions')
    return p


def same(a, b):
    require(np.shape(a) == np.shape(b) and np.allclose(a, b, atol=1.e-10, rtol=0.),
            'Mismatch in dates, address pairing, units or prior scores')


def floor_loss(target, moves, width=0.):
    """Distance to a product of intervals. Ignore all joint feasibility restrictions."""
    x, y = np.asarray(moves), np.asarray(target)
    require(x.ndim == 2 and len(x) and x.shape[1] == 2 and y.shape == (2,)
            and np.isfinite(x).all() and np.isfinite(y).all() and width >= 0.,
            'Two finite legs required')
    gap = np.maximum(0., np.maximum(x.min(0)-y, y-x.max(0))-width)
    lower = float(np.mean(gap**2)*1.e4)
    require(lower <= np.mean((y-x)**2, axis=1).min()*1.e4+1.e-8, 'Outer bound on every address')
    return lower


def forecasts(old, spot_gap, model):
    """No realized targets or CPI enter the additive rules."""
    old, model = np.asarray(old), np.asarray(model)
    require(old.shape == (2,) and model.ndim == 2 and len(model) and model.shape[1] == 3
            and np.isfinite(old).all() and np.isfinite(model).all() and isfinite(spot_gap),
            'Both dated prices and all paired addresses')
    residual = (model[:, 1:]-model[:, :1]).mean(0)
    spot = old+spot_gap
    return spot, spot+residual, spot+residual.mean(), residual


def coverage(obs, model_gap):
    lo, hi = model_gap.min(), model_gap.max()
    return dict(hit=bool(abs(obs-model_gap).min() <= BAND), inside=bool(lo <= obs <= hi),
                hull_band=bool(lo-BAND <= obs <= hi+BAND))


def score(row, model, inflation):
    old, u = np.asarray(row['old']), row['spot_gap']
    spot, hybrid, common, delta = forecasts(old, u, model)
    y = np.asarray(row['target'])
    moves = model[:, 1:]
    target = y-old-inflation

    def loss(q):
        return float(np.mean((y-q)**2)*1.e4)

    return dict(spot=loss(spot), hybrid=loss(hybrid), common=loss(common), new=loss(row['new']),
                optimistic=floor_loss(target, moves), widened=floor_loss(target, moves, BAND),
                delta=delta.tolist(), real=coverage(u-inflation, model[:, 0]),
                nominal=coverage(u, model[:, 0]))


def aggregate(rows):
    require(len(rows) >= 2, 'Do not release monthly scores')
    scores = {k:np.array([r[k] for r in rows]) for k in METHODS}
    return dict(
        n=len(rows), rmse={k:float(np.sqrt(s.mean())) for k,s in scores.items()},
        gain={k:float((scores['spot']-s).mean()) for k,s in scores.items()},
        count={k:int((scores['spot']-s > 1.e-10).sum()) for k,s in scores.items()},
        rms_delta=(100*np.sqrt(np.mean(np.array([r['delta'] for r in rows])**2, axis=0))).tolist(),
        support={x:{k:sum(r[x][k] for r in rows) for k in ('hit','inside','hull_band')}
                 for x in ('real','nominal')})


def sensitivity(rows):
    require(len(rows) >= 3, 'Leave-one diagnostics need multiple remaining months')
    excess = np.array([r['optimistic']-r['spot'] for r in rows])
    loo = (excess.sum()-excess)/(len(rows)-1)
    return dict(wide_rmse=float(np.sqrt(np.mean([r['widened'] for r in rows]))),
                leave_one_excess=[float(loo.min()), float(loo.max())])


def original(lab, edition):
    path = lab/'夜间_20261229'/'同码现货'/f'rows{edition}.json'
    require(digest(path) == read(horizons.previous.PUBLIC)['private'], 'Original #873 addresses')
    data = read(path)
    require(tuple(data) == curve.DATES, 'Frozen 22 months')
    moves = curve._model(lab, edition, read(curve.book.PUBLIC), read(curve.issue.PUBLIC))
    with np.load(curve.book.ref.private(lab)/'calendar'/f'{edition}.npz', allow_pickle=False) as f:
        book = f['book']
    result = {}
    for i, d in enumerate(curve.DATES):
        before, after = (slice(1,9), slice(9,73)) if d == '2026-03' else (slice(0,1), slice(1,9))

        def field(key, prior):
            layer = before if prior else after
            x = book[i*8:(i+1)*8, :, layer, curve.book.rows.BOOK.index(key)]
            same(x[:,0], x[:,1])
            return np.repeat(x[:,0].ravel(), 8 if prior else 1)

        p = field('P', False)
        x = np.asarray(data[d]['model'])
        same(np.log(p/field('P', True)), x[:,0])
        same(np.log(field('F', False)/p), x[:,3])
        same(moves[d].reshape(-1,2), x[:,4:6])
        result[d] = np.column_stack((np.log(p/field('F', True)), x[:,4:6]))
    return data, result


def quote_only(lab):
    """Read the common #875 receipt, originally checked on both editions."""
    seen, result = [], {}
    ref = read(opening.PUBLIC)
    opening.verify(ref)
    for d in opening.run.NEW+opening.run.OLD:
        pieces = []
        for k in range(8):
            rec, stamp = opening.run.sealed(lab, d, k, ref['run'])
            seen.append(stamp)
            require(rec['numerical'] and rec['check']['support'], 'Complete quote-only arm')
            values = np.asarray(rec['check']['values'])
            both = []
            for book in rec['check']['books']:
                def change(new, old):
                    return np.log(np.asarray(book['exit'][new])/np.repeat(book['opening'][old], 8))
                same(change('P','P'), values[:,0])
                a = np.column_stack([change('P','F'), change('F','H'), change('H','J')])
                same(a[:,1:], book['repricing'])
                same(a[:,1:], values[:,-2:])
                both.append(a)
            same(*both)
            pieces.append(both[0])
        result[d] = np.concatenate(pieces)
    require(opening.curve.basis.canonical(seen) == ref['seals'], 'All 40 archived checks')
    return result

def clock_row(d, row, levels, core, mark):
    months = [horizons.shift(d, j) for j in (-1,0,1,2)]
    a, _, h1, h2 = months
    codes = ['LC'+s[2:].replace('-','') for s in (h1,h2)]
    require(row['months'] == months and row['days'] == [core[m]['day'] for m in months]
            and all(levels[m]['day'] == core[m]['day'] for m in (a,d))
            and [leg['code'] for leg in levels[a]['legs'][1:3]] == codes
            and [leg['code'] for leg in levels[d]['legs'][:2]] == codes == row['code']
            and levels[a]['legs'][0]['code'] == 'LC'+d[2:].replace('-',''),
            'Two same contracts and a separate expiring leg on session ten')

    def quote(m, j):
        value, why = horizons.clock.select_quote(levels[m], j, mark)
        require(not why, 'No filling of missing prices')
        return log(value)

    same(row['old'], [quote(a,j) for j in (1,2)])
    same(row['new'], [quote(d,j) for j in (0,1)])
    same(row['spot_gap'], log(float(core[d]['spot']))-quote(a,0))
    same(row['target'], [log(float(core[m]['spot'])) for m in (h1,h2)])
    return log(float(core[d]['cpi'])/float(core[a]['cpi']))


def replay(lab, edition, records, expected, revised):
    data, base = original(lab, edition)
    levels = horizons.clock.actual_forward_quotes(lab, edition)['levels']['10']
    core = horizons.clock.clock._market_rows(lab.parent.parent, edition)[0]
    result = {}
    for mark in horizons.MARKS:
        market = records[mark]
        dates = [d for d in curve.DATES if d in market]
        require(set(curve.DATES)-set(dates) == {'2026-05','2026-06'} and '2025-04' not in dates,
                'Two future spot observations required')
        tabs = {'base':{}, 'quote':{}}
        for d in dates:
            row = market[d]
            inflation = clock_row(d, row, levels, core, mark)
            same(np.array(row['new'])-row['old']-inflation, data[d]['actual'][mark][4:6])
            for arm, models in [('base',base), ('quote',revised)]:
                if d not in models:
                    continue
                require(models[d].shape == (512 if d == '2026-03' else 64, 3), 'All addresses')
                z = score(row, models[d], inflation)
                prior = expected[mark][arm][d]
                for key in (*METHODS,'delta'):
                    same(z[key], prior[key])
                require(all(z[k] == prior[k] for k in ('real','nominal')), 'Original coverage')
                tabs[arm][d] = z
        groups = dict(full=dates, without_jan=[d for d in dates if horizons.STRESS not in market[d]['months']],
                      new875=opening.run.NEW, old875=opening.run.OLD)
        summary = {k:aggregate([tabs['base'][d] for d in ds]) for k,ds in groups.items()}
        for k in ('new875','old875'):
            summary[k+'_quote'] = aggregate([tabs['quote'][d] for d in groups[k]])
        result[mark] = dict(groups=summary, sensitivity=sensitivity(list(tabs['base'].values())))
    return result


def proof():
    return dict(market=read(horizons.REG)['prior']['replay_sha256'],
                addresses=read(horizons.previous.PUBLIC)['private'], quote=read(opening.PUBLIC)['seals'],
                calendar=read(curve.book.PUBLIC)['private'], third=read(curve.issue.PUBLIC)['private'],
                exploratory=plan()['prior']['replay_sha256'])


def build(lab):
    lab = lab.resolve()
    src = lab/'结构续验_20261230'/'嵌套'
    study = src/'新息对照'
    earlier = src/'期限'/'复算.json'
    p = plan()['prior']
    require(not lab.is_relative_to(ROOT) and digest(earlier) == proof()['market']
            and digest(study/'登记.md') == p['plan_sha256'] and digest(study/'复算.json') == p['replay_sha256'],
            'Original private evidence only')
    records = read(earlier)['records']
    expected = read(study/'复算.json')
    revised = quote_only(lab)
    a, b = [replay(lab, ed, records, expected, revised) for ed in 'AB']
    require(a == b, 'Both input editions agree')
    result = dict(id=953, editions=2, sha256_lf=fingerprints(FILES), proof=proof(), aggregate=a)
    return dict(result, hash=horizons.canonical(result))


def verify_group(g, n):
    require(set(g) == {'n','rmse','gain','count','rms_delta','support'} and g['n'] == n
            and all(set(g[k]) == set(METHODS) for k in ('rmse','gain','count'))
            and len(g['rms_delta']) == 2 and set(g['support']) == {'real','nominal'}
            and all(isfinite(x) and x >= 0. for x in (*g['rmse'].values(), *g['rms_delta'])),
            'Aggregate-only finite scores')
    for k in METHODS:
        require(type(g['count'][k]) is int and 0 <= g['count'][k] <= n, 'Win count')
        same(g['gain'][k], g['rmse']['spot']**2-g['rmse'][k]**2)
    for x in g['support'].values():
        require(set(x) == {'hit','inside','hull_band'} and all(type(i) is int for i in x.values())
                and 0 <= min(x.values()) <= max(x.values()) == x['hull_band'] <= n,
                'Discrete and interval coverage are bounded by expanded support')


def verify(result):
    previous = read(horizons.PUBLIC)
    horizons.verify(previous)
    require(set(result) == {'id','editions','sha256_lf','proof','aggregate','hash'}
            and result['id'] == 953 and result['editions'] == 2 and result['proof'] == proof()
            and result['sha256_lf'] == fingerprints(FILES)
            and result['hash'] == horizons.canonical({k:v for k,v in result.items() if k != 'hash'})
            and set(result['aggregate']) == set(horizons.MARKS), 'Sealed five-piece release')
    gaps = {}
    for mark, item in result['aggregate'].items():
        require(set(item) == {'groups','sensitivity'} and set(item['groups']) == set(GROUPS),
                'Registered windows only')
        groups = item['groups']
        for name, n in GROUPS.items():
            verify_group(groups[name], n)
        for name in ('new875','old875'):
            for k in ('spot','new'):
                same(groups[name]['rmse'][k], groups[name+'_quote']['rmse'][k])
        for name, key in [('full','full'), ('without_jan','stress_removed_level')]:
            old = previous['aggregate'][mark][key]['methods']
            same(groups[name]['rmse']['spot'], old['same_spot_gap']['pair_rmse_log_pp'])
            same(groups[name]['rmse']['new'], old['full']['pair_rmse_log_pp'])
        sensitivity_row = item['sensitivity']
        gaps[mark] = -groups['full']['gain']['optimistic']
        lo, hi = sensitivity_row['leave_one_excess']
        require(set(sensitivity_row) == {'wide_rmse','leave_one_excess'}
                and 0 <= sensitivity_row['wide_rmse'] <= groups['full']['rmse']['optimistic']
                and isfinite(lo) and isfinite(hi) and lo <= gaps[mark] <= hi,
                'Wider bound cannot raise loss and average deletion excess must lie in range')
    return dict(id=953, paired_months=20, lower_loss_excess=gaps)


def main():
    parser = ArgumentParser()
    parser.add_argument('--lab', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish, 'Replay both editions before release')
    result = build(args.lab) if args.lab else read(PUBLIC)
    summary = verify(result)
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC, result)
    require(result == read(PUBLIC), 'Match original receipt')
    print(summary)


if __name__ == '__main__':
    main()
