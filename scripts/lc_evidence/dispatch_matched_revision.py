"""#1010. Conditional physical revisions and a repeated-contract restriction on #1003."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_common_gate as prior
from .record import digest, fingerprints, read, require, write_json

RUN = prior.RUN
MATCHED = prior.matched
ROOT = Path(__file__).resolve().parents[2]
REG = ROOT/'references/lc_evidence_dispatch_matched_revision_20261231.json'
PUBLIC = ROOT/'docs/validation'/REG.name
LOCAL = [REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_matched_revision.py']
UPSTREAM = [*prior.FILES, prior.PUBLIC]
FILES = list(dict.fromkeys([*UPSTREAM, *LOCAL]))
ARMS = prior.ARMS
MARKS = ('close', 'settle')
DAYS = ('2026-02', '2026-03')
T, EPS, BAND = 1.e-8, 1.e-10, .01
GROUPS = ('all', 'price_directions', 'six_directions')
MODEL = ('abs_revision', 'abs_carry', 'abs_continuation', 'peak_adjustment')
COUNTS = ('april', 'raise_net', 'lower_net', 'both_steps')
SHIFTS = ('temporary', 'without_terminal')


def signature():
    s = read(REG)
    require((s['id'], s['prior'], s['pilot'], s['root'], s['pair'], s['depth'], s['addresses'],
             tuple(s['arms']), tuple(s['marks']), s['band'], s['identity'], s['numerical']) ==
            (1010, 1003, 1002, RUN.D, 0, 2, 64, ARMS, MARKS, BAND, EPS, T)
            and s['codes'] == [['LC2603', 'LC2604'], ['LC2604', 'LC2605']]
            and s['disclosure'] == 'counts_and_model_4dp'
            and s['dates'] == ['2026-01-16', '2026-02-13', '2026-03-13'], 'Fixed historical clock')
    sources = fingerprints(UPSTREAM)
    sources.update({p.relative_to(ROOT).as_posix(): digest(p, True) for p in LOCAL})
    return RUN.canonical(sources)


def same(x, y):
    x, y = np.asarray(x), np.asarray(y)
    require(x.shape == y.shape and np.all(np.isfinite(x)) and np.max(np.abs(x-y)) <= EPS,
            'Same ordered paths, units and finite values')


def forecasts(spot, sdf):
    """Normalize each one-step kernel locally. Recheck by complete path products."""
    require(len(spot) == len(sdf)+1 and len(sdf) > 0, 'Dated tree')
    n = sdf[0].shape[1]
    require(n > 1, 'Branching forecasts')
    weights = []
    for j, p in enumerate(spot):
        require(p.shape == (n**j,) and np.all(np.isfinite(p)) and np.min(p) > 0., 'Spot levels')
        if j < len(sdf):
            w = sdf[j]
            require(w.shape == (n**j, n) and np.all(np.isfinite(w)) and np.min(w) > 0., 'Pricing kernels')
            weights.append(w/w.mean(1, keepdims=True))
    expectation, quote = {}, {}
    for expiry in range(1, len(spot)):
        terminal = spot[expiry]
        mark = terminal
        mass = np.ones_like(terminal)
        for j in reversed(range(expiry)):
            mark = (weights[j]*mark.reshape(-1, n)).mean(1)
            mass *= weights[j].ravel().repeat(n**(expiry-j-1))
            same(mass.reshape(n**j, -1).mean(1), np.ones(n**j))
            same((mass*terminal).reshape(n**j, -1).mean(1), mark)
            expectation[j, expiry] = terminal.reshape(n**j, -1).mean(1)
            quote[j, expiry] = mark
    return expectation, quote, weights


def components(prior_mean, current_mean, entry, exit_quote, kernel):
    """Physical arithmetic means, one-period exit valuation and continuation."""
    n, branches = kernel.shape
    require(prior_mean.shape == entry.shape == (n,) and
            current_mean.shape == exit_quote.shape == (n*branches,) and
            min(a.min() for a in (prior_mean, current_mean, entry, exit_quote, kernel)) > 0.,
            'One mark per date and node')
    same(current_mean.reshape(kernel.shape).mean(1), prior_mean)
    same((exit_quote.reshape(kernel.shape)*kernel).mean(1), entry)
    start = entry.repeat(branches)
    before = prior_mean.repeat(branches)
    ordinary_exit = exit_quote.reshape(kernel.shape).mean(1).repeat(branches)
    revision = np.log(current_mean/before)
    carry = np.log(ordinary_exit/start)
    continuation = np.log(exit_quote/current_mean)-np.log(ordinary_exit/before)
    move = np.log(exit_quote/start)
    same(revision+carry+continuation, move)
    same(carry+continuation, np.log(exit_quote/current_mean)-np.log(start/before))
    return np.column_stack((move, revision, carry, continuation))


def eligibility(block, j, quotes, spot):
    books = block['books']
    require(block['financial'] and len(books) == 2 and
            {b['collateral_sign'] for b in books} == {-1, 1}, 'Two collateral signs')
    for b in books:
        require(b['passed'] and b['j'] == j and len(b['supported']) == 8**j and all(b['supported'])
                and set(b['layers']) == {'opening_two', 'exit_two', 'opening_three'}, 'No omitted books')
        for stage in b['layers'].values():
            require(stage['passed'] and all(stage['eligible_F']) and all(stage['supported']) and
                    stage['min_collateral'] > 0 and max(stage['max_error'].values()) <= T and
                    np.max(np.abs(stage['gain'])) <= T, 'Gross holdings and collateral')
        for name, node, keys in (('opening', j-1, 'FHJ'), ('exit', j, 'FH')):
            same(b[name]['P'], spot[node])
            for k, key in enumerate(keys, 1):
                same(b[name][key], quotes[node, node+k])
        same(b['repricing'], np.array(block['rows'])[:, 4:])


def history(z, p, table):
    sdf = [p.beta*(old['consumption'][:, 3, None]/new['consumption'][:, 3].reshape(-1, 8))**p.gamma[3]
           for old, new in zip(z[:-1], z[1:], strict=True)]
    spot = [v['spot'] for v in z]
    a, b, w = forecasts(spot, sdf)
    for i in range(4):
        same(b[i, i+1], z[i]['forward'])
    ordered, physical = [], []
    for j in (1, 2):
        block = table[str(j)]
        eligibility(block, j, b, spot)
        rows = np.array(block['rows'])
        for col, name in enumerate(('spot', 'q', 'plant_stock')):
            same(rows[:, col], np.log(z[j][name]/z[j-1][name].repeat(8)))
        same(rows[:, 3], np.log(z[j]['forward']/spot[j]))
        physical.append(rows[:, :3].repeat(8**(2-j), axis=0))
        for k in (1, 2):
            u = j+k
            legs = components(a[j-1, u], a[j, u], b[j-1, u], b[j, u], w[j-1])
            same(legs[:, 0], rows[:, 3+k])
            ordered.append(legs.repeat(8**(2-j), axis=0))
    parts = np.stack(ordered, axis=1)
    for i, values in enumerate((b, a)):
        same(parts[:, 1, i]+parts[:, 2, i], np.log(values[2, 3]/values[0, 3][0]))
    return parts, np.column_stack(physical)


def temporary(errors):
    """Uniform February log-price displacement, January and March fixed."""
    require(errors.ndim == 2 and errors.shape[1] in (3, 4) and np.isfinite(errors).all(),
            'Three legs or four including the terminal component')
    signs = np.array([1., 1., -1., -1.])[:errors.shape[1]]
    oriented = errors*signs
    lo, hi = oriented.max(1)-BAND, oriented.min(1)+BAND
    ok = lo <= hi
    best = ((lo+hi)/2)[:, None]*signs
    same(np.abs(errors-best).max(1), (oriented.max(1)-oriented.min(1))/2)
    return dict(hits=int(ok.sum()), positive=int((ok & (lo > 0)).sum()),
                negative=int((ok & (hi < 0)).sum()))


def restriction(errors):
    require(errors.ndim == 2 and errors.shape[1] == 4 and len(errors) > 0
            and np.isfinite(errors).all(), 'Complete archive mark differences')
    net = errors[:, 1]+errors[:, 2]
    # The February quote is shared, even if other maturities move freely.
    ok = np.abs(net) <= 2.*BAND
    return dict(april=int(ok.sum()), raise_net=int((net > 2.*BAND).sum()),
                lower_net=int((net < -2.*BAND).sum()), up=float(max(0., net.min()-2.*BAND)),
                down=float(max(0., -net.max()-2.*BAND)),
                both_steps=int((np.abs(errors).max(1) <= BAND).sum()),
                min_change=float(max(0., np.abs(errors).max(1).min()-BAND)),
                temporary=temporary(errors), without_terminal=temporary(errors[:, :3]))


def summarize(parts, physical, targets):
    require(parts.shape == (64, 4, 4) and physical.shape == (64, 6) and
            np.isfinite(physical).all() and np.isfinite(parts).all(), 'All rooted histories')
    same(parts[:, :, 0], parts[:, :, 1:].sum(2))
    same(physical[:, :3], physical[::8, :3].repeat(8, axis=0))
    same(parts[:, :2], parts[::8, :2].repeat(8, axis=0))
    signs = np.array([-1., -1., -1., 1., 1., 1.])
    for key in MARKS:
        same(np.sign(targets[key][:, :3].ravel()), signs)
    match = np.sign(physical) == signs
    out = {}
    for group, pick in zip(GROUPS, (np.ones(64, bool), match[:, [0, 3]].all(1), match.all(1)), strict=True):
        row = out[group] = dict(count=int(pick.sum()))
        if not pick.any():
            continue
        move, news, carry, remaining = np.moveaxis(parts[pick], 2, 0)
        row.update(abs_revision=float(np.abs(news).mean()), abs_carry=float(np.abs(carry).mean()),
                   abs_continuation=float(np.abs(remaining).mean()),
                   peak_adjustment=float(np.max(np.abs(carry+remaining))))
        for key in MARKS:
            truth = targets[key][:, 4:6].ravel()
            err = truth-move
            same(err, truth-news-carry-remaining)
            row[key] = restriction(err)
    return out


def examine(lab, edition):
    cert = read(MATCHED.PUBLIC)
    MATCHED.verify(cert)
    old_dir = RUN.frozen.folder(lab, RUN.D)
    new_dir = RUN.folder(lab)
    ref = read(MATCHED.pilot.PUBLIC)
    require(RUN.canonical([digest(RUN.frozen.folder(lab, d)/'verify.json') for d in RUN.frozen.DAYS])
            == ref['private'] and digest(new_dir/'verify.json') == cert['private'], 'Policy signatures')
    old, new = (read(anchor/'verify.json') for anchor in (old_dir, new_dir))
    MATCHED.pilot.check_signs(old, RUN.D)
    MATCHED.verify_match(new)
    t, x, v, key, info = RUN.frozen.inputs(lab, RUN.D, edition)
    _, X, V, key2, stamp = RUN.inputs(lab, edition)
    require(stamp == new['input'] and old['input'] == info and np.array_equal(x[0], X[0]) and
            key2['layer'] == key['layer'] == 2 and old['numerical'] and old['financial'], 'Common root')
    _, joint = RUN.step.load(new_dir, stamp)
    _, ded = RUN.step.load(old_dir, info)
    require(joint[1] == cert['policy'] and ded[1] == old['policy'] and
            stamp['original'] == cert['old'], 'Signed states and controls')
    _, obs, seal = MATCHED.pilot.quotes.archive(lab, edition)
    targets = {k: np.array([obs[d][k][0] for d in DAYS]) for k in MARKS}
    data, private = {}, {}
    with RUN.step.pre.base.model.installed(t, 'both'), np.errstate(all='raise', under='ignore'):
        same(t.prob, np.full(8, .125))
        mixed = RUN.model.Common(t)
        frames = ((t, (x, v), old), (RUN.frozen.model.Dual(t), RUN.step.read_policy(*ded), old),
                  (mixed.pool, (X, V), new), (mixed, RUN.step.read_policy(*joint), new))
        for arm, (tree, (states, controls), evidence) in zip(ARMS, frames, strict=True):
            same(states[0][:, :27], x[0])
            for i in range(1, 5):
                same(states[i][:, :4], x[i][:, :4])
            z = [tree.allocation(states[i], controls[i]) for i in range(5)]
            parts, physical = history(z, t.m.p, evidence[arm])
            data[arm] = summarize(parts, physical, targets)
            private[arm] = [parts.tolist(), physical.tolist()]
    return data, seal, (private, {k: v.tolist() for k, v in targets.items()})



def publication(data):
    """Allow only integer counts for observed comparisons. Never export private thresholds."""
    result = {}
    for name in ARMS:
        groups = result[name] = {}
        for key in GROUPS:
            src = data[name][key]
            row = groups[key] = dict(count=src['count'])
            if key == 'all':
                row.update({f: round(float(src[f]), 4) for f in MODEL})
            if not row['count']:
                continue
            for mark in MARKS:
                x = src[mark]
                require(min(x['up'], x['down']) == 0. and
                        max(x['up'], x['down']) <= 2.*x['min_change']+EPS and
                        0. <= x['min_change'] < np.inf and
                        (x['both_steps'] > 0) == (x['min_change'] == 0.) and
                        (x['up'] > 0.) == (x['raise_net'] == row['count']) and
                        (x['down'] > 0.) == (x['lower_net'] == row['count']),
                        'Full precision bounds checked before aggregation')
                row[mark] = {field: x[field] for field in COUNTS}
                for variant in SHIFTS:
                    row[mark][variant] = {f: x[variant][f] for f in ('hits', 'positive', 'negative')}
    return result


def frozen(lab):
    data, a, first = examine(lab, 'A')
    other, b, second = examine(lab, 'B')
    require(first == second and data == other and
            RUN.canonical([a, b]) == read(MATCHED.pilot.PUBLIC)['observations'],
            'Private equality at full precision, before any rounding or grouping')
    public = publication(data)
    return dict(id=1010, code=signature(), arms=public, summary=RUN.canonical(public))


def count(x, limit):
    return type(x) is int and 0 <= x <= limit


def verify(result):
    prior.verify(read(prior.PUBLIC))
    arms = result['arms']
    require(set(result) == {'id', 'code', 'arms', 'summary'} and result['id'] == 1010 and
            result['code'] == signature() and tuple(arms) == ARMS and
            result['summary'] == RUN.canonical(arms), 'Locked public aggregates only')
    for arm in arms.values():
        require(tuple(arm) == GROUPS and arm['all']['count'] == 64 and
                0 <= arm['six_directions']['count'] <= arm['price_directions']['count'] <= 64,
                'Nested historical directions')
        for name, group in arm.items():
            n = group['count']
            fields = {'count'}
            if name == 'all':
                fields.update(MODEL)
            if n:
                fields.update(MARKS)
            require(count(n, 64) and set(group) == fields, 'Only unconditional model summaries')
            if name == 'all':
                require(all(0. <= group[k] < np.inf and round(group[k], 4) == group[k] for k in MODEL),
                        'Model-only magnitudes rounded to four log decimals')
            if not n:
                continue
            for key in MARKS:
                x = group[key]
                require(set(x) == set(COUNTS+SHIFTS) and all(count(x[k], n) for k in COUNTS) and
                        x['april']+x['raise_net']+x['lower_net'] == n, 'Public direction counts only')
                for variant in SHIFTS:
                    app = x[variant]
                    require(set(app) == {'hits', 'positive', 'negative'} and
                            all(count(v, n) for v in app.values()) and
                            app['positive']+app['negative'] <= app['hits'], 'Signed displacements')
                require(x['both_steps'] <= x['temporary']['hits'] <= x['without_terminal']['hits']
                        <= x['april'], 'Shared February quote and nested restrictions')
    return True


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab', type=lambda t: Path(t).resolve())
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    out = frozen(args.lab) if args.lab else read(PUBLIC)
    verify(out)
    if args.publish:
        require(args.lab and not PUBLIC.exists(), 'Only a fresh paired aggregate')
        write_json(PUBLIC, out)
    require(read(PUBLIC) == out, 'Frozen aggregates')
    print(out['id'], out['summary'])
