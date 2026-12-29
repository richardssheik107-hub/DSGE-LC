"""#770. Downstream zero-stock boundary on every dynamic node of signed D trees."""
import argparse
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np

from . import dispatch_buyer_carry as legacy
from .record import ROOT, digest, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_buffer_branch_20261229.json'
PUBLIC = ROOT/'docs/validation'/REG.name
FILES = list(dict.fromkeys([*legacy.FILES, legacy.PUBLIC, REG, Path(__file__).resolve()]))
DAYS = legacy.DAYS
COUNTS = (1, 8, 64, 512)
LAYER = np.repeat(np.arange(len(COUNTS)), COUNTS)
INDEX = np.concatenate([np.arange(n) for n in COUNTS])
EPS = 1.e-8
MODES = ('main', 'free')
CHECKS = ('quote', 'flexible_foc', 'pickup', 'kernel', 'sign_price',
          'sign_consumption', 'sign_kernel', 'sign_gradient', 'control_gradient')


def close(a, b, label, tolerance=1.e-10):
    err = float(np.max(np.abs(a-b)))
    require(err <= tolerance, label)
    return err


def evaluate(now, consumption, next_quote, next_consumption, beta, gamma,
             survival, charge):
    """Per-node cost minus discounted marginal resale-free future savings."""
    require(next_quote.shape == next_consumption.shape and next_quote.ndim == 2
            and now.shape == consumption.shape == next_quote.shape[:1],
            'Successors belong to their own current node')
    require(min(now.min(), consumption.min(), next_quote.min(),
                next_consumption.min(), beta) > 0.
            and 0. < survival <= 1. and charge >= 0.,
            'Positive prices, consumption and admissible storage terms')
    kernel = beta*np.exp(gamma*(np.log(consumption[:, None])-np.log(next_consumption)))
    expected = (kernel*next_quote).mean(axis=1)
    g = np.column_stack((now+charge-survival*expected, now-expected))
    require(np.isfinite(g).all() and np.all(g[:, 1] <= g[:, 0]),
            'Lossless zero charge gives an upper bound on the carry gain')
    return g, kernel


def quote(m, z):
    f, spot, contract = z['ds'], z['spot'], z['picked']
    require(min(f.min(), spot.min(), contract.min()) > 0.,
            'Interior flexible purchase and use with distinct contract pickup')
    now = spot + m.flex_k*np.maximum(f-m.c0.flexible, 0.)
    checks = [
        close(now, z['flex_price'], 'Incumbent nonlinear marginal quote'),
        close(now*f, m.p.alpha_s*z['pb']*z['yb'], 'Incumbent flexible-use FOC'),
        close(z['gate_out'], f+contract, 'Contract pickup excluded from flexible input'),
    ]
    return now, z['consumption'][:, 2], checks


def node_terms(t, z, full, kept, control):
    m, p = t.m, t.m.p
    now, c, checks = quote(m, z)
    wide, wc, wide_checks = quote(m, full)
    narrow, nc, narrow_checks = quote(m, kept)
    checks = np.max([checks, wide_checks, narrow_checks], axis=0).tolist()
    n = len(now)
    p16, c16 = wide.reshape(n, 16), wc.reshape(n, 16)
    p8, c8 = narrow.reshape(n, 8), nc.reshape(n, 8)
    values = (p.beta, p.gamma[2], m.loss, m.charge_store)
    g16, m16 = evaluate(now, c, p16, c16, *values)
    g8, m8 = evaluate(now, c, p8, c8, *values)
    # Independently use the ratio power as implemented in the original FOC.
    original = p.beta*(c16/c[:, None])**(-p.gamma[2])
    checks += [
        close(m16, original, 'Original downstream consumption kernel'),
        close(p16, np.repeat(p8, 2, axis=1), 'Both collateral signs use the same quote'),
        close(c16, np.repeat(c8, 2, axis=1), 'Both collateral signs use the same consumption'),
        close(m16, np.repeat(m8, 2, axis=1), 'Both collateral signs use the same downstream kernel'),
        close(g16, g8, 'Full and retained weighted expectations'),
    ]
    scaled = g16/z['spot'][:, None]
    control_error = 0.
    if control:
        control_error = close(-np.column_stack((g16, scaled)), legacy.value(t, z, full, 16),
                              '#753 parent/target control')
    return g16, scaled, checks+[control_error]


def trees(study, edition):
    for day, k, target, t, (x, v), seal, _, key in legacy.inputs.stream(
            study/'交付与存量_20261226', study/'交付与货权_20261227', edition, 0, 1):
        require(len(x) == len(v) == 5 and tuple(map(len, x)) == (*COUNTS, 4096)
                and tuple(map(len, v)) == (*COUNTS, 4096)
                and key['layer'] == target and k == seal['pair'],
                'Four dynamic layers followed by one continuation layer')
        g, gs, checks = [], [], []
        with legacy.model.installed(t, 'both'):
            m = t.m
            require(np.all(t.prob == 1./8.) and np.all(m.prob == 1./16.)
                    and m.loss == m.p.inventory_survival == .99
                    and m.charge_store == m.p.storage_linear >= 0.
                    and m.flex_k == m.u > 0. and m.pickup_r == .09375,
                    'Original probabilities, storage terms, flex charge and pickup')
            for i in range(len(COUNTS)):
                z = t.allocation(x[i], v[i])
                full, kept = legacy.raw._successors(t, x[i], z, x[i+1], v[i+1])
                pair = node_terms(t, z, full, kept, i in (target-1, target))
                g.append(pair[0])
                gs.append(pair[1])
                checks.append(pair[2])
        yield day, k, target, np.concatenate(g), np.concatenate(gs), checks, seal


def counts(g, gs):
    """Count any negative gradient and the two strict threshold conventions."""
    return np.stack((g < 0., g < -EPS, gs < -EPS), axis=-1)


def statistics(g, gs, mask):
    n = int(np.count_nonzero(mask))
    require(n > 0 and g.shape == gs.shape == (*mask.shape, 2), 'Nonempty group')
    hits = counts(g, gs)
    totals = hits[mask].sum(axis=0)
    trees_hit = (hits & mask[:, :, None, None]).any(axis=1).sum(axis=0)
    modes = {}
    for i, mode in enumerate(MODES):
        modes[mode] = {
            'nodes': totals[i].tolist(), 'trees': trees_hit[i].tolist(),
            'min_gradient': float(g[:, :, i][mask].min()),
            'min_gradient_over_spot': float(gs[:, :, i][mask].min()),
        }
    return dict(n=n, **modes)


def offsets(rows):
    return np.cumsum([0, *map(len, rows)])


def collect(study, edition):
    seen = []
    for row in trees(study, edition):
        seen.append(row)
        if row[1] == 7:
            print(f'#770 {edition} {len(seen)//8}/{len(DAYS)} dated trees', flush=True)
    days, pairs, targets, raw, scaled, checks, seals = zip(*seen, strict=True)
    require(days == tuple(np.repeat(DAYS, 8)) and pairs == tuple(range(8))*len(DAYS)
            and tuple(targets) == tuple(2 if day == '2026-03' else 1 for day in days),
            'Original dated addresses in #753 order')
    g, gs = np.stack(raw), np.stack(scaled)
    target_layer = np.array(targets)
    layer = np.broadcast_to(LAYER, g.shape[:2])
    masks = {f'layer_{i}': layer == i for i in range(len(COUNTS))}
    masks.update(before_target=layer < target_layer[:, None],
                 parent=layer == target_layer[:, None]-1,
                 target=layer == target_layer[:, None],
                 after_target=layer > target_layer[:, None],
                 all_dynamic=np.ones_like(layer, dtype=bool))
    summary = {name: statistics(g, gs, mask) for name, mask in masks.items()}
    check_array = np.array(checks)
    maxima = dict(zip(CHECKS, check_array.max(axis=(0, 1)).tolist(), strict=True))
    gain = -np.concatenate((g, gs), axis=2)
    v753 = {day: [gain[masks[name] & (np.array(days)[:, None] == day)]
                  for name in ('parent', 'target')] for day in DAYS}
    signals = legacy.report(v753)
    check_control(signals)
    grouped = list(zip(*v753.values(), strict=True))
    hit = counts(g, gs)
    by_tree = np.stack([hit[:, LAYER == i].sum(axis=1) for i in range(len(COUNTS))], axis=1)
    private = dict(day=np.array(days), pair=np.array(pairs), target_layer=target_layer,
                   layer=LAYER, index=INDEX, g=g, g_spot=gs, by_tree_layer=by_tree,
                   parent=np.concatenate(grouped[0]), parent_offsets=offsets(grouped[0]),
                   target=np.concatenate(grouped[1]), target_offsets=offsets(grouped[1]),
                   checks=check_array,
                   input_seals=np.array([legacy.buyer.canonical(seal) for seal in seals]))
    return private, summary, maxima, signals


def check_control(current):
    original = read(legacy.PUBLIC)['signals']
    for now, base in zip(current, original, strict=True):
        require(now['n'] == base['n'], 'Original control sample')
        for mode in ('original', 'free'):
            for key in ('positive', 'months', 'focus_positive'):
                require(now[mode][key] == base[mode][key], 'Original control counts')
            for key in ('minimum', 'maximum', 'spot_bp'):
                require(abs(now[mode][key]-base[mode][key]) <= 1.e-10,
                        'Original control extrema and average spot-scaled gain')


def signature():
    registration = read(REG)
    require(registration['id'] == 770 and registration['main']['survival'] == .99
            and registration['upper_gain'] == {'survival': 1., 'charge': 0.}
            and registration['thresholds'] == {'raw': EPS, 'spot_scaled': EPS},
            'Registered zero-stock boundary')
    return legacy.buyer.canonical(fingerprints(FILES))


def verify(body):
    require(set(body) == {'id', 'source', 'private_sha', 'coverage', 'groups',
                          'checks', 'control_753'} and body['id'] == 770
            and body['source'] == signature()
            and len(bytes.fromhex(body['private_sha'])) == 32,
            'Signed frozen-tree gradient audit')
    n = len(DAYS)*8
    dynamic = n*sum(COUNTS)
    require(body['coverage'] == dict(months=22, trees=n, dynamic=dynamic,
                continuation=n*4096, compact_edges=8*dynamic, sign_edges=16*dynamic),
            'Four dynamic levels; terminal allocations supply continuation only')
    expected = {f'layer_{i}': n*c for i, c in enumerate(COUNTS)}
    expected.update(before_target=240, parent=232, target=1856, after_target=100864,
                    all_dynamic=dynamic)
    require(body['groups'].keys() == expected.keys(), 'Complete registered grouping')
    for name, n_expected in expected.items():
        group = body['groups'][name]
        require(set(group) == {'n', *MODES} and group['n'] == n_expected,
                'Original address counts')
        for mode in MODES:
            r = group[mode]
            require(set(r) == {'nodes', 'trees', 'min_gradient', 'min_gradient_over_spot'}
                    and len(r['nodes']) == len(r['trees']) == 3, 'Gradient coverage fields')
            for nodes, trees in zip(r['nodes'], r['trees'], strict=True):
                require(type(nodes) is type(trees) is int
                        and 0 <= trees <= min(n, nodes) and nodes <= n_expected
                        and bool(trees) == bool(nodes), 'Per-mode negative counts')
            for key in ('nodes', 'trees'):
                require(max(r[key][1:]) <= r[key][0]
                        and all(a <= b for a, b in zip(group['main'][key],
                                                      group['free'][key], strict=True)),
                        'Raw and spot-scaled cutoffs and cost nesting')
            g, gs = r['min_gradient'], r['min_gradient_over_spot']
            require(np.isfinite([g, gs]).all() and (bool(r['nodes'][0]),
                    bool(r['nodes'][1]), bool(r['nodes'][2])) == (g < 0., g < -EPS, gs < -EPS),
                    'Extrema and negativity agree')
    for mode in MODES:
        all_nodes = np.array(body['groups']['all_dynamic'][mode]['nodes'])
        for partition in (tuple(f'layer_{i}' for i in range(4)),
                          ('before_target', 'target', 'after_target')):
            total = np.sum([body['groups'][key][mode]['nodes'] for key in partition], axis=0)
            require(np.array_equal(total, all_nodes), 'Disjoint groups partition all nodes')
    require(body['checks'].keys() == set(CHECKS)
            and all(0. <= e <= 1.e-10 for e in body['checks'].values()),
            'Frozen quotes, accounts, consumption kernel, sign expansion and #753 control')
    check_control(body['control_753'])
    return legacy.buyer.canonical(body)


def private_folder(lab):
    folder = lab/'buffer770'
    require(folder.resolve() == lab.resolve()/'buffer770'
            and not folder.resolve().is_relative_to(ROOT), 'Private work area')
    folder.mkdir(exist_ok=True)
    return folder


def save_json(path, body):
    if not path.exists():
        write_json(path, body)
    require(read(path) == body, f'Existing record differs: {path.name}')


def pilot(study, lab, edition):
    folder = private_folder(lab)
    source = signature()
    start = perf_counter()
    rows = []
    for day, k, j, g, _, checks, seal in islice(trees(study, edition), 2):
        now = perf_counter()
        rows.append(dict(day=day, pair=k, target=j, dynamic=len(g),
                         seconds=now-start, max_check=float(np.max(checks)),
                         signature=legacy.buyer.canonical(seal)))
        start = now
        print(f'#770 pilot tree {len(rows)}: {len(g)} nodes in {rows[-1]["seconds"]:.3f}s',
              flush=True)
    require(len(rows) == 2, 'Two-tree pilot')
    path = folder/f'pilot{edition}.json'
    if not path.exists():
        write_json(path, dict(source=source, trees=rows))
    require(read(path)['source'] == source, 'Pilot matches current source')


def run(study, lab, edition, publish):
    folder = private_folder(lab)
    source = signature()
    require(read(folder/'pilotA.json')['source'] == source, 'Same-source two-tree pilot')
    start = perf_counter()
    private, groups, checks, control = collect(study, edition)
    path = folder/f'nodes{edition}.npz'
    if not path.exists():
        with path.open('xb') as f:
            np.savez(f, **private)
    with np.load(path, allow_pickle=False) as saved:
        require(set(saved.files) == set(private)
                and all(np.array_equal(saved[key], value) for key, value in private.items()),
                'Private arrays and signed input addresses reproduce')
    n, dynamic = len(private['day']), private['g'].shape[0]*private['g'].shape[1]
    coverage = dict(months=len(DAYS), trees=n, dynamic=dynamic, continuation=n*4096,
                    compact_edges=8*dynamic, sign_edges=16*dynamic)
    body = dict(id=770, source=source, private_sha=digest(path), coverage=coverage,
                groups=groups, checks=checks, control_753=control)
    result = verify(body)
    save_json(folder/f'summary{edition}.json', body)
    if edition == 'B':
        require(body == read(folder/'summaryA.json')
                and digest(folder/'nodesA.npz') == body['private_sha'],
                'A/B private addresses, gradients and aggregates agree')
    log = folder/f'timing{edition}.json'
    if not log.exists():
        write_json(log, dict(edition=edition, source=source, elapsed_seconds=perf_counter()-start))
    if publish:
        save_json(PUBLIC, body)
    print(result, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study', type=Path)
    cli.add_argument('--lab', type=Path)
    cli.add_argument('--edition', choices=('A', 'B'))
    cli.add_argument('--pilot', action='store_true')
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    require(len({bool(args.study), bool(args.lab), bool(args.edition)}) == 1
            and (not args.pilot or (args.lab and not args.publish))
            and (not args.publish or args.edition == 'B'), 'Private run or portable check')
    if args.pilot:
        pilot(args.study, args.lab, args.edition)
    elif args.lab:
        run(args.study, args.lab, args.edition, args.publish)
    else:
        print('Aggregates checked', verify(read(PUBLIC)))
