"""#566. Physical accounting for sealed #544 and #558 trees with distinct parents."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import delivery_memory_report as report, delivery_update_stock as stock
from .record import ROOT, check_hashes, digest, fingerprints, read, require

REG = ROOT/'references/lc_evidence_delivery_news_physical_20261226.json'
FILES = list(dict.fromkeys([*report.FILES, *stock.FILES, REG, Path(__file__).resolve()]))
src, storage = report.src, stock.storage
ARMS = ('544', '558')
FIELDS = ('output', 'due', 'ds', 'delivery', 'loss', 'flexible', 'protected', 'physical',
          'due_next', 'opening', 'closing', 'log_output', 'log_physical', 'after_delivery')
check = stock.check


def tree(t, x, v, j):
    """Check the root and four transitions. Keep only the requested transition."""
    stock.layout(x, v, 0)
    m = t.m
    require(j in (1, 2) and np.array_equal(t.prob, np.full(8, 1/8))
            and 0. < m.loss == m.p.inventory_survival <= 1. and m.c0.q > 0.,
            'Original transition, probabilities, survival and output scale')
    previous = t.allocation(x[0], v[0])
    start = x[0][:, 18]+m.e*x[0][:, 19]/m.loss
    check(previous['due']-x[0][:, 19], 'Initial inherited delivery')
    check(previous['physical_delivery']-previous['due']-previous['ds'], 'Initial delivery split')
    check(previous['physical']-m.loss*start-previous['q']+previous['physical_delivery'],
          'Opening balance', storage.RAW)
    cumulative = previous['q']-previous['physical_delivery']-(1.-m.loss)*start
    for k in range(1, 5):
        check(t.move(x[k-1], previous).reshape(x[k].shape)-x[k], 'Own tree transition order')
        current = t.allocation(x[k], v[k])
        flows, corner = stock.account(t, x[k], current, previous)
        opening = np.repeat(previous['physical'], 8)
        inherited = np.repeat(previous['q'], 8)
        check(x[k][:, 4]-inherited, 'Own parent production')
        check(current['physical']-opening-current['q']+x[k][:, 19]+current['ds']
              +(1.-m.loss)*opening, 'Independent branch balance', storage.RAW)
        cumulative = (np.repeat(cumulative, 8)+current['q']-current['due']-current['ds']
                      -(1.-m.loss)*opening)
        check(current['physical']-start-cumulative, 'Cumulative path balance', (k+1)*storage.RAW)
        if k == j:
            flows.update(opening=opening/m.c0.q, closing=current['physical']/m.c0.q,
                         log_output=np.log(current['q']/inherited),
                         after_delivery=flows['output']-flows['delivery'])
            result = dict(values=flows, corner=corner,
                          parent_corner=np.abs(previous['inv']) <= storage.RAW)
        previous = current
    return result


def inspect(t, x, v, X, V, j):
    """Read one pair after authenticating its history displacement at the loader."""
    check(x[0][:, 18:20]-X[0][:, 18:20], 'Shared opening custody and orders')
    old, new = tree(t, x, v, j), tree(t, X, V, j)
    diff = {k:new['values'][k]-old['values'][k] for k in FIELDS}
    check(diff['closing']-diff['opening']-diff['physical'], 'Changed parent and endpoint')
    check(diff['physical']-diff['flexible']-diff['protected'], 'Own-parent accumulation components')
    check(diff['protected']-t.m.e*(diff['due_next']-diff['due'])/t.m.loss,
          'Reservation and release vary together')
    check(diff['output']-diff['due']-diff['ds']-diff['loss']-diff['physical'],
          'Output net of both deliveries and spoilage', 2*storage.RAW/t.m.c0.q+storage.LINK)
    return {'544':old, '558':new}


def target(pairs, scored, d, month, j):
    """Private date means use exactly the original #560 equally probable branches."""
    require(set(pairs) == set(range(8)), 'Eight representatives per target')
    result = {}
    for arm in ARMS:
        items = [pairs[k][arm] for k in range(8)]
        n = 8**(j+1)
        values = {k:np.concatenate([u['values'][k] for u in items]) for k in FIELDS}
        require(all(z.shape == (n,) and np.isfinite(z).all() for z in values.values()),
                'Original finite branch counts')
        means = {k:float(z.mean()) for k, z in values.items()}
        row = scored['arms'][arm]['series'][d]
        require((row['month'], row['child_layer'], row['branches']) == (month, j, n)
                and row['stock_down'] == float((values['log_physical'] < -storage.DEAD).mean()),
                'Same #560 clock, support and downward stock share')
        check(np.asarray(row['mean'][1:3])-[means['log_output'], means['log_physical']],
              'Same #560 log growth of output and physical inventory')
        result[arm] = dict(means=means, **{k:any(z[k].any() for z in items)
                                          for k in ('corner', 'parent_corner')})
    return result


def summary(rows):
    require(set(rows) == set(src.DAYS) and len(rows) == 22, 'All 22 registered target slots')
    n = sum(v is not None for v in rows.values())
    out = dict(expected=22, covered=n, missing=22-n, diagnostics=None)
    if n < 22:
        return out
    stats = {}
    for arm in (*ARMS, 'difference'):
        def value(r, k):
            return r[arm]['means'][k] if arm in ARMS else r['558']['means'][k]-r['544']['means'][k]
        means = [{k:value(r, k) for k in FIELDS} for r in rows.values()]
        require(np.isfinite([list(m.values()) for m in means]).all(), 'Finite target means')
        signs = [{k:storage.direction(z) for k, z in m.items()} for m in means]
        fields = (('physical', 'protected', 'flexible', 'log_physical', 'log_output', 'after_delivery')
                  if arm in ARMS else FIELDS)
        counts = {k:Counter(z[k] for z in signs) for k in fields}
        stats[arm] = dict(direction={k:{label:c[label] for label in stock.LABELS} for k, c in counts.items()})
        if arm in ARMS:
            incidence = [r[arm] for r in rows.values()]
            stats[arm].update(
                parent_corner=sum(r['parent_corner'] for r in incidence),
                target_corner=sum(r['corner'] for r in incidence),
                down_without_corner=sum(s['physical'] == 'down' and not (r['corner'] or r['parent_corner'])
                                        for r, s in zip(incidence, signs, strict=True)),
                log_down_without_corner=sum(s['log_physical'] == 'down' and not (r['corner'] or r['parent_corner'])
                                            for r, s in zip(incidence, signs, strict=True)),
                down_with_flexible_draw=sum(s['physical'] == 'down' and s['flexible'] == 'down' for s in signs),
                down_with_protected_draw=sum(s['physical'] == 'down' and s['protected'] == 'down' for s in signs),
                down_delivery_exceeds_output=sum(s['physical'] == 'down' and s['after_delivery'] == 'down'
                                                 for s in signs))
        else:
            up = [s for s in signs if s['output'] == 'up']
            stats[arm].update(
                output_up=len(up), due_up=sum(s['due'] == 'up' for s in up),
                ds_up=sum(s['ds'] == 'up' for s in up),
                output_up_delivery_up=sum(s['delivery'] == 'up' for s in up),
                delivery_offsets_gain=sum(s['after_delivery'] != 'up' for s in up),
                delivery_offsets_due_up=sum(s['after_delivery'] != 'up' and s['due'] == 'up' for s in up),
                delivery_offsets_ds_up=sum(s['after_delivery'] != 'up' and s['ds'] == 'up' for s in up),
                loss_takes_remainder=sum(s['after_delivery'] == 'up' and s['physical'] != 'up' for s in up),
                net_accumulation_up=sum(s['physical'] == 'up' for s in up),
                protected_absorbs_net_gain=sum(s['physical'] == 'up' and s['protected'] == 'up'
                                               and s['flexible'] != 'up' for s in up),
                higher_end_but_no_accumulation_gain=sum(s['closing'] == 'up' and s['physical'] != 'up'
                                                        for s in up))
    out['diagnostics'] = stats
    report.validate_counts(out)
    return out


def edition_rows(base, ix, mode, edition, note):
    """Read only. Mirror #560's attested loader and cross-check the saved panel."""
    t, source, stamp, news, terms = src.prepare(base, ix, mode, edition)
    root, sealed = report.attest(base, ix, mode, stamp)
    scored = note['scored']
    require(note['local'] == stamp['local'] and (scored['id'], scored['family'], scored['policy'])
            == (559, 558, f'i{ix}_{mode}') and len(sealed) == 176, 'Authenticated #560 case')
    records, missing = {}, {}
    for d in src.DAYS:
        month, layer = report.score.market.opening(d)
        j = layer-1
        pairs = {}
        for k in range(8):
            key, x, v = source(d, k)
            require((key['day'], key['month'], key['layer'], key['sign']) == (d, month, j, 2*k+1)
                    and news[month]['layers'][d] == j-1, 'Same registered transition and initial sign')
            p = src.path(root, ix, mode, k%2)/d/f'pair{k}'
            item = sealed[d, k]
            require(digest(p/'audit.json') == item['receipt'], 'Frozen #558 receipt')
            row, shifted = src.load(t, p, key, False)
            require(row['passed'] == item['passed'] == (shifted is not None), 'Unchanged classification')
            if shifted is None:
                missing.setdefault(d, []).append(k)
                continue
            X, V = shifted
            src.identity(t, x[0][0], X[0][0], terms[d]['response']['nearest']['control'])
            pairs[k] = inspect(t, x, v, X, V, j)
            del x, v, X, V, shifted
        records[d] = None if d in missing else target(pairs, scored, d, month, j)
        if d not in missing:
            control = scored['conditioning_fit']['monthly'][d]['control']
            check(np.asarray(control)-terms[d]['response']['nearest']['control'], 'Same #560 proposal')
    dates = [d for d in src.DAYS if d not in missing]
    coverage = scored['coverage']
    require(coverage['targets'] == 22 and coverage['dates'] == dates and
            {d:r['missing_pairs'] for d, r in coverage['missing'].items()} == missing and
            all(set(scored['arms'][k]['series']) == set(dates) for k in ARMS) and
            note['audit']['attempts'] == 176 and note['audit']['accepted'] == 176-sum(map(len, missing.values())),
            'Original support and every rejected pair')
    return records


def run(base, ix, mode):
    base = Path(base).resolve()
    require(not base.is_relative_to(ROOT) and (ix, mode) in set(src.old.h.r.keys())
            and read(REG)['id'] == 566, 'Registered private study and policy')
    stamp = fingerprints(FILES)
    paths = [base/'历史核验560'/f'i{ix}_{mode}'/v/'audit.json' for v in 'AB']
    pins = [digest(p) for p in paths]
    a, b = map(read, paths)
    check_hashes(a, report.FILES)
    check_hashes(a['scored'], report.score.FILES)
    require(a == b, 'Matching #560 ledgers')
    left, right = (edition_rows(base, ix, mode, v, a) for v in 'AB')
    require(left == right and pins == [digest(p) for p in paths] and stamp == fingerprints(FILES),
            'Stable receipts and identical full edition results')
    return summary(left)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--ix', type=int, choices=(1, 3), required=True)
    parser.add_argument('--mode', choices=('free', 'near'), required=True)
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False, indent=2))
