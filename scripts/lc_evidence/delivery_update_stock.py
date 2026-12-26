"""#555. Same-parent stock and delivery accounts for accepted #544 and #550 paths."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import delivery_history_stock as stock
from .record import ROOT, read, require

REG = ROOT/'references/lc_evidence_delivery_update_stock_20261226.json'
FILES = list(dict.fromkeys([*stock.FILES, Path(stock.__file__).resolve(),
                           Path(__file__).with_name('delivery_components.py'),
                           ROOT/'references/lc_evidence_delivery_informed_20261226.json',
                           ROOT/'references/lc_evidence_delivery_update_20261226.json',
                           REG, Path(__file__).resolve()]))
storage = stock.storage
DATES = stock.DATES
FIELDS = (*stock.STOCKS, 'log_physical', 'output', 'delivery', 'due', 'ds', 'due_next', 'loss')
CORNERS = ('old', 'new', 'entered', 'left')
LABELS = ('down', 'flat', 'up')


def layout(x, v, first):
    require(len(x) == len(v) == 5-first and all(
        a.shape == (8**k, width) and a.dtype.kind in 'fiu' and np.isfinite(a).all()
        for k, (b, c) in enumerate(zip(x, v, strict=True), first)
        for a, width in ((b, 27), (c, 32))), 'Complete real four-step tree or target forest')


def check(delta, label, tolerance=storage.LINK):
    require(storage.peak(delta) <= tolerance, label)


def account(t, state, z, parent):
    """One vector per target branch. No logs in the flow balance."""
    m = t.m
    old = {k: np.repeat(a, 8) for k, a in stock.balances(parent).items()}
    current = stock.balances(z)
    q, due, ds, delivered, nxt = (z[k] for k in ('q', 'due', 'ds', 'physical_delivery', 'due_next'))
    require(all(a.shape == (len(state),) and np.isfinite(a).all() and a.min() > 0.
                for a in (q, due, ds, delivered, nxt)), 'Positive production, due and delivered quantities')
    check(state[:, 18]-old['flexible'], 'Inherited free stock')
    check(due-state[:, 19], 'Current committed delivery')
    check(due-np.repeat(parent['due_next'], 8), 'Parent commitment passed to the same child')
    check(old['protected']-m.e*due/m.loss, 'Inherited protected inventory')
    check(nxt-((1.-m.late)*z['c']+m.late*state[:, 5]), 'Next delivery commitment')
    check(current['protected']-m.e*nxt/m.loss, 'Forward reservation')
    check(current['client']-m.tau*current['protected'], 'Client share of protected inventory')
    check(delivered-due-ds, 'Due and flexible deliveries')
    loss = (1.-m.loss)*old['physical']
    levels = {k: current[k]-old[k] for k in stock.STOCKS}
    check(levels['physical']-levels['flexible']-levels['protected'], 'Physical inventory components')
    check(levels['physical']-q+delivered+loss, 'Net production, delivery and spoilage', storage.RAW)
    # The surviving prior reservation pays e*due. New reservations are stored gross.
    reserve = m.e*nxt/m.loss
    check(levels['protected']-reserve+m.e*due+(1.-m.loss)*old['protected'],
          'Commitment release, new reservation and protected-stock loss')
    check(levels['flexible']-q+ds+(1.-m.e)*due+reserve+(1.-m.loss)*old['flexible'],
          'Flexible sales, fresh commitment output, reservation and free-stock loss', storage.RAW)
    levels.update(output=q, delivery=delivered, due=due, ds=ds, due_next=nxt, loss=loss)
    values = {k: a/m.c0.q for k, a in levels.items()}
    values['log_physical'] = np.log(current['physical']/old['physical'])
    return values, np.abs(current['flexible']) <= storage.RAW


def inspect(t, x, v, X, V, j, ratio):
    """One private receipt. Caller verifies both policies and the announced gross ratio."""
    m = t.m
    require(read(REG)['id'] == 555 and j in (1, 2) and (t.ns, t.nu) == (27, 32)
            and t.ix in (1, 3) and t.mode in ('free', 'near')
            and np.array_equal(t.prob, np.full(8, 1/8)) and np.isfinite(ratio) and ratio > 0.
            and 0. < m.loss == m.p.inventory_survival <= 1. and np.isfinite(m.c0.q) and m.c0.q > 0.,
            'Original rule, equal branch weights, survival and positive announced ratio')
    layout(x, v, 0)
    layout(X, V, j)
    shocks = np.asarray(m.eps)[1::2]*m.p.shock_scales
    indices = np.flatnonzero(np.max(np.abs(shocks-x[0][0, :4]), axis=1) <= storage.LINK)
    require(len(indices) == 1, 'One high-collateral representative')
    parent = t.allocation(x[j-1], v[j-1])
    check(t.move(x[j-1], parent).reshape(x[j].shape)-x[j], 'Original parent transition')
    check(x[j][:, 4]-np.repeat(parent['q'], 8), 'Inherited output')
    check(x[j][:, 17]-np.repeat(parent['planned'], 8), 'Original inherited plan')
    require(min(x[j][:, 4].min(), x[j][:, 17].min(), X[0][:, 17].min()) > 0.,
            'Positive inherited output and plans')
    revised = x[j].copy()
    revised[:, 17] = revised[:, 4]*ratio
    check(X[0]-revised, 'Only the announced plan may be replaced')
    before, after = t.allocation(x[j], v[j]), t.allocation(X[0], V[0])
    for state, decision, successor in ((x[j], before, x[j+1]), (X[0], after, X[1])):
        check(t.move(state, decision).reshape(successor.shape)-successor, 'Target successor order')
    old, a = account(t, x[j], before, parent)
    new, b = account(t, X[0], after, parent)
    change = {k: new[k]-old[k] for k in FIELDS}
    check(change['due'], 'Inherited delivery unchanged')
    check(change['loss'], 'Identical exposure to spoilage')
    check(change['delivery']-change['ds'], 'Only flexible delivery changes')
    check(change['protected']-m.e*change['due_next']/m.loss, 'Incremental reservation')
    check(change['output']-change['ds']-change['flexible']-change['protected'],
          'Incremental output disposition', 2*storage.RAW/m.c0.q + storage.LINK)
    return dict(id=555, ix=t.ix, mode=t.mode, representative=int(indices[0]), layer=j,
                branches=len(a), ratio=float(ratio),
                corners=dict(old=int(a.sum()), new=int(b.sum()), entered=int((~a & b).sum()),
                             left=int((a & ~b).sum())),
                means={name: {k: float(values[k].mean()) for k in FIELDS}
                       for name, values in (('old', old), ('new', new), ('change', change))})


def target(rows, layer):
    n = 8**layer
    require(len(rows) == 8 and {r['representative'] for r in rows} == set(range(8))
            and len({r['ratio'] for r in rows}) == 1, 'Eight distinct representatives and one plan')
    for r in rows:
        c = r['corners']
        require(r['id'] == 555 and r['layer'] == layer and r['branches'] == n
                and np.isfinite(r['ratio']) and r['ratio'] > 0.
                and all(type(c[k]) is int and 0 <= c[k] <= n for k in CORNERS)
                and c['old']-c['left'] == c['new']-c['entered'] >= 0
                and c['old']+c['entered'] <= n, 'Consistent dated branches and corner counts')
        m = r['means']
        check(np.array([m['new'][k]-m['old'][k]-m['change'][k] for k in FIELDS]),
              'Private changes must reconcile')
        check(np.array([m['change'][k] for k in ('loss', 'due')]), 'Frozen parent flows')
    means = {key: {k: storage.direction(np.mean([r['means'][key][k] for r in rows]))
                   for k in FIELDS} for key in ('old', 'new', 'change')}
    corners = {k: any(r['corners'][k] for r in rows) for k in CORNERS}
    return dict(**means, corners=corners)


def summary(records):
    """Only aggregate target counts. No surviving-subset statistics or branch weights by outcome."""
    require(set(records) == set(DATES) and len(DATES) == 22, 'Explicit complete target calendar')
    rules = {(r['ix'], r['mode']) for rows in records.values() if rows is not None for r in rows}
    require(len(rules) <= 1, 'No pooling across policies')
    rows = [target(records[d], 2 if d == storage.DELAYED else 1) for d in DATES if records[d] is not None]
    out = dict(expected=22, covered=len(rows), missing=22-len(rows), diagnostics=None)
    if len(rows) < 22:
        return out
    def histogram(arm, key):
        counts = Counter(r[arm][key] for r in rows)
        return {k: counts[k] for k in LABELS}
    directions = {arm: {k: histogram(arm, k) for k in FIELDS} for arm in ('old', 'new', 'change')}
    flips = {k: {f'{a}_to_{b}': sum(r['old'][k] == a and r['new'][k] == b for r in rows)
                 for a, b in (('down', 'up'), ('up', 'down'))}
             for k in ('physical', 'log_physical', 'flexible', 'protected')}
    corners = {k: sum(r['corners'][k] for r in rows) for k in CORNERS}
    higher = [r['change'] for r in rows if r['change']['output'] == 'up']
    out['diagnostics'] = dict(**directions, flips=flips, corners=corners,
        output_up=len(higher), output_up_delivery_up=sum(r['delivery'] == 'up' for r in higher),
        fully_offset=sum(r['delivery'] == 'up' and r['physical'] != 'up' for r in higher),
        partly_offset=sum(r['delivery'] == 'up' and r['physical'] == 'up' for r in higher))
    return out
