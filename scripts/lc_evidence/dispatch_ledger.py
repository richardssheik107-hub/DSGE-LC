"""Private #571 stock-flow ledger. Read signed trees only, never refit the policy.

All branch flows are in units of their own prior output. The steel survey
identifies output and the inventory balance, not custody, deliveries or loss.
The ratio of mean net changes is a signed accounting share, not an elasticity.
"""
import argparse
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for env in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[env] = '1'

import numpy as np

from . import delivery_lag_title as title
from .record import ROOT, check_hashes, digest, fingerprints, read, require, write_json

lag = title.lag
EPS = title.EPS
OUT = ROOT/'local/dispatch_20261227/ledger'
FILES = list(dict.fromkeys([*title.FILES, title.PUBLIC, Path(__file__).resolve()]))
GROUPS = ('all', 'observed_up', 'unresolved')


def close(x, y, message, limit=EPS):
    d = np.asarray(x)-np.asarray(y)
    require(np.isfinite(d).all() and np.max(abs(d)) <= limit, message)


def reconcile(x):
    """Check each normalized flow before averaging, including both loss accounts."""
    close(x['release']+x['fresh'], x['due'], 'Fulfilment from reserved and new output')
    close(x['release']+x['reserve_loss'], x['reserve0'], 'Opening reservation disposition')
    close(x['reserve_change'], x['new_reserve']-x['release']-x['reserve_loss'],
          'Reserve roll-forward')
    close(x['free_change'], x['output']-x['spot_delivery']-x['fresh']-x['new_reserve']-x['free_loss'],
          'Free inventory roll-forward')
    close(x['loss'], x['free_loss']+x['reserve_loss'], 'Two sources of spoilage')
    close(x['delivery'], x['due']+x['spot_delivery'], 'Delivery split')
    close(x['change'], x['free_change']+x['reserve_change'], 'Custody adds to physical inventory')
    close(x['change'], x['closing']-x['opening'], 'Physical endpoints')
    close(x['change'], x['output']-x['delivery']-x['loss'], 'Gross flow accounting')
    close(x['exit'], x['delivery']+x['loss'], 'Net exit including spoilage')


def balance(parent, child, state, survival, advance, tau):
    """Calculate gross reserve release and replenishment on the same signed lineage."""
    require(0. < survival <= 1. and 0. <= advance <= 1. and 0. <= tau <= 1.,
            'Admissible survival, advance and ownership shares')
    def old(key):
        return np.repeat(parent[key], 8)
    prior = old('q')
    require(prior.ndim == 1 and len(prior) in (8, 64) and state.shape == (len(prior), 27)
            and prior.min() > 0., 'Original branch denominator')
    close(prior, state[:, 4], 'Previous output on each path')
    free, reserved = old('inv'), old('client')+old('earmarked')
    f1, r1 = child['inv'], child['client']+child['earmarked']
    start, end = old('physical'), child['physical']
    due, ds, production = child['due'], child['ds'], child['q']
    require(min(free.min(), f1.min()) >= -EPS and min(reserved.min(), r1.min()) >= 0.
            and min(start.min(), end.min(), production.min(), due.min(), ds.min()) > 0.,
            'Nonnegative custody and strictly positive output, stocks and deliveries')
    close(start, free+reserved, 'Opening custody')
    close(end, f1+r1, 'Closing custody')
    close(free, state[:, 18], 'Inherited free stock')
    close(due, old('due_next'), 'Scheduled commitment carried into child')
    close(due, state[:, 19], 'Inherited commitment')
    close(old('client'), tau*reserved, 'Original client goods')
    close(child['client'], tau*r1, 'Current client goods')
    release = survival*reserved
    close(release, advance*due, 'Surviving opening reserve fulfils the old commitment')
    close(survival*r1, advance*child['due_next'], 'New reservation for next delivery')
    loss = (1.-survival)*start
    raw = dict(output=production, opening=start, closing=end, free0=free, free1=f1,
               reserve0=reserved, release=release, new_reserve=r1, fresh=(1.-advance)*due,
               due=due, spot_delivery=ds, delivery=child['physical_delivery'],
               free_loss=(1.-survival)*free, reserve_loss=(1.-survival)*reserved, loss=loss,
               change=end-start, free_change=f1-free, reserve_change=r1-reserved,
               exit=production-(end-start))
    require(all(v.shape == prior.shape and np.isfinite(v).all() for v in raw.values()),
            'Each measured branch counted once')
    row = {k:v/prior for k, v in raw.items()}
    reconcile(row)
    row.update(log_output=np.log(production/prior), log_physical=np.log(end/start))
    return row


def observe(parts, survey, tau):
    """Equal branch weights first, one target per calendar vote after this step."""
    require(len(parts) == 8 and len({len(r['output']) for r in parts}) == 1,
            'Complete support of equal-weight representatives')
    pooled = {k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
    m = {k:float(v.mean()) for k, v in pooled.items()}
    reconcile(m)
    y, b, c = map(float, lag.physical.survey(survey, 0.)[:3])
    close(m['change']-b, (m['output']-y)-(m['exit']-c), 'Survey discrepancy')
    z = title.average(*(pooled[k] for k in ('output', 'opening', 'closing', 'reserve0', 'new_reserve',
                                            'due', 'spot_delivery', 'loss')), y, b, tau)
    return dict(model=m, survey=dict(output=y, change=b, implied_exit=c),
                observed_up=b > EPS, checks=z, branches=len(pooled['output']))


def aggregate(rows):
    """Never add raw tonnes or treat repeated historical resets as a single time path."""
    if not rows:
        return dict(n=0)
    def means(section):
        return {k:float(np.mean([z[section][k] for z in rows])) for k in rows[0][section]}
    m, s = means('model'), means('survey')
    reconcile(m)
    draw = -m['change']
    shares = None
    if draw > EPS:
        shares = dict(free=-m['free_change']/draw, protected=-m['reserve_change']/draw)
        close(shares['free']+shares['protected'], 1., 'Signed draw shares sum to one')
    gap = dict(output=m['output']-s['output'], exit=m['exit']-s['implied_exit'],
               change=m['change']-s['change'])
    close(gap['change'], gap['output']-gap['exit'], 'Mean discrepancy')
    counts = {k:sum(r['model'][k] < -EPS for r in rows) for k in ('free_change', 'reserve_change', 'change')}
    return dict(n=len(rows), model=m, survey=s, model_less_survey=gap, net_draw_share=shares,
                down=counts, gross_reserve_replenishment_above_release=sum(
                    r['model']['new_reserve'] > r['model']['release']+EPS for r in rows))


def study(base, ix, mode, edition, benchmark):
    code = f'i{ix}_{mode}'
    path = base/'载荷核查572'/code/edition/'audit.json'
    pin = digest(path)
    note = read(path)
    check_hashes(note, lag.FILES)
    require(lag.projection(note) == benchmark and note['audit']['accepted'] == 176,
            'Complete original #572 reference')
    t, get, stamp, _, terms = lag.src.prepare(base, ix, mode, edition)
    root = base/'前期载荷571'
    sealed, lanes = lag.attest(root, ix, mode, stamp)
    require(note['lanes'] == lanes and stamp['local'] == note['local']
            and np.array_equal(t.prob, np.full(8, 1/8)) and t.m.loss == t.m.p.inventory_survival,
            'Signed #571 lanes and weights')
    panel = lag.score.seq.market.panel(base.parent, edition)
    require(lag.physical.market.observation_data(panel) == note['scored']['market'],
            'Same steel growth and stock panel as #572')
    rows = {}
    for d in lag.DAYS:
        month, layer = lag.physical.market.opening(d)
        j = layer-1
        pieces = []
        for k in range(8):
            key, x, v = get(d, k)
            p = lag.src.prev.path(root, ix, mode, k % lag.src.LANES)/d/f'pair{k}'
            require((key['id'], key['day'], key['month'], key['layer'], key['sign'])
                    == (571, d, month, j, 2*k+1) and sealed[d, k]['passed']
                    and sealed[d, k]['receipt'] == digest(p/'audit.json'), 'Same signed target')
            attempt, archive = lag.src.prev.load(t, p, key, False)
            require(attempt['passed'] and archive is not None, 'No substituted or failed tree')
            X, V = archive
            lag.src.prev.identity(t, x[0][0], X[0][0], terms[d]['response']['nearest']['control'])
            parent, child = [t.allocation(X[i], V[i]) for i in (j-1, j)]
            pieces.append(balance(parent, child, X[j], t.m.loss, t.m.e, t.m.tau))
            del x, v, X, V, archive, parent, child
        row = observe(pieces, panel[d], t.m.tau)
        signed = note['scored']['arms']['571']['series'][d]
        require((signed['month'], signed['child_layer'], signed['branches']) == (month, j, row['branches']),
                'Same market clock and denominator')
        close(signed['mean'][1:3], [row['model']['log_output'], row['model']['log_physical']],
              'Reproduce signed log changes', 1.e-11)
        rows[d] = row
    require(len(rows) == 22 and digest(path) == pin, 'Full study and stable witness')
    return rows


def run(base, ix, mode):
    base = Path(base).resolve()
    require((ix, mode) in lag.DESIGNS and not base.is_relative_to(ROOT), 'Authorized #571 source')
    code = f'i{ix}_{mode}'
    stamp = fingerprints(FILES)
    public = read(lag.PUBLIC)
    lag.portable(public)
    ownership = read(title.PUBLIC)
    title.portable(ownership)
    a, b = (study(base, ix, mode, ed, public['groups'][code]) for ed in 'AB')
    require(a == b and stamp == fingerprints(FILES), 'Stable accounting with identical A/B records')
    counts = {k:sum(r['checks'][k] for r in a.values()) for k in title.MEAN}
    require(counts == ownership['groups'][code]['571']['mean'], 'All #596 ownership tests reproduced')
    rows = list(a.values())
    stats = dict(all=aggregate(rows), observed_up=aggregate([r for r in rows if r['observed_up']]),
                 unresolved=aggregate([r for r in rows if r['checks']['unresolved']]))
    require(OUT.resolve().is_relative_to(ROOT/'local') and tuple(stats) == GROUPS, 'Local private ledger')
    write_json(OUT/f'{code}.json', dict(family=571, policy=code, units='prior_branch_output',
               sha256_lf=stamp, checks=counts, summary=stats, rows=a))
    return stats


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--ix', type=int, choices=(1, 3), required=True)
    cli.add_argument('--mode', choices=('free', 'near'), required=True)
    args = cli.parse_args()
    result = run(**vars(args))
    print(json.dumps({k:dict(n=v['n'], net_draw_share=v.get('net_draw_share'))
                      for k, v in result.items()}, allow_nan=False))
