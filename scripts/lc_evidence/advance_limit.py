"""Deterministic reservation anchors vs inventory/output ratios, not stochastic policies."""
import argparse
from pathlib import Path

import numpy as np

from . import reserved, reserved_audit as audit, reserved_grid as old, stock_adjust_paths as paths
from .record import VERIFY, check_hashes, close, fingerprints, read, require, write_json

OUT = VERIFY / 'lc_evidence_advance_limit_20261222.json'
FILES = list(dict.fromkeys([*old.FILES, old.OUT, *paths.FILES, paths.OUT, *audit.FILES,
                            Path(__file__).resolve()]))
FIXED = {k: v for k, v in old.SCOPE['chosen'].items() if k != 'advance'}
PLAN = dict(fixed=FIXED, grid=[i/40 for i in range(41)], bisections=12,
            surveys=['monthly', 'common_last', 'common_nearest'], levels=17,
            window=['2024-05', '2025-09'], survival=.99, tolerance=1e-10,
            scope='Recenter Reserved at zero risk. No operating-policy fit, restriction on '
                  'stochastic support or universal maximum. Targets are mean monthly S/Q.')


def anchor(e):
    m = reserved.Reserved(**dict(old.SCOPE['chosen'], advance=e))
    require(m.loss == PLAN['survival'] and m.late == FIXED['second'] and
            m.tau == FIXED['processing'], 'Contract or survival changed')
    # At zero risk all hedges are equivalent for settlement. Use zero positions
    # and check deterministic recursion, not realized shock branches.
    hedge = np.zeros(3)
    raw = m.stationary_check(dict(holdings=hedge))
    x = m.center[None, :]
    z = m.recover(x, m.positive_anchor[None, :], hedge[None, :])
    amounts = audit.amounts(m, x, z)
    flows = audit.ledger(m, x, z, amounts)
    physical = max(float(abs(v[0])) for v in flows.values())
    slack = float(audit.margin(m, z, amounts)[0])
    # Independent marginal value of one unit available for flexible sale.
    p, a = m.p, m.loss
    spot, free, rush = z['spot'][0], z['inv'][0], amounts['R'][0]
    gap = (spot - m.share*rush + p.storage_linear + p.storage_quadratic*free
           - a*p.beta*(spot + (1-m.share)*rush))
    resource = (z['output'][0] - z['consumption'][0].sum()
                - sum(z[k][0] for k in ('cq', 'cj', 'ac', 'extra', 'storage'))
                - p.storage_linear * amounts['E'][0])
    ref = m.anchor_check
    q = float(z['q'][0])
    sample = dict(e=e, branch='interior' if m.interior else 'corner',
                  q=q, order=float(z['c'][0]), free=float(free/q),
                  reserved=float(z['earmarked'][0]/q), customer=float(z['client'][0]/q),
                  total=float(z['physical'][0]/q), gap=float(gap),
                  initial_gap=ref['initial_gap'], complementarity=float(gap*free),
                  resource=float(resource), raw=float(raw), physical=physical, slack=slack)
    for k in ('q', 'order', 'free', 'reserved', 'customer', 'total', 'gap', 'resource'):
        close(sample[k], ref[k], 1e-12)
    return sample


def check_point(row):
    tol = PLAN['tolerance']
    require(0 <= row['e'] <= 1 and min(row[k] for k in ('q', 'order', 'slack')) > 0 and
            min(row[k] for k in ('free', 'reserved', 'customer')) >= 0, 'Feasibility')
    require(max(abs(row[k]) for k in ('resource', 'raw', 'complementarity', 'physical')) < tol,
            'Anchor accounting')
    close(row['complementarity'], row['free']*row['q']*row['gap'], 1e-13)
    if row['branch'] == 'interior':
        require(row['initial_gap'] < -tol and row['free'] > 0 and abs(row['gap']) < tol,
                'Interior condition')
    else:
        require(row['branch'] == 'corner' and row['free'] == 0 and row['gap'] > tol,
                'Corner condition')
        close(row['initial_gap'], row['gap'], 1e-12)
    locked = row['e'] * row['order']/(PLAN['survival']*row['q'])
    close(row['reserved'], (1-FIXED['processing'])*locked, 1e-12)
    close(row['customer'], FIXED['processing']*locked, 1e-12)
    close(row['total'], row['free']+locked, 1e-12)


def comparison(grid, observed):
    peak = max(grid, key=lambda z: z['total'])
    edge = grid[-1]
    require(edge['e'] == 1 and edge['branch'] == 'corner', 'Accounting reference')
    result = {}
    for key in PLAN['surveys']:
        target = observed[key]
        # Frozen end-point composition only. Never evaluate a model at e > 1.
        result[key] = dict(observed=target, shortfall=target-peak['total'],
                           implied_e_at_endpoint=PLAN['survival']*target*edge['q']/edge['order'])
    return dict(grid_max=peak['total'], e_at_grid_max=peak['e'],
                positive_free=sum(a['branch']=='interior' for a in grid), surveys=result)


def validate(v):
    check_hashes(v, FILES)
    original = old.validate(read(old.OUT))
    observed = paths.validate(read(paths.OUT))['inventory_output']
    samples = v['grid']
    require(v['plan']==PLAN and [a['e'] for a in samples]==PLAN['grid'] and
            all(paths.sc.PLAN['panels'][k]==PLAN['levels'] for k in PLAN['surveys']),
            'Wrong grid or survey')
    for a in samples + v['refinement']:
        check_point(a)
    overlap = [r for r in original['cases'] if r['design']==dict(FIXED, advance=r['design']['advance'])]
    require([r['design']['advance'] for r in overlap]==PLAN['grid'][::10], 'Legacy alignment')
    for row, known in zip(samples[::10], overlap, strict=True):
        require(row['branch']==known['branch'], 'Old regime')
        for key in ('q','order','free','reserved','customer','total','gap','initial_gap'):
            close(row[key], known['anchor'][key], 1e-11)
    lo, hi = transition(samples)
    require(len(v['refinement'])==PLAN['bisections'], 'Bracket depth')
    for step in v['refinement']:
        close(step['e'], (lo['e']+hi['e'])/2, 1e-14)
        if step['branch']=='interior':
            lo = step
        else:
            hi = step
    require(v['bracket']==[lo['e'],hi['e']] and lo['initial_gap'] < 0 < hi['initial_gap'],
            'Bracket signs')
    close(hi['e']-lo['e'], .025/2**PLAN['bisections'], 1e-14)
    require(v['comparison']==comparison(samples, observed), 'Incorrect survey gaps')
    return v


def transition(grid):
    cut = sum(r['branch']=='interior' for r in grid)
    require(0<cut<len(grid) and all(r['branch']=='interior' for r in grid[:cut])
            and all(r['branch']=='corner' for r in grid[cut:]), 'Expected one observed switch')
    return grid[cut-1], grid[cut]


def run():
    grid = [anchor(e) for e in PLAN['grid']]
    lo, hi = transition(grid)
    steps = []
    for _ in range(PLAN['bisections']):
        trial = anchor((lo['e']+hi['e'])/2)
        steps.append(trial)
        if trial['branch']=='interior':
            lo = trial
        else:
            hi = trial
    observed = read(paths.OUT)['inventory_output']
    return validate(dict(plan=PLAN, sha256_lf=fingerprints(FILES), grid=grid,
                         refinement=steps, bracket=[lo['e'],hi['e']],
                         comparison=comparison(grid, observed)))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    receipt = run()
    if args.publish:
        write_json(OUT, receipt)
    else:
        require(receipt==validate(read(OUT)), 'New computations differ from archived anchors')
    print(receipt['bracket'], receipt['comparison'])
