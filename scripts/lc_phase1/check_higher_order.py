"""Replay a frozen policy from disk. Never refit, skip failing states or modify economic data."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from higher_order import DESIGN, Frozen, fingerprint, source_hashes, require
from model.dsge.linear_re import complex_jacobian, linear_irfs, select_portfolio
from model.dsge.local_projection import LocalProjection
from model.dsge.state import effective_capacity, next_state

TOL = DESIGN['original_abs_tolerance']


def stability(m):
    def mean(z):
        x = m.base + m.widths*z
        y = m.controls(None, x[None, :])
        return (m.prob@m.successors(x[None, :], y)[0]-m.base)/m.widths
    jac = complex_jacobian(mean, np.zeros(m.ns))
    return float(np.max(abs(np.linalg.eigvals(jac))))


def states(m):
    prior = DESIGN['original_probes']
    fresh = DESIGN['fresh']
    v = LocalProjection(m.p)
    result = select_portfolio(v)
    x = v.moving_center(result['coefficients'])
    require(np.max(abs(x-m.base)) < 1e-9, 'incorrect leading holdings')
    def row(name, j, state):
        return name, -1, j, -1, '', state
    z = np.vstack([np.zeros(m.ns), np.eye(m.ns), -np.eye(m.ns)])*prior['axis_radius']
    for i, node in enumerate(z):
        yield row('axis', i, m.unpack_state(x+m.scale*node))
    for key, n, seed, width in (
        ('old_box',prior['n_held'],prior['held_seed'],prior['uniform_half_width']),
        ('fresh_box',fresh['holdout_size'],fresh['holdout_seed'],fresh['uniform_half_width'])):
        for i, node in enumerate(np.random.default_rng(seed).uniform(-width, width, (n,m.ns))):
            yield row(key, i, m.unpack_state(x+m.scale*node))
    run = linear_irfs(v, result['solution'], prior['linear_irf_months']-1)
    for shock, month, z in run['normalized_states']:
        yield row('linear_'+shock, month, m.unpack_state(x+m.scale*z))
    # The original diagnostic began at the center. Additional paths start at the first
    # post-innovation decision, with only the four current shocks changed at month 0.
    for seed in [prior['path_seed'], *fresh['random_path_seeds']]:
        rng = np.random.default_rng(seed)
        old = seed == prior['path_seed']
        count = prior['path_months'] if old else fresh['months']
        start = x.copy()
        signs = []
        if not old:
            signs.append(rng.choice([-1., 1.], size=4))
            start[:4] = np.array(m.p.shock_scales)*signs[0]
        s = m.unpack_state(start)
        for j in range(count):
            path = ''.join('+' if v > 0 else '-' for vec in signs for v in vec)
            yield 'old_path' if old else 'fresh_path', seed, j, -1, path, s
            c = m.choice(None,s)
            if not old and j in fresh['checkpoint_indices']:
                for k, eps in enumerate(m.eps):
                    shock = ''.join('+' if v > 0 else '-' for v in eps)
                    yield 'child', seed, j, k, path+shock, next_state(s,c,eps,m.p)
            if j+1 < count:
                eps = rng.choice([-1.,1.],size=4)
                signs.append(eps)
                s = next_state(s,c,eps,m.p)


def audit(m, folder):
    require(m.branch_count == 16 and np.all(m.prob == 1/16), 'wrong kernel')
    require(m.p.construction_lag == DESIGN['L'] and list(m.p.ramp_weights) == DESIGN['ramp_weights'],
            'parameter mismatch')
    require(m.p.shock_scales == (m.risk_scale,)*4, 'unequal scales')
    rho = stability(m)
    counts, equations, failures, rows, first = {}, {}, [], [], {}
    limits = {}
    for i, (group, seed, j, branch, path, s) in enumerate(states(m)):
        result = m.audit(None, s, tolerance=TOL)
        c = m.choice(None,s)
        errors = result['domain_errors']
        eq = result['residuals']
        d = result.get('diagnostics', {})
        severity = result['max_abs_residual']
        passed = bool(result['passed'])
        if not errors:
            require(result['branch_count'] == 16, 'missing kernel branch')
            require(np.isfinite(severity), 'nonfinite original condition')
        worst = max(eq, key=lambda k: abs(eq[k])) if eq else ''
        row = dict(group=group,seed=seed,period=j,child=branch,
                   passed=passed,failed_domain=bool(errors),max_abs=severity,worst=worst,
                   Q=c.q,J=c.investment,P=c.spot,F=c.forward,C=c.commitment,K_e=effective_capacity(s,m.p),
                   H_I=c.positions[0],H_D=c.positions[1],H_F=c.positions[2],
                   EP=d.get('mean_future_spot'),premium=d.get('risk_premium'),var_P=d.get('variance_future_spot'))
        if not passed:
            failures.append(dict(row=i,case=row,history=path,state=s.as_dict(),choice=c.as_dict(),
                                 domain=errors,residuals=eq))
            if group in ('fresh_path','old_path'):
                first.setdefault(str(seed),j)
        rows.append(row)
        for k,w in eq.items():
            equations[k] = max(abs(w),equations.get(k,0.))
        stat = counts.setdefault(group,dict(n=0,failed=0,domain=0,max_abs=None))
        stat['n'] += 1
        stat['failed'] += int(not passed)
        stat['domain'] += int(bool(errors))
        if severity is not None:
            stat['max_abs'] = max(stat['max_abs'] or 0.,severity)
        measures = dict(investment=c.investment,production=c.q,consumption=min(c.consumption),
                        capacity_slack=effective_capacity(s,m.p)-c.q,inventory_gap=d.get('inventory_gap'),
                        debt_slack=min(c.next_bonds[:3]-np.array(m.p.debt_floors)),
                        collateral_slack=d.get('collateral_slack'),net_worth=d.get('financial_net_worth'),
                        successor_wealth=d.get('min_successor_F_net_worth'),variance=d.get('variance_future_spot'))
        for k,v in measures.items():
            if v is not None:
                limits[k] = min(limits.get(k,float('inf')),float(v))
    require(len(rows) == 2839 and counts['child']['n'] == 1792, 'missing validation cases')
    require(sum(g['failed'] for g in counts.values()) == len(failures), 'accounting')
    require(len(equations) > 100, 'missing original conditions')
    with (folder/'cases.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    with (folder/'failures.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for event in failures:
            f.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n')
    raw_gate = not failures and rho <= DESIGN['spectral_radius_limit']
    gate = raw_gate and min(limits.values()) > 0.
    return dict(innovation_scale=m.risk_scale,n=len(rows),failed=len(failures),
                domain=sum(g['domain'] for g in counts.values()),spectral_radius=rho,
                first_failed_path_month=first,raw_threshold=TOL,raw_gate=raw_gate,
                positive_slacks=bool(min(limits.values())>0.),sampled_gate=gate,
                conditions=len(equations),peak=max(equations.values()),worst=max(equations,key=equations.get),
                minimum=limits,groups=counts,equation_max=equations,anchor=rows[0],
                sampled_conditions_only=True,empirical_parameters_estimated=False,
                invariant_domain_proved=False,stationary_solution_claimed=False)


def run(path, destination):
    frozen = json.loads((path/'build.json').read_text(encoding='utf8'))
    require(frozen['sha256_lf'] == source_hashes(), 'code drift')
    destination.mkdir(exist_ok=False,parents=True)
    for s in DESIGN['innovation_scales']:
        record = frozen['files'][str(s)]
        f = path / record['name']
        require(fingerprint(f) == record['sha256'], 'policy drift')
        m = Frozen.load(f)
        require(m.risk_scale == s, 'incorrect shock scale in policy file')
        output = destination / str(s)
        output.mkdir()
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            report = audit(m, output)
        require(fingerprint(f) == record['sha256'], 'policy changed')
        report.update(policy_sha256=fingerprint(f), output_sha256={
            filename:fingerprint(output/filename) for filename in ('cases.csv','failures.jsonl')})
        (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',
                                          encoding='utf8',newline='\n')
        print(json.dumps({k:report[k] for k in ['innovation_scale','n','failed','domain','spectral_radius',
                                               'peak','worst','sampled_gate']}),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frozen',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    opts = p.parse_args()
    run(opts.frozen,opts.out)
