#!/usr/bin/env python3
"""Finite-horizon cost-persistence scenarios around the existing synthetic anchor.

This experiment changes only rho_m, then reselects the leading risky portfolio.
It preserves the four-shock relative variance mix and compares two uniformly
scaled innovation amplitudes. It is not a structural parameter estimate.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.dsge import Parameters
from model.dsge.linear_re import linear_irfs, select_portfolio
from model.dsge.local_projection import LocalProjection
from scripts.solve_stochastic import audit_states, jsonable

DEFAULT_RHOS = (0.25, 0.50, 0.75, 0.90, 0.98)
STRICT_ORIGINAL_TOLERANCE = 1e-8


def validate_settings(rhos, sigma, horizon):
    if not rhos or any(not np.isfinite(r) or abs(r) >= 1 for r in rhos):
        raise ValueError('Every rho must be finite and strictly between -1 and 1')
    if len(set(rhos)) != len(rhos):
        raise ValueError('Duplicate rho scenarios are not allowed')
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('The comparison innovation scale must be positive and finite')
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError('The finite horizon must be an integer of at least one month')


def source_hashes():
    paths = sorted((ROOT / 'model/dsge').glob('*.py'))
    paths += [ROOT / 'scripts/solve_stochastic.py', Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}


def run_case(rho, sigma, horizon=36):
    validate_settings([rho], sigma, horizon)
    base = Parameters()
    persistence = list(base.shock_persistence)
    persistence[base.shock_names.index('z_m')] = float(rho)
    parameters = replace(base, shock_persistence=tuple(persistence),
                         shock_scales=(float(sigma),) * 4)
    projection = LocalProjection(parameters)
    selected = select_portfolio(projection)
    solution = selected['solution']
    irf = linear_irfs(projection, solution, horizon)
    center = projection.moving_center(selected['coefficients'])
    cost_states = [(name, month, state) for name, month, state
                   in irf['normalized_states'] if name == 'z_m']
    audit = audit_states(
        projection, selected['coefficients'].ravel(),
        [(f'z_m_month_{month}', projection.unpack_state(center + projection.scale * state))
         for _, month, state in cost_states], STRICT_ORIGINAL_TOLERANCE)
    rows = [dict(rho_m=float(rho), **row) for row in irf['rows'] if row['shock'] == 'z_m']
    for row, (_, _, state) in zip(rows, cost_states):
        row['z_m_log_deviation'] = float(state[1] * projection.scale[1])
    eigenvalues = solution['closed_eigenvalues']
    unit_roots = int(np.sum(np.abs(eigenvalues - 1) < 2e-7))
    all_minima_nonnegative = all(v is not None and v > 0 for v in audit['minima'].values())
    linear_ok = bool(solution['linear_equation_max_residual'] < 1e-9
                     and selected['portfolio_scaled_residual'] < 1e-7
                     and max(abs(eigenvalues)) <= 1 + 2e-7)
    case = {
        'rho_m': float(rho), 'uniform_innovation_scale': float(sigma),
        'parameters': asdict(parameters),
        'anchor_bonds_unchanged': bool(parameters.anchor_bonds == base.anchor_bonds),
        'state_count': solution['state_count'], 'control_count': solution['control_count'],
        'stable_or_neutral_root_count': solution['stable_count'],
        'wealth_unit_root_count': unit_roots,
        'closed_eigenvalues': eigenvalues,
        'graph_condition_number': solution['graph_condition_number'],
        'linear_equation_max_residual': solution['linear_equation_max_residual'],
        'leading_portfolio': solution['holdings'],
        'portfolio_scaled_residual': selected['portfolio_scaled_residual'],
        'portfolio_optimizer_reported_success': selected['portfolio_solver_success'],
        'portfolio_collateral_slack_at_center': selected['zero_risk_anchor_collateral_slack'],
        'conditional_spot_variance': selected['pricing']['conditional_spot_variance'],
        'original_nonlinear_audit': audit,
        'linear_solution_checks_passed': linear_ok,
        'sampled_local_domain_checks_passed': bool(audit['domain_error_count'] == 0
                                                  and all_minima_nonnegative),
        'strict_original_nonlinear_conditions_passed': bool(audit['failed_count'] == 0),
        'complete_nonlinear_equilibrium_solved': False,
        'baseline_observables': irf['baseline'],
        'impact_response': rows[0],
    }
    return jsonable(case), rows


def run_experiment(rhos=DEFAULT_RHOS, sigma=0.001, horizon=36,
                   rho_note='Declared sensitivity grid; not fitted to industry data'):
    rhos = tuple(float(r) for r in rhos)
    validate_settings(rhos, sigma, horizon)
    cases, rows, comparisons = [], [], []
    for rho in rhos:
        large, large_rows = run_case(rho, sigma, horizon)
        small, small_rows = run_case(rho, sigma / 2, horizon)
        a = large['original_nonlinear_audit']['max_original_residual']
        b = small['original_nonlinear_audit']['max_original_residual']
        ratio = float(a / b) if a is not None and b is not None and b > 0 else None
        order = float(np.log2(ratio)) if ratio is not None and ratio > 0 else None
        response_columns = [k for k in large_rows[0] if k.endswith('_change') or k.endswith('_percent')]
        doubling_error = max(abs(big[k] - 2 * little[k]) for big, little
                             in zip(large_rows, small_rows) for k in response_columns)
        comparisons.append({
            'rho_m': rho, 'large_scale': sigma, 'small_scale': sigma / 2,
            'max_original_residual_large_to_small_ratio': ratio,
            'observed_residual_order': order,
            'quadratic_residual_scaling_observed': bool(order is not None and abs(order - 2) < 0.35),
            'linear_response_doubling_max_abs_error': float(doubling_error),
            'leading_portfolio_amplitude_difference_max': float(max(abs(np.array(large['leading_portfolio'])
                                                                        - np.array(small['leading_portfolio'])))),
            'interpretation': 'Uniform risk scaling should leave the leading portfolio and first-order slopes unchanged; nonlinear residuals are expected at second order.',
        })
        cases.extend([large, small]); rows.extend(large_rows + small_rows)
    report = {
        'model_id': 'LC_DSGE_EQCHAIN_20261126', 'prepared_on': '2026-12-10',
        'experiment': 'cost_persistence_sensitivity',
        'classification': 'synthetic_anchor_parameter_sensitivity',
        'rho_candidate_note': rho_note,
        'industry_structural_parameters_estimated': False,
        'default_parameters_modified': False,
        'complete_nonlinear_equilibrium_solved': False,
        'stationary_wealth_distribution_validated': False,
        'unconditional_variance_or_long_run_fevd_reported': False,
        'configuration': {'rho_values': list(rhos), 'uniform_sigma': sigma,
                          'comparison_sigma': sigma / 2, 'horizon_months': horizon,
                          'strict_original_nonlinear_tolerance': STRICT_ORIGINAL_TOLERANCE},
        'design': {
            'varied_structural_parameter': 'shock_persistence[1] (rho_m) only',
            'initial_wealth': 'Same existing synthetic anchor_bonds; inherited positions recentered at each newly selected leading portfolio',
            'portfolio': 'Leading second-order covariance selection rerun for every persistence/amplitude case',
            'risk_mix': 'Four independent symmetric two-point innovations, equal scales; all four uniformly halved for the approximation check',
            'shock_path': 'One positive cost innovation at month 0; future innovations have conditional mean zero, with their risk retained in expectations',
            'regime': 'Zero inherited inventory, positive controls, slack production capacity, debt and collateral constraints; audited on the finite cost response path',
            'scope': 'Local first-order conditional-mean responses; no causal data fit, no stationary long-run variance claim',
        },
        'source_hashes': source_hashes(),
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__},
        'cases': cases, 'amplitude_checks': comparisons,
        'all_linear_solution_checks_passed': all(c['linear_solution_checks_passed'] for c in cases),
        'all_sampled_local_domain_checks_passed': all(c['sampled_local_domain_checks_passed'] for c in cases),
        'all_quadratic_scaling_checks_passed': all(c['quadratic_residual_scaling_observed'] for c in comparisons),
        'strict_original_nonlinear_failed_points': sum(c['original_nonlinear_audit']['failed_count'] for c in cases),
    }
    return report, rows


def write_outputs(report, rows, output_dir, validation_path):
    output_dir, validation_path = Path(output_dir), Path(validation_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_path.parent.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'cost_irfs.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    validation_path.write_text(payload, encoding='utf-8')
    summary = {
        k: report[k] for k in ('model_id', 'classification', 'configuration',
                              'industry_structural_parameters_estimated',
                              'all_linear_solution_checks_passed',
                              'all_sampled_local_domain_checks_passed',
                              'all_quadratic_scaling_checks_passed',
                              'strict_original_nonlinear_failed_points')
    }
    summary['csv_sha256'] = hashlib.sha256((output_dir / 'cost_irfs.csv').read_bytes()).hexdigest()
    summary['evidence_sha256'] = hashlib.sha256(validation_path.read_bytes()).hexdigest()
    summary['amplitude_checks'] = report['amplitude_checks']
    (output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                                      allow_nan=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rho', nargs='+', type=float, default=list(DEFAULT_RHOS))
    parser.add_argument('--sigma', type=float, default=0.001)
    parser.add_argument('--horizon', type=int, default=36)
    parser.add_argument('--rho-note', default='Declared sensitivity grid; not fitted to industry data')
    parser.add_argument('--write-report', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/cost_sensitivity_20261210')
    parser.add_argument('--validation-path', type=Path,
                        default=ROOT / 'docs/validation/cost_sensitivity_20261210.json')
    args = parser.parse_args()
    try:
        report, rows = run_experiment(args.rho, args.sigma, args.horizon, args.rho_note)
    except ValueError as exc:
        parser.error(str(exc))
    if args.write_report:
        write_outputs(report, rows, args.output_dir, args.validation_path)
    summary = {k: report[k] for k in (
        'classification', 'configuration', 'all_linear_solution_checks_passed',
        'all_sampled_local_domain_checks_passed', 'all_quadratic_scaling_checks_passed',
        'strict_original_nonlinear_failed_points')}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    passed = (report['all_linear_solution_checks_passed']
              and report['all_sampled_local_domain_checks_passed']
              and report['all_quadratic_scaling_checks_passed'])
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
